#!/usr/bin/env python3
"""CLI lokal marclabs-tts versi CPU: naskah .txt/.json -> .mp3 langsung di mesin ini, tanpa server HTTP.

Dijalankan di VPS/WSL tempat model dipasang. Model VoxCPM2 dimuat SEKALI (di CPU bisa beberapa menit; pertama
kali juga mengunduh sekitar 5 GB ke DATA_DIR/hf-cache), lalu file diproses satu per satu. Selama sintesis tampil
progres per chunk dengan waktu berjalan dan perkiraan sisa waktu; setelah tiap file tampil durasi audio, waktu
proses, RTF (waktu proses / durasi audio), dan puncak RAM.

Contoh:
    python tts_cli.py naskah.txt                          # -> naskah.mp3 di folder naskah
    python tts_cli.py ep01.txt ep02.txt --out-dir hasil   # batch, model dimuat sekali
    python tts_cli.py naskah.txt --timesteps 8            # lebih cepat, kualitas sedikit turun
    python tts_cli.py naskah.txt --threads 4 --save-meta  # batasi thread CPU, simpan metadata
    python tts_cli.py naskah.txt --low-memory             # mode hemat RAM (VPS RAM 6 GB; swap tetap wajib)
    python tts_cli.py naskah.txt --preview                # cek tag & normalisasi tanpa memuat model
    python tts_cli.py --action list_voices                # cek suara referensi di DATA_DIR/voices

Ctrl+C membatalkan di batas chunk berikutnya (exit 130); Ctrl+C kedua keluar paksa. Exit code: 0 sukses,
1 ada file gagal / model gagal dimuat, 2 salah pemakaian, 130 dihentikan.

Hanya satu proses yang boleh memuat model per DATA_DIR (kunci DATA_DIR/engine.lock). Bila server.py sedang
berjalan, kirim naskah lewat server dengan client_local.py.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import client_local as cl

LOCKED_PREFIX = "Model sudah dimuat oleh proses lain"
_WORKER: threading.Thread | None = None  # thread sintesis terakhir (untuk keluar paksa)


class _CliEchoFilter(logging.Filter):
    """Saring log pipeline yang isinya sudah dicetak sendiri oleh CLI (gagal muat model, job dibatalkan).

    Log dengan traceback (error tak terduga) dan peringatan lain (mis. nilai env tidak valid) tetap tampil.
    """

    _ECHOED = ("Gagal memuat engine TTS", "Job %s dihentikan")

    def filter(self, record: logging.LogRecord) -> bool:
        if record.exc_info:
            return True
        return not str(record.msg).startswith(self._ECHOED)


@contextlib.contextmanager
def _quiet_echoed_logs(verbose: bool) -> Iterator[None]:
    """Pasang ``_CliEchoFilter`` di logger tts.pipeline selama CLI berjalan (kecuali -v); dilepas lagi sesudahnya."""
    if verbose:
        yield
        return
    target = logging.getLogger("tts.pipeline")
    echo_filter = _CliEchoFilter()
    target.addFilter(echo_filter)
    try:
        yield
    finally:
        target.removeFilter(echo_filter)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ubah naskah .txt/.json menjadi .mp3 langsung di mesin ini (VoxCPM2 di CPU, tanpa server).",
        epilog=(
            "Ctrl+C membatalkan di batas chunk berikutnya (exit 130). Exit code: 0 sukses, 1 ada yang gagal, "
            "2 salah pemakaian. Bila server.py sedang berjalan, pakai client_local.py."
        ),
    )
    parser.add_argument("files", nargs="*", help="File naskah .txt (bertag) atau .json (segmen)")
    parser.add_argument("-o", "--output", help="Path output .mp3 (hanya untuk 1 file input)")
    parser.add_argument("--out-dir", help="Folder output (default: env TTS_OUTPUT_DIR, lalu folder naskah)")
    parser.add_argument("--emotion", help="Emosi awal bila naskah tidak diawali tag (default: default)")
    parser.add_argument("--bitrate", help="Bitrate MP3, mis. 128k")
    parser.add_argument("--lufs", help="Target loudness, mis. -16 (atau 'off')")
    parser.add_argument("--crossfade-ms", type=float, help="Crossfade antar potongan (ms), disarankan 20-50")
    parser.add_argument("--seed", type=int, help="Seed agar hasil bisa diulang")
    parser.add_argument(
        "--timesteps", type=int,
        help="Langkah difusi (opsi inference_timesteps, 4-30, default 10 / env VOXCPM_TIMESTEPS); "
        "6-8 lebih cepat, kualitas sedikit turun",
    )
    parser.add_argument(
        "--threads", type=int,
        help="Jumlah thread CPU untuk inferensi (TORCH_NUM_THREADS; default semua CPU yang bisa dipakai)",
    )
    parser.add_argument(
        "--low-memory", action="store_true",
        help="Mode hemat RAM untuk VPS RAM 6 GB (sama dengan LOW_MEMORY=1): bobot LM int8, cache KV 2048, "
        "potongan teks default 120 karakter. Swap tetap wajib saat memuat model",
    )
    parser.add_argument("--lexicon", help="File JSON leksikon pelafalan tambahan (di atas DATA_DIR/lexicon.json)")
    parser.add_argument("--inline-voices", help="Folder berisi <nama>.wav + <nama>.txt untuk dipakai langsung")
    parser.add_argument("--option", action="append", metavar="KEY=VALUE", help="Opsi lanjutan (VALUE JSON), bisa berulang")
    parser.add_argument("--save-meta", action="store_true", help="Simpan metadata (timeline, peringatan) ke <nama>.meta.json")
    parser.add_argument("--preview", action="store_true", help="Parse naskah saja (tanpa memuat model)")
    parser.add_argument("--env-file", help="Path file .env (default: .env di folder script, lalu folder kerja)")
    parser.add_argument(
        "--action", choices=("warmup", "list_voices", "health"),
        help="Aksi tanpa audio (warmup memuat model; list_voices & health tidak)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Tampilkan log INFO engine & pipeline")
    return parser


# ---------------------------------------------------------------------------
# Persiapan
# ---------------------------------------------------------------------------


def _apply_threads(threads: int | None) -> None:
    """--threads N -> TORCH_NUM_THREADS/OMP_NUM_THREADS/MKL_NUM_THREADS (sebelum torch di-import)."""
    if threads is None:
        return
    if threads < 1:
        raise cl.UsageError("--threads harus bilangan bulat >= 1.")
    for name in ("TORCH_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(threads)
    cpus = os.cpu_count() or 0
    if cpus and threads > cpus:
        print(
            f"PERINGATAN: --threads {threads} melebihi jumlah CPU ({cpus}); biasanya justru lebih lambat.",
            file=sys.stderr,
        )


def _apply_low_memory(enabled: bool) -> None:
    """--low-memory -> LOW_MEMORY=1 (menimpa .env/env) SEBELUM engine dibuat & opsi job divalidasi."""
    if enabled:
        os.environ["LOW_MEMORY"] = "1"


def _preview_max_chars() -> int:
    """Default panjang potongan untuk --preview, sama dengan saat file diproses (LOW_MEMORY, MAX_CHARS_PER_CHUNK)."""
    try:
        import pipeline
    except Exception:  # noqa: BLE001 - preview tetap jalan dengan default 200
        return 200
    return pipeline.default_max_chars_per_chunk()


def _load_pipeline(verbose: bool) -> Any:
    """Import pipeline (dan tts_engine) SETELAH .env & --threads diterapkan."""
    try:
        import pipeline
        import tts_engine
    except ImportError as exc:
        print(
            f"ERROR: pipeline tidak bisa di-import ({exc}). Pasang dependensi dulu (lihat README): "
            "pip install -r requirements.txt",
            file=sys.stderr,
        )
        return None
    tts_engine.reload_storage()  # DATA_DIR / VOICES_DIR / LEXICON_PATH terbaru (mis. dari --env-file)
    pipeline.setup_logging("INFO" if verbose else "WARNING")
    return pipeline


def _validate_inputs(pipeline: Any, inputs: list[tuple[Path, Path, dict]]) -> list[tuple[Path, str]]:
    """Cek semua input SEBELUM model dimuat (memuat model di CPU bisa beberapa menit; pertama kali juga unduh 5 GB).

    Opsi, parse naskah, panjang naskah, dan suara referensi yang dibutuhkan (``pipeline.precheck_job``). Input
    tidak valid -> ``UsageError`` (exit 2). Return daftar ``(file, pesan)`` untuk suara referensi yang tidak ada.
    """
    import tts_engine

    errors: list[str] = []
    missing: list[tuple[Path, str]] = []
    for path, _out_path, job_input in inputs:
        try:
            request = pipeline.validate_job_input(job_input)
        except pipeline.InputError as exc:
            errors.append(f"{path.name}: {exc}")
            continue
        try:
            pipeline.precheck_job(request, check_voices=True)
        except pipeline.InputError as exc:
            errors.append(f"{path.name}: {exc}")
        except tts_engine.VoiceNotFoundError as exc:
            missing.append((path, str(exc)))
        except Exception:  # noqa: BLE001 - cek awal hanya membantu; masalah lain dilaporkan saat file diproses
            pass
    if errors:
        raise cl.UsageError("Input tidak valid:\n  " + "\n  ".join(errors))
    return missing


def _preview_context() -> tuple[dict[str, str] | None, set[str] | None]:
    """Leksikon DATA_DIR & nama suara di folder suara untuk --preview (model tidak dimuat)."""
    try:
        import script_parser
        import tts_engine
    except ImportError as exc:
        print(f"PERINGATAN: leksikon & daftar suara DATA_DIR tidak dipakai ({exc}).", file=sys.stderr)
        return None, None
    storage = tts_engine.reload_storage()
    lexicon: dict[str, str] | None = None
    try:
        lexicon = script_parser.load_lexicon_file(storage.lexicon_path) or None
    except script_parser.ScriptParseError as exc:
        print(f"PERINGATAN: {exc} (diabaikan)", file=sys.stderr)
    known: set[str] | None
    try:
        known = tts_engine.VoiceRegistry(storage.voices_dir).names()
    except Exception as exc:  # noqa: BLE001 - preview tetap jalan tanpa daftar suara
        print(f"PERINGATAN: folder suara {storage.voices_dir} tidak terbaca ({exc}).", file=sys.stderr)
        known = None
    return lexicon, known


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


def _print_engine_ready(state: dict) -> None:
    info = state.get("info") or {}
    load_sec = cl._as_number(state.get("load_sec"))
    parts = [f"Model siap dalam {load_sec:.1f} s" if load_sec is not None else "Model siap"]
    if info.get("engine") and info.get("engine") != "voxcpm":
        parts.append(f"engine {info['engine']}")
    if info.get("dtype"):
        parts.append(str(info["dtype"]))
    if info.get("threads"):
        parts.append(f"{info['threads']} thread")
    if info.get("model_source"):
        parts.append(f"sumber {info['model_source']}")
    ram = cl._as_number(info.get("ram_total_gb"))
    swap = cl._as_number(info.get("swap_total_gb"))
    if ram is not None:
        parts.append(f"RAM {ram:.1f} GB" + (f" + swap {swap:.1f} GB" if swap is not None else ""))
    print(" | ".join(parts), flush=True)
    if info.get("cpu_model"):
        print(f"   CPU: {info['cpu_model']}" + (" (bf16 native)" if info.get("cpu_bf16_native") else ""))
    if info.get("low_memory"):
        details = []
        layers = cl._as_number(info.get("quantized_layers"))
        if layers:
            saved = cl._as_number(info.get("quantized_saved_gb"))
            details.append(
                f"{int(layers)} layer int8 ({info.get('low_memory_scope') or 'lm'})"
                + (f", hemat {saved:.2f} GB" if saved is not None else "")
            )
        if info.get("max_length"):
            details.append(f"cache KV {info['max_length']}")
        if info.get("int8_matmul"):
            details.append(f"matmul {info['int8_matmul']}")
        print("   Mode hemat RAM aktif" + (": " + ", ".join(details) if details else ""))
    # Peringatan saat memuat (RAM kecil, dtype) sudah tampil sebagai log WARNING dari engine; tidak diulang.


def load_engine(pipeline: Any) -> bool:
    """Muat model sekali (di thread utama; Ctrl+C -> KeyboardInterrupt). False bila gagal (pesan sudah dicetak)."""
    state = pipeline.engine_state()
    if state["state"] == "ready":
        return True
    kind = os.environ.get("TTS_ENGINE", "").strip().lower() or "voxcpm"
    if kind == "voxcpm":
        print(
            "Memuat model VoxCPM2 di CPU (pertama kali mengunduh sekitar 5 GB; memuat bisa beberapa menit)...",
            flush=True,
        )
    else:
        print(f"Memuat engine '{kind}'...", flush=True)
    pipeline.init_engine()
    state = pipeline.engine_state()
    if state["state"] != "ready":
        error = str(state.get("error") or "alasan tidak diketahui")
        if error.startswith(LOCKED_PREFIX):
            print(f"ERROR: {error}", file=sys.stderr)
            print(
                "tts_cli.py tidak bisa memuat salinan model kedua selama server.py (atau tts_cli.py lain) memakai "
                "DATA_DIR yang sama. Kirim naskah lewat server: python client_local.py naskah.txt",
                file=sys.stderr,
            )
        else:
            print(f"ERROR: Model gagal dimuat: {error}", file=sys.stderr)
        return False
    _print_engine_ready(state)
    return True


# ---------------------------------------------------------------------------
# Menjalankan job
# ---------------------------------------------------------------------------


class ProgressPrinter:
    """Callback ``progress(done, total)`` untuk pipeline.run_job: progres chunk + waktu berjalan + sisa."""

    def __init__(self, prefix: str = "   ", clock: Callable[[], float] = time.monotonic) -> None:
        self.prefix = prefix
        self._clock = clock
        self._started = clock()

    def __call__(self, done: int, total: int) -> None:
        now = self._clock()
        if done <= 0:
            self._started = now  # sintesis dimulai (setelah parsing)
            print(f"{self.prefix}{total} chunk; mulai sintesis...", flush=True)
            return
        elapsed = now - self._started
        eta = elapsed / done * max(0, total - done)
        print(f"{self.prefix}{cl.format_progress(done, total, elapsed, eta)}", flush=True)


def _new_cancel_event() -> threading.Event:
    """Event pembatalan per job (fungsi terpisah agar bisa di-patch di pengujian)."""
    return threading.Event()


def _wait_for_worker(thread: threading.Thread) -> None:
    """Tunggu thread pekerja sebentar; join dengan timeout tetap bisa diinterupsi Ctrl+C."""
    thread.join(0.25)


def run_job_interruptible(
    pipeline: Any, job: dict, progress: Callable[[int, int], None] | None = None
) -> tuple[Any, bool]:
    """Jalankan ``pipeline.run_job`` di thread pekerja agar Ctrl+C tertangkap di thread utama.

    Ctrl+C pertama -> ``cancel_event.set()``: sintesis berhenti di batas chunk berikutnya. Ctrl+C kedua ->
    KeyboardInterrupt diteruskan (keluar paksa). Return ``(JobOutcome, dibatalkan?)``.
    """
    global _WORKER
    cancel_event = _new_cancel_event()
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["outcome"] = pipeline.run_job(job, cancel_event=cancel_event, progress=progress)
        except BaseException as exc:  # noqa: BLE001 - run_job hanya raise KeyboardInterrupt/SystemExit
            box["error"] = exc

    thread = threading.Thread(target=target, name="tts-cli-job", daemon=True)
    _WORKER = thread
    thread.start()
    interrupted = False
    while thread.is_alive():
        try:
            _wait_for_worker(thread)
        except KeyboardInterrupt:
            if interrupted:
                raise
            interrupted = True
            cancel_event.set()
            print(
                "\nCtrl+C: membatalkan di batas chunk berikutnya (chunk yang sedang berjalan diselesaikan dulu). "
                "Tekan Ctrl+C sekali lagi untuk keluar paksa.",
                file=sys.stderr,
                flush=True,
            )
    outcome = box.get("outcome")
    if outcome is None:
        error = box.get("error")
        outcome = pipeline.JobOutcome(
            output={"error": f"Job berhenti tanpa hasil: {type(error).__name__}: {error}", "error_type": "internal_error"}
        )
    return outcome, interrupted or cancel_event.is_set()


def _seconds(value: float) -> str:
    """'48.2 s' atau, untuk durasi >= 1 menit, '312.4 s (5m12s)'."""
    return f"{value:.1f} s" + (f" ({cl.fmt_duration(value)})" if value >= 60 else "")


def _print_file_summary(saved: Path, output: dict, wall_sec: float) -> None:
    stats = output.get("stats") or {}
    engine = output.get("engine") or {}
    audio_sec = cl._as_number(output.get("duration_sec")) or 0.0
    rtf = f"{wall_sec / audio_sec:.2f}" if audio_sec > 0 else "?"
    peak = cl._as_number(engine.get("peak_ram_mb"))
    peak_text = f"{peak:.0f}" if peak is not None else "?"
    size_mb = (cl._as_number(output.get("size_bytes")) or 0.0) / 1_000_000
    print(f"   SELESAI -> {saved}")
    print(
        f"   audio {_seconds(audio_sec)} | proses {_seconds(wall_sec)} | RTF {rtf} | puncak RAM {peak_text} MB"
    )
    dtype = str(engine.get("dtype", "?")) + (" + int8 (hemat RAM)" if engine.get("low_memory") else "")
    print(
        f"   {output.get('bitrate')} | {size_mb:.2f} MB | {stats.get('chunks', '?')} chunk | "
        f"{engine.get('threads', '?')} thread | {dtype}"
    )
    for warning in output.get("warnings") or []:
        print(f"   ! {warning}")


def process_files(pipeline: Any, inputs: list[tuple[Path, Path, dict]], args: argparse.Namespace) -> int:
    """Proses file satu per satu. Return 0 (semua sukses), 1 (ada yang gagal), atau 130 (Ctrl+C)."""
    failed: list[str] = []
    total_audio = 0.0
    total_wall = 0.0
    succeeded = 0
    count = len(inputs)
    for index, (path, out_path, job_input) in enumerate(inputs, start=1):
        print(f"[{index}/{count}] {path.name} -> {out_path}", flush=True)
        started = time.perf_counter()
        outcome, interrupted = run_job_interruptible(
            pipeline, {"id": f"cli-{index}", "input": job_input}, ProgressPrinter()
        )
        wall_sec = time.perf_counter() - started
        output = outcome.output
        if outcome.ok and outcome.mp3 is not None:
            saved = cl.save_with_fallback(
                outcome.mp3, output, out_path, args.save_meta,
                fallback_tag=time.strftime("%Y%m%d-%H%M%S"), name=path.stem,
            )
            if saved is None:
                failed.append(path.name)
            else:
                _print_file_summary(saved, output, wall_sec)
                succeeded += 1
                total_audio += cl._as_number(output.get("duration_sec")) or 0.0
                total_wall += wall_sec
        elif interrupted or output.get("error_type") == "cancelled":
            print(f"[{path.stem}] DIBATALKAN: {output.get('error') or 'dihentikan'}", file=sys.stderr)
            if count - index:
                print(f"{count - index} file berikutnya tidak diproses.", file=sys.stderr)
            return 130
        else:
            print(f"[{path.stem}] GAGAL: {cl.describe_error(output)}", file=sys.stderr)
            failed.append(path.name)
        if interrupted:
            print("Dihentikan (Ctrl+C) setelah file ini selesai.", file=sys.stderr)
            if count - index:
                print(f"{count - index} file berikutnya tidak diproses.", file=sys.stderr)
            return 130
    if count > 1:
        rtf = f"{total_wall / total_audio:.2f}" if total_audio > 0 else "?"
        print(
            f"Total: {succeeded}/{count} file berhasil | audio {cl.fmt_duration(total_audio)} | "
            f"proses {cl.fmt_duration(total_wall)} | RTF {rtf}"
        )
    if failed:
        print(f"Selesai dengan kegagalan: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


def run_action(pipeline: Any, action: str) -> int:
    """warmup (memuat model), list_voices & health (tanpa memuat model): cetak JSON hasilnya."""
    if action == "warmup" and not load_engine(pipeline):
        return 1
    outcome = pipeline.run_job({"id": f"cli-{action}", "input": {"action": action}})
    if not outcome.ok:
        print(f"[{action}] GAGAL: {cl.describe_error(outcome.output)}", file=sys.stderr)
        return 1
    print(f"[{action}]")
    print(json.dumps(outcome.output, indent=2, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    cl._setup_console()
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        cl.load_env_files(args.env_file)
        _apply_threads(args.threads)
        _apply_low_memory(args.low_memory)
        paths = [Path(p) for p in args.files]
        if args.output and len(paths) != 1:
            raise cl.UsageError("--output hanya bisa dipakai dengan tepat 1 file input.")
        if args.preview:
            if not paths:
                raise cl.UsageError("--preview butuh minimal 1 file naskah.")
            lexicon, known = _preview_context()
            return cl.run_preview(
                paths, args, base_lexicon=lexicon, known_emotions=known, default_max_chars=_preview_max_chars()
            )
        if not paths and not args.action:
            parser.print_help()
            return 2
        inputs = [
            (path, out_path, cl.build_job_input(path, args)) for path, out_path in cl.plan_outputs(paths, args)
        ]
        pipeline = _load_pipeline(args.verbose)
        if pipeline is None:
            return 1
        missing_voices = _validate_inputs(pipeline, inputs)
        if missing_voices:
            for path, message in missing_voices:
                print(f"[{path.stem}] GAGAL: [voice_not_found] {message}", file=sys.stderr)
            print(
                "Model tidak dimuat karena suara referensi belum lengkap. Salin rekaman suara (mis. default.wav + "
                "default.txt) ke folder suara DATA_DIR/voices, lalu cek dengan: python tts_cli.py --action list_voices",
                file=sys.stderr,
            )
            return 1
        with _quiet_echoed_logs(args.verbose):
            code = 0
            if args.action:
                code = run_action(pipeline, args.action)
            if inputs:
                if not load_engine(pipeline):
                    return 1
                result = process_files(pipeline, inputs, args)
                if result == 130:
                    return 130
                code = max(code, result)
            return code
    except cl.UsageError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nDihentikan (Ctrl+C).", file=sys.stderr)
        return 130


if __name__ == "__main__":
    exit_code = main()
    worker = _WORKER
    if worker is not None and worker.is_alive():
        # Keluar paksa (Ctrl+C dua kali): jangan menunggu sintesis yang masih berjalan di thread pekerja.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_code)
    sys.exit(exit_code)
