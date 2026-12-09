#!/usr/bin/env python3
"""Client lokal untuk endpoint RunPod Serverless marclabs-tts (Windows/Linux/macOS, Python 3.10+).

HANYA memakai standard library — tidak perlu `pip install` apa pun.

Contoh (PowerShell, dari folder proyek):
    python client_local.py naskah.txt                     # 1 video -> naskah.mp3
    python client_local.py ep01.txt ep02.txt ep03.txt     # batch: dikirim sekaligus, 1 cold start
    python client_local.py naskah.txt --mode runsync      # tunggu langsung (batas payload 20 MB)
    python client_local.py naskah.txt --preview           # cek tag & normalisasi lokal (gratis, tanpa GPU)
    python client_local.py naskah.txt --voice-id TmWzLcQe # pilih pembicara dari katalog suara (id atau nama)
    python client_local.py --action warmup                # muat model (unduh pertama kali ke volume)
    python client_local.py --action list_voices           # cek katalog pembicara + suara referensi di volume
    python client_local.py --endpoint-health              # status antrean & worker endpoint

Kredensial dibaca dari file .env (lihat .env.example): RUNPOD_API_KEY dan RUNPOD_ENDPOINT_ID.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import socket
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

DEFAULT_API_BASE = "https://api.runpod.ai/v2"
USER_AGENT = "marclabs-tts-client/1.0"
TERMINAL_STATUSES = ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT")
# Batas payload RunPod: /run 10 MB, /runsync 20 MB (dihitung desimal agar aman).
RUN_PAYLOAD_LIMIT = 9_800_000
RUNSYNC_PAYLOAD_LIMIT = 19_800_000
RUNSYNC_MAX_WAIT_SEC = 570
DEFAULT_PRICE_PER_SEC = 0.00016
INLINE_AUDIO_EXTS = (".wav", ".flac", ".ogg", ".mp3")


class UsageError(Exception):
    """Kesalahan pemakaian/argumen (exit code 2)."""


class RunPodError(RuntimeError):
    """Kegagalan HTTP/koneksi ke RunPod."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


# ---------------------------------------------------------------------------
# Utilitas
# ---------------------------------------------------------------------------


def _setup_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def _short(text: str, limit: int = 400) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


_BOM_UTF8 = bytes((0xEF, 0xBB, 0xBF))
_BOM_UTF16 = (bytes((0xFF, 0xFE)), bytes((0xFE, 0xFF)))


def decode_text_bytes(data: bytes, name: str) -> str:
    """Decode isi file teks: UTF-8 (dengan/tanpa BOM), UTF-16 ber-BOM (PowerShell 5.1 `>`), fallback cp1252."""
    if data.startswith(_BOM_UTF16):
        text = data.decode("utf-16")
    elif data.startswith(_BOM_UTF8):
        text = data[len(_BOM_UTF8):].decode("utf-8", errors="replace")
    else:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            print(f"PERINGATAN: {name} bukan UTF-8; dibaca sebagai cp1252.", file=sys.stderr)
            text = data.decode("cp1252", errors="replace")
    if chr(0) in text:
        raise UsageError(f"{name} tampaknya UTF-16 tanpa BOM atau file biner. Simpan ulang sebagai UTF-8.")
    return text


def load_env_file(path: str | Path) -> dict[str, str]:
    """Parse file .env sederhana: KEY=VALUE, komentar '#', kutip opsional, prefiks 'export '."""
    values: dict[str, str] = {}
    file_path = Path(path)
    if not file_path.is_file():
        return values
    try:
        content = decode_text_bytes(file_path.read_bytes(), file_path.name)
    except OSError as exc:
        raise UsageError(f"Tidak bisa membaca {file_path}: {exc}") from exc
    for raw in content.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if not key:
            continue
        if value[:1] in ("'", '"'):
            end = value.find(value[0], 1)
            value = value[1:end] if end != -1 else value[1:]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        values[key] = value
    return values


def apply_env(values: dict[str, str]) -> None:
    """Masukkan nilai .env ke os.environ tanpa menimpa variabel yang sudah ada."""
    for key, value in values.items():
        os.environ.setdefault(key, value)


def read_text_file(path: Path) -> str:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise UsageError(f"Tidak bisa membaca {path}: {exc}") from exc
    return decode_text_bytes(data, path.name)


def _parse_json_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _env_float(name: str) -> float | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError as exc:
        raise UsageError(f"Nilai {name}={raw!r} harus angka.") from exc


def _parse_lufs(raw: str | None) -> tuple[bool, float | None]:
    """Return (diset?, nilai). 'off'/'none' -> (True, None)."""
    if raw is None or not str(raw).strip():
        return False, None
    text = str(raw).strip().lower()
    if text in ("off", "none", "null", "mati"):
        return True, None
    try:
        return True, float(text)
    except ValueError as exc:
        raise UsageError(f"Nilai LUFS {raw!r} tidak valid (contoh: -16 atau off).") from exc


# ---------------------------------------------------------------------------
# HTTP client RunPod
# ---------------------------------------------------------------------------


class RunPodClient:
    """Client minimal endpoint queue RunPod (https://api.runpod.ai/v2/<endpoint_id>)."""

    def __init__(
        self,
        api_key: str,
        endpoint_id: str,
        base_url: str = DEFAULT_API_BASE,
        timeout: float = 60.0,
        max_retries: int = 6,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key or not endpoint_id:
            raise UsageError("RUNPOD_API_KEY dan RUNPOD_ENDPOINT_ID wajib diisi (lihat .env.example).")
        self.api_key = api_key
        self.endpoint_id = endpoint_id
        self.base = f"{base_url.rstrip('/')}/{urllib.parse.quote(endpoint_id, safe='')}"
        self.timeout = timeout
        self.max_retries = max(1, int(max_retries))
        self._sleep = sleep

    def _request(
        self,
        method: str,
        path: str,
        payload: dict | None = None,
        *,
        timeout: float | None = None,
        idempotent: bool = True,
    ) -> dict:
        url = self.base + path
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        }
        if data is not None:
            headers["Content-Type"] = "application/json"
        delay = 1.0
        for attempt in range(1, self.max_retries + 1):
            request = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                    body = response.read()
                if not body:
                    return {}
                try:
                    parsed = json.loads(body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise RunPodError(f"Respons RunPod bukan JSON ({method} {path}): {_short(body[:300])}") from exc
                return parsed if isinstance(parsed, dict) else {"data": parsed}
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                retryable = exc.code == 429 or (idempotent and exc.code >= 500)
                if retryable and attempt < self.max_retries:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    wait = float(retry_after) if retry_after and retry_after.isdigit() else delay
                    self._sleep(min(wait, 60.0))
                    delay = min(delay * 2.0, 30.0)
                    continue
                hint = ""
                if exc.code in (401, 403):
                    hint = " Periksa RUNPOD_API_KEY (dan akses key ke endpoint ini)."
                elif exc.code == 404:
                    hint = " Periksa RUNPOD_ENDPOINT_ID atau job sudah kedaluwarsa."
                raise RunPodError(f"HTTP {exc.code} dari RunPod ({method} {path}): {_short(body)}{hint}", exc.code) from exc
            except urllib.error.URLError as exc:
                reason = exc.reason
                timed_out = isinstance(reason, (TimeoutError, socket.timeout))
                before_send = isinstance(reason, (ConnectionRefusedError, socket.gaierror))
                if (idempotent or before_send) and attempt < self.max_retries:
                    self._sleep(delay)
                    delay = min(delay * 2.0, 30.0)
                    continue
                what = "Timeout" if timed_out else "Koneksi gagal"
                raise RunPodError(f"{what} ke RunPod ({method} {path}): {reason}") from exc
            except (TimeoutError, socket.timeout, http.client.HTTPException, ssl.SSLError, OSError) as exc:
                # Timeout baca, koneksi putus, IncompleteRead (body besar), error TLS, dsb.
                if idempotent and attempt < self.max_retries:
                    self._sleep(delay)
                    delay = min(delay * 2.0, 30.0)
                    continue
                raise RunPodError(f"Timeout/putus koneksi ke RunPod ({method} {path}): {exc}") from exc
        raise RunPodError(f"Gagal menghubungi RunPod ({method} {path}).")  # pragma: no cover

    def run(self, payload: dict) -> dict:
        return self._request("POST", "/run", payload, idempotent=False)

    def run_sync(self, payload: dict, wait_ms: int) -> dict:
        wait_ms = max(1000, min(int(wait_ms), RUNSYNC_MAX_WAIT_SEC * 1000))
        return self._request("POST", f"/runsync?wait={wait_ms}", payload, timeout=wait_ms / 1000.0 + 30.0, idempotent=False)

    def status(self, job_id: str) -> dict:
        return self._request("GET", f"/status/{urllib.parse.quote(job_id, safe='')}")

    def cancel(self, job_id: str) -> dict:
        return self._request("POST", f"/cancel/{urllib.parse.quote(job_id, safe='')}", None)

    def health(self) -> dict:
        return self._request("GET", "/health")


# ---------------------------------------------------------------------------
# Membangun input job
# ---------------------------------------------------------------------------


def load_inline_voices(folder: Path) -> dict[str, dict]:
    """Baca <nama>.wav (+ <nama>.txt) dari folder lokal -> voices_inline (base64)."""
    if not folder.is_dir():
        raise UsageError(f"Folder suara inline tidak ditemukan: {folder}")
    voices: dict[str, dict] = {}
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in INLINE_AUDIO_EXTS:
            continue
        name = path.stem.lower()
        if name in voices:
            continue
        entry: dict[str, Any] = {"audio_base64": base64.b64encode(path.read_bytes()).decode("ascii")}
        transcript = path.with_suffix(".txt")
        if transcript.is_file():
            entry["text"] = read_text_file(transcript).strip()
        voices[name] = entry
    if not voices:
        raise UsageError(f"Tidak ada file audio (.wav/.flac/.ogg/.mp3) di {folder}")
    return voices


def _voice_id_from(args: argparse.Namespace) -> str | None:
    """Pembicara: ``--voice-id`` lalu env ``TTS_VOICE_ID``; None = default katalog (atau isi file .json)."""
    value = (getattr(args, "voice_id", None) or "").strip() or os.environ.get("TTS_VOICE_ID", "").strip()
    return value or None


def build_job_input(path: Path, args: argparse.Namespace) -> dict:
    """Bangun objek ``input`` untuk satu file naskah (.txt) atau segmen (.json)."""
    if not path.is_file():
        raise UsageError(f"File tidak ditemukan: {path}")
    if path.suffix.lower() == ".json":
        try:
            data = json.loads(read_text_file(path))
        except json.JSONDecodeError as exc:
            raise UsageError(f"{path.name} bukan JSON valid: {exc}") from exc
        if isinstance(data, list):
            job_input: dict[str, Any] = {"segments": data}
        elif isinstance(data, dict):
            if isinstance(data.get("input"), dict):
                data = data["input"]
            if not any(key in data for key in ("script", "text", "segments")):
                raise UsageError(f"{path.name}: JSON harus berisi 'segments' atau 'script'.")
            job_input = dict(data)
        else:
            raise UsageError(f"{path.name}: format JSON tidak dikenal (harus list segmen atau objek).")
    else:
        job_input = {"script": read_text_file(path)}
    job_input.setdefault("output_name", path.stem)
    voice_id = _voice_id_from(args)
    if voice_id is not None and (getattr(args, "voice_id", None) or "voice_id" not in job_input):
        job_input["voice_id"] = voice_id

    options: dict[str, Any] = {}
    env_emotion = os.environ.get("TTS_DEFAULT_EMOTION", "").strip()
    if env_emotion:
        options["default_emotion"] = env_emotion
    env_bitrate = os.environ.get("TTS_MP3_BITRATE", "").strip()
    if env_bitrate:
        options["mp3_bitrate"] = env_bitrate
    lufs_set, lufs_value = _parse_lufs(os.environ.get("TTS_TARGET_LUFS"))
    if lufs_set:
        options["target_lufs"] = lufs_value
    env_crossfade = _env_float("TTS_CROSSFADE_MS")
    if env_crossfade is not None:
        options["crossfade_ms"] = env_crossfade

    file_options = job_input.get("options") or {}
    if not isinstance(file_options, dict):
        raise UsageError(f"{path.name}: 'options' harus berupa objek.")
    options.update(file_options)

    if args.emotion:
        options["default_emotion"] = args.emotion
    if args.bitrate:
        options["mp3_bitrate"] = args.bitrate
    lufs_set, lufs_value = _parse_lufs(args.lufs)
    if lufs_set:
        options["target_lufs"] = lufs_value
    if args.crossfade_ms is not None:
        options["crossfade_ms"] = args.crossfade_ms
    if args.seed is not None:
        options["seed"] = args.seed
    if args.lexicon:
        lexicon_path = Path(args.lexicon)
        try:
            lexicon = json.loads(read_text_file(lexicon_path))
        except (OSError, json.JSONDecodeError) as exc:
            raise UsageError(f"Leksikon {lexicon_path} tidak valid: {exc}") from exc
        if not isinstance(lexicon, dict):
            raise UsageError(f"Leksikon {lexicon_path} harus objek JSON {{\"kata\": \"pelafalan\"}}.")
        options["lexicon"] = {**options.get("lexicon", {}), **lexicon}
    for item in args.option or []:
        if "=" not in item:
            raise UsageError(f"--option harus berformat KEY=VALUE, bukan {item!r}.")
        key, raw = item.split("=", 1)
        options[key.strip()] = _parse_json_value(raw.strip())
    options.setdefault("max_output_mb", 19.0 if args.mode == "runsync" else 9.5)
    job_input["options"] = options

    if args.inline_voices:
        job_input["voices_inline"] = {**(job_input.get("voices_inline") or {}), **load_inline_voices(Path(args.inline_voices))}
    return job_input


def default_output_path(input_path: Path, args: argparse.Namespace) -> Path:
    if args.output:
        return Path(args.output)
    out_dir = args.out_dir or os.environ.get("TTS_OUTPUT_DIR", "").strip()
    folder = Path(out_dir) if out_dir else input_path.parent
    return folder / f"{input_path.stem}.mp3"


def save_output(output: dict, out_path: Path, save_meta: bool) -> Path:
    """Decode audio_base64 -> file .mp3 (atomic); opsional simpan metadata <nama>.meta.json."""
    data = base64.b64decode(output["audio_base64"], validate=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, out_path)
    if save_meta:
        meta = {key: value for key, value in output.items() if key != "audio_base64"}
        meta_path = out_path.with_name(out_path.stem + ".meta.json")
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# Menjalankan job
# ---------------------------------------------------------------------------


def describe_error(status: dict) -> str:
    """Pesan error yang mudah dibaca dari respons /status (error bisa string JSON)."""
    error = status.get("error")
    message = ""
    if isinstance(error, str) and error.strip():
        message = error.strip()
        try:
            decoded = json.loads(message)
            if isinstance(decoded, dict):
                message = f"{decoded.get('error_type', 'Error')}: {decoded.get('error_message', message)}"
        except json.JSONDecodeError:
            pass
    elif isinstance(error, dict):
        message = json.dumps(error, ensure_ascii=False)
    output = status.get("output")
    if isinstance(output, dict):
        if output.get("error") and not message:
            message = str(output["error"])
        if output.get("error_type"):
            message = f"[{output['error_type']}] {message}"
    return message or f"status {status.get('status')}"


def _price_per_sec() -> float:
    try:
        return float(os.environ.get("TTS_GPU_PRICE_PER_SEC", "") or DEFAULT_PRICE_PER_SEC)
    except ValueError:
        return DEFAULT_PRICE_PER_SEC


def _report_completed(job: dict, status: dict, args: argparse.Namespace) -> bool:
    output = status.get("output")
    name = job["name"]
    if isinstance(output, dict) and output.get("audio_base64"):
        try:
            out_path = save_output(output, job["out"], args.save_meta)
        except OSError as exc:
            # Mis. file .mp3 lama sedang dibuka editor video (Windows mengunci file) -> pakai nama cadangan.
            fallback = job["out"].with_name(f"{job['out'].stem}-{str(job.get('id', 'hasil'))[:8]}.mp3")
            print(f"[{name}] gagal menulis {job['out']} ({exc}); mencoba {fallback.name}", file=sys.stderr)
            try:
                out_path = save_output(output, fallback, args.save_meta)
            except OSError as exc2:
                print(f"[{name}] GAGAL menyimpan MP3: {exc2}", file=sys.stderr)
                return False
        size_mb = output.get("size_bytes", 0) / 1_000_000
        stats = output.get("stats") or {}
        print(f"[{name}] SELESAI -> {out_path}")
        if output.get("voice_name"):
            print(f"   suara {output['voice_name']} (voice_id {output.get('voice_id')})")
        print(
            f"   durasi {output.get('duration_sec', 0):.1f} s | {output.get('bitrate')} | {size_mb:.2f} MB | "
            f"{stats.get('chunks', '?')} chunk | RTF {stats.get('rtf', '?')}"
        )
        execution_sec = (status.get("executionTime") or 0) / 1000.0
        delay_sec = (status.get("delayTime") or 0) / 1000.0
        price = _price_per_sec()
        engine = output.get("engine") or {}
        worker = output.get("worker") or {}
        print(
            f"   eksekusi {execution_sec:.1f} s (antre+cold start {delay_sec:.1f} s) ≈ ${execution_sec * price:.4f} "
            f"(tarif ${price}/s; belum termasuk cold start & idle)"
        )
        if worker.get("cold_start"):
            print(f"   cold start: model dimuat {engine.get('load_sec', '?')} s sebelum job ini")
        for warning in output.get("warnings") or []:
            print(f"   ! {warning}")
        return True
    if isinstance(output, dict) and output.get("error"):
        print(f"[{name}] GAGAL: {describe_error(status)}", file=sys.stderr)
        return False
    print(f"[{name}] SELESAI:")
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return True


def _handle_status(job: dict, status: dict, args: argparse.Namespace) -> None:
    state = status.get("status") or "UNKNOWN"
    if state != job.get("last_status"):
        job["last_status"] = state
        extra = ""
        if status.get("delayTime") is not None and state != "IN_QUEUE":
            extra = f" (antre {status['delayTime'] / 1000:.1f} s)"
        print(f"[{job['name']}] {state}{extra}")
    output = status.get("output")
    if state == "IN_PROGRESS" and isinstance(output, dict) and "done" in output:
        progress = (output.get("done"), output.get("total"))
        if progress != job.get("last_progress"):
            job["last_progress"] = progress
            print(f"[{job['name']}]   progres chunk {progress[0]}/{progress[1]}")
    if args.verbose:
        shown = {k: v for k, v in status.items() if k != "output"}
        print(f"   status: {json.dumps(shown, ensure_ascii=False)}")
    if state in TERMINAL_STATUSES:
        job["done"] = True
        if state == "COMPLETED":
            job["ok"] = _report_completed(job, status, args)
        else:
            job["ok"] = False
            print(f"[{job['name']}] {state}: {describe_error(status)}", file=sys.stderr)


def cancel_pending(client: RunPodClient, jobs: list[dict]) -> None:
    for job in jobs:
        if job.get("id") and not job.get("done"):
            try:
                client.cancel(job["id"])
                print(f"[{job['name']}] dibatalkan (job {job['id']}) agar tidak membayar GPU yang tidak dipakai.")
            except RunPodError as exc:
                print(f"[{job['name']}] gagal membatalkan job {job['id']}: {exc}", file=sys.stderr)
            job["done"] = True


def poll_jobs(
    client: RunPodClient,
    jobs: list[dict],
    args: argparse.Namespace,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Polling /status semua job sampai selesai. Ctrl+C -> /cancel lalu KeyboardInterrupt diteruskan.

    ``args.timeout`` berlaku PER JOB, dihitung sejak job mulai diproses (IN_PROGRESS), sehingga batch
    panjang yang antre di 1 worker tidak ikut dibatalkan. Bila tidak ada kemajuan sama sekali selama
    ``args.timeout`` (mis. GPU tidak tersedia / Max workers 0), job yang tersisa dibatalkan.
    """
    timeout = float(args.timeout)
    last_activity = clock()
    try:
        while True:
            pending = [job for job in jobs if job.get("id") and not job.get("done")]
            if not pending:
                return
            for job in pending:
                try:
                    status = client.status(job["id"])
                except RunPodError as exc:
                    print(f"[{job['name']}] gagal cek status: {exc}", file=sys.stderr)
                    if exc.status == 404:
                        job["done"], job["ok"] = True, False
                    continue
                before = (job.get("last_status"), job.get("last_progress"))
                try:
                    _handle_status(job, status, args)
                except Exception as exc:  # noqa: BLE001 - satu job bermasalah tidak boleh menghentikan yang lain
                    print(f"[{job['name']}] gagal memproses hasil: {type(exc).__name__}: {exc}", file=sys.stderr)
                    job["done"], job["ok"] = True, False
                if job.get("last_status") == "IN_PROGRESS" and "started_at" not in job:
                    job["started_at"] = clock()
                if (job.get("last_status"), job.get("last_progress")) != before or job.get("done"):
                    last_activity = clock()
            now = clock()
            for job in jobs:
                if job.get("done") or not job.get("id"):
                    continue
                if job.get("last_status") == "IN_PROGRESS":
                    last_activity = now
                started_at = job.get("started_at")
                if started_at is not None and now - started_at > timeout:
                    print(f"[{job['name']}] melebihi batas {timeout:g} s sejak mulai diproses; membatalkan.",
                          file=sys.stderr)
                    cancel_pending(client, [job])
            if any(job.get("id") and not job.get("done") for job in jobs) and now - last_activity > timeout:
                print(f"Tidak ada kemajuan selama {timeout:g} s (GPU tidak tersedia / Max workers 0?); "
                      "membatalkan job yang tersisa.", file=sys.stderr)
                cancel_pending(client, jobs)
                return
            if all(job.get("done") for job in jobs if job.get("id")):
                return
            sleep(float(args.poll_interval))
    except KeyboardInterrupt:
        print("\nDihentikan (Ctrl+C).", file=sys.stderr)
        cancel_pending(client, jobs)
        raise


def _payload(job_input: dict, args: argparse.Namespace) -> dict:
    payload: dict[str, Any] = {"input": job_input}
    if args.execution_timeout:
        payload["policy"] = {"executionTimeout": int(float(args.execution_timeout) * 1000)}
    return payload


def run_async(client: RunPodClient, jobs: list[dict], args: argparse.Namespace) -> None:
    try:
        for job in jobs:
            size = len(json.dumps(job["payload"]).encode("utf-8"))
            if size > RUN_PAYLOAD_LIMIT:
                print(f"[{job['name']}] payload {size / 1e6:.1f} MB melebihi batas /run (10 MB).", file=sys.stderr)
                job["done"], job["ok"] = True, False
                continue
            try:
                response = client.run(job["payload"])
            except RunPodError as exc:
                print(f"[{job['name']}] gagal dikirim: {exc}", file=sys.stderr)
                job["done"], job["ok"] = True, False
                continue
            job["id"] = response.get("id")
            if not job["id"]:
                print(f"[{job['name']}] respons /run tanpa id: {_short(json.dumps(response))}", file=sys.stderr)
                job["done"], job["ok"] = True, False
                continue
            print(f"[{job['name']}] dikirim: job {job['id']} ({response.get('status', 'IN_QUEUE')})")
    except KeyboardInterrupt:
        print("\nDihentikan saat mengirim; membatalkan job yang sudah terkirim.", file=sys.stderr)
        cancel_pending(client, jobs)
        raise
    poll_jobs(client, jobs, args)


def run_sync(client: RunPodClient, jobs: list[dict], args: argparse.Namespace) -> None:
    wait_ms = int(min(float(args.timeout), RUNSYNC_MAX_WAIT_SEC) * 1000)
    for job in jobs:
        size = len(json.dumps(job["payload"]).encode("utf-8"))
        if size > RUNSYNC_PAYLOAD_LIMIT:
            print(f"[{job['name']}] payload {size / 1e6:.1f} MB melebihi batas /runsync (20 MB).", file=sys.stderr)
            job["done"], job["ok"] = True, False
            continue
        print(f"[{job['name']}] mengirim /runsync (menunggu maks. {wait_ms // 1000} s)...")
        try:
            response = client.run_sync(job["payload"], wait_ms)
        except RunPodError as exc:
            print(f"[{job['name']}] gagal: {exc}", file=sys.stderr)
            job["done"], job["ok"] = True, False
            continue
        job["id"] = response.get("id")
        _handle_status(job, response, args)
        if not job.get("done"):
            if not job["id"]:
                print(f"[{job['name']}] respons tanpa id: {_short(json.dumps(response))}", file=sys.stderr)
                job["done"], job["ok"] = True, False
                continue
            poll_jobs(client, [job], args)


def run_preview(paths: list[Path], args: argparse.Namespace) -> int:
    try:
        import script_parser
    except ImportError:
        print("script_parser.py tidak ditemukan di folder yang sama dengan client_local.py.", file=sys.stderr)
        return 2
    code = 0
    for path in paths:
        job_input = build_job_input(path, args)
        options = job_input.get("options", {})
        config = script_parser.ParserConfig(
            default_emotion=script_parser.canonical_emotion(options.get("default_emotion", "default")) or "default",
            lexicon=options.get("lexicon") or None,
            normalize=bool(options.get("normalize_text", True)),
            max_chars_per_chunk=int(options.get("max_chars_per_chunk", 200)),
        )
        print(f"===== {path.name} =====")
        try:
            if "segments" in job_input:
                result = script_parser.parse_segments(job_input["segments"], config)
            else:
                result = script_parser.parse_tagged_script(job_input.get("script", job_input.get("text", "")), config)
        except script_parser.ScriptParseError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            code = 1
            continue
        print(script_parser.format_preview(result))
    return code


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Kirim naskah ke RunPod Serverless TTS (VoxCPM2) dan simpan hasilnya sebagai MP3.",
    )
    parser.add_argument("files", nargs="*", help="File naskah .txt (bertag) atau .json (segmen)")
    parser.add_argument("-o", "--output", help="Path output .mp3 (hanya untuk 1 file input)")
    parser.add_argument("--out-dir", help="Folder output (default: env TTS_OUTPUT_DIR atau folder naskah)")
    parser.add_argument("--mode", choices=("run", "runsync"), help="run (async+polling, default) atau runsync")
    parser.add_argument("--emotion", help="Emosi awal bila naskah tidak diawali tag (default: default)")
    parser.add_argument("--voice-id", help="Pembicara dari katalog suara, id atau nama (default: env TTS_VOICE_ID, "
                                           "lalu default katalog)")
    parser.add_argument("--bitrate", help="Bitrate MP3, mis. 128k")
    parser.add_argument("--lufs", help="Target loudness, mis. -16 (atau 'off')")
    parser.add_argument("--crossfade-ms", type=float, help="Crossfade antar potongan (ms), disarankan 20-50")
    parser.add_argument("--seed", type=int, help="Seed agar hasil bisa diulang")
    parser.add_argument("--lexicon", help="File JSON leksikon pelafalan tambahan")
    parser.add_argument("--inline-voices", help="Folder berisi <nama>.wav + <nama>.txt untuk dikirim langsung")
    parser.add_argument("--option", action="append", metavar="KEY=VALUE", help="Opsi lanjutan (VALUE JSON), bisa berulang")
    parser.add_argument("--save-meta", action="store_true", help="Simpan metadata (timeline, peringatan) ke <nama>.meta.json")
    parser.add_argument("--preview", action="store_true", help="Parse naskah secara lokal saja (tanpa GPU/biaya)")
    parser.add_argument("--timeout", type=float, help="Batas waktu tunggu total per batch (detik, default 1800)")
    parser.add_argument("--poll-interval", type=float, help="Interval polling /status (detik, default 3)")
    parser.add_argument("--execution-timeout", type=float, help="Override execution timeout job (detik)")
    parser.add_argument("--env-file", help="Path file .env (default: .env di folder script, lalu folder kerja)")
    parser.add_argument("--action", choices=("warmup", "list_voices", "health"), help="Aksi tanpa audio")
    parser.add_argument("--endpoint-health", action="store_true", help="Tampilkan GET /health endpoint")
    parser.add_argument("-v", "--verbose", action="store_true", help="Tampilkan detail respons")
    return parser


def _load_env(args: argparse.Namespace) -> None:
    if args.env_file:
        if not Path(args.env_file).is_file():
            raise UsageError(f"File env tidak ditemukan: {args.env_file}")
        apply_env(load_env_file(args.env_file))
        return
    for candidate in (Path(__file__).resolve().parent / ".env", Path.cwd() / ".env"):
        if candidate.is_file():
            apply_env(load_env_file(candidate))
            return


def main(argv: list[str] | None = None) -> int:
    _setup_console()
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        _load_env(args)
        args.mode = args.mode or (os.environ.get("TTS_MODE", "").strip().lower() or "run")
        if args.mode not in ("run", "runsync"):
            raise UsageError("TTS_MODE harus 'run' atau 'runsync'.")
        if args.timeout is None:
            args.timeout = _env_float("TTS_TIMEOUT") or 1800.0
        if args.poll_interval is None:
            env_poll = _env_float("TTS_POLL_INTERVAL")
            args.poll_interval = env_poll if env_poll is not None else 3.0
        if args.timeout <= 0 or args.poll_interval < 0:
            raise UsageError("Timeout harus > 0 dan interval polling >= 0 (detik).")
        paths = [Path(p) for p in args.files]
        if args.output and len(paths) != 1:
            raise UsageError("--output hanya bisa dipakai dengan tepat 1 file input.")
        if args.preview:
            if not paths:
                raise UsageError("--preview butuh minimal 1 file naskah.")
            return run_preview(paths, args)
        if not paths and not args.action and not args.endpoint_health:
            parser.print_help()
            return 2

        client = RunPodClient(
            os.environ.get("RUNPOD_API_KEY", "").strip(),
            os.environ.get("RUNPOD_ENDPOINT_ID", "").strip(),
            os.environ.get("RUNPOD_API_BASE", "").strip() or DEFAULT_API_BASE,
        )
        if args.endpoint_health:
            print(json.dumps(client.health(), indent=2, ensure_ascii=False))
            if not paths and not args.action:
                return 0

        jobs: list[dict] = []
        if args.action:
            action_input: dict[str, Any] = {"action": args.action}
            voice_id = _voice_id_from(args)
            if args.action == "list_voices" and voice_id is not None:
                action_input["voice_id"] = voice_id
            jobs.append({"name": args.action, "out": None, "payload": _payload(action_input, args)})
        outputs: dict[str, str] = {}
        for path in paths:
            out_path = default_output_path(path, args)
            key = os.path.normcase(str(out_path.resolve()))
            if key in outputs:
                raise UsageError(
                    f"Output bentrok: {path} dan {outputs[key]} sama-sama akan ditulis ke {out_path}. "
                    "Ganti nama salah satu file atau pakai --out-dir berbeda."
                )
            outputs[key] = str(path)
            jobs.append({
                "name": path.stem,
                "out": out_path,
                "payload": _payload(build_job_input(path, args), args),
            })
        if args.mode == "runsync":
            run_sync(client, jobs, args)
        else:
            run_async(client, jobs, args)
        failed = [job["name"] for job in jobs if not job.get("ok")]
        if failed:
            print(f"Selesai dengan kegagalan: {', '.join(failed)}", file=sys.stderr)
            return 1
        return 0
    except UsageError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except RunPodError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
