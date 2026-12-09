"""Logika job: cek naskah gratis, kirim ke Runpod, terima hasil (webhook/polling), simpan MP3, beri link."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import math
import os
import re
import secrets
import shutil
import sqlite3
import time
import unicodedata
from collections import OrderedDict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Coroutine
from urllib.parse import quote

from . import script_parser
from .config import Config
from .runpod_client import RunpodClient, RunpodError
from .store import TERMINAL_STATUSES, JobStore
from .voices import SPEAKER_ID_RE, Speaker, VoiceCatalogCache

logger = logging.getLogger(__name__)

BITRATES = ("48k", "64k", "96k", "128k", "160k", "192k")
OUTPUT_SAMPLE_RATES = (24000, 44100, 48000)
CLONE_MODES = ("ref_continuation", "continuation", "reference")
RUN_OUTPUT_LIMIT_MB = 9.5  # /run Runpod membatasi output 10 MB; worker sendiri mengizinkan 19,5 (untuk /runsync)

# Cermin gpu/handler.py::_option_specs: (jenis, batas bawah / pilihan, batas atas). Dicek GRATIS sebelum GPU dipakai.
OPTION_SPECS: dict[str, tuple[str, Any, Any]] = {
    "default_emotion": ("emotion", None, None),
    "normalize_text": ("bool", None, None),
    "lexicon": ("lexicon", None, None),
    "max_chars_per_chunk": ("int", 60, 600),
    "sentence_pause": ("number", 0.0, 3.0),
    "clause_pause": ("number", 0.0, 2.0),
    "paragraph_pause": ("number", 0.0, 5.0),
    "crossfade_ms": ("number", 0.0, 100.0),
    "cfg_value": ("number", 1.0, 3.0),
    "inference_timesteps": ("int", 4, 30),
    "clone_mode": ("choice", CLONE_MODES, None),
    "seed": ("int_or_null", 0, 2**31 - 1),
    "quality_retries": ("int", 0, 3),
    "trim_silence": ("bool", None, None),
    "target_lufs": ("number_or_null", -30.0, -8.0),
    "true_peak_db": ("number", -6.0, 0.0),
    "mp3_bitrate": ("choice", BITRATES, None),
    "output_sample_rate": ("int_choice_or_null", OUTPUT_SAMPLE_RATES, None),
    "max_output_mb": ("number", 1.0, RUN_OUTPUT_LIMIT_MB),
    "return_timeline": ("bool", None, None),
}
ALLOWED_OPTIONS = frozenset(OPTION_SPECS)
MAX_LEXICON_ENTRIES = 200            # lebih ketat dari worker (2000) agar parsing tetap cepat (< ±1 s)
MAX_LEXICON_KEY = 64
MAX_LEXICON_VALUE = 256

RESULT_RETENTION_SEC = 30 * 60       # Runpod menyimpan hasil /run selama 30 menit
MAX_WAIT_SEC = 120                   # wait_seconds maksimal get_voiceover
CALL_GRACE_SEC = 30                  # sisa waktu untuk satu cek status terakhir (total < 240 s claude.ai)
BATCH_SUBMIT_BUDGET_SEC = 180        # batas waktu mengirim satu batch
VOICES_REFRESH_BUDGET_SEC = 180      # batas waktu refresh_voices
VOICES_JOB_MAX_AGE_SEC = 30 * 60
CHARS_PER_SEC = 14.0                 # estimasi durasi (sama dengan script_parser.format_preview)
WORKER_CHARS_PER_SEC = 13.0          # rumus pra-cek ukuran output di worker (gpu/handler.py)
RTF_ESTIMATE = 0.9                   # A4500: ±0,6 (hangat) s.d. ±0,9 (job pertama), uji 2026-12-05
COLD_START_SEC = 72.0                # cold start terukur dengan model + cache compile di volume
MIN_EXEC_TIMEOUT_SEC = 600           # sama dengan timeout endpoint
MAX_EXEC_TIMEOUT_SEC = 1800
ADOPT_LIMIT_PER_MIN = 30
RESULT_CHAR_BUDGET = 90_000          # hasil tool claude.ai dibatasi ±150.000 karakter
ERROR_SNIPPET_CHARS = 300
_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{20,64}$")
_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9-]{8,100}$")
_VOICE_NAME_RE = re.compile(r"^[a-z0-9_-]{1,40}$")


class JobError(ValueError):
    """Kesalahan yang aman ditampilkan ke pengguna (Bahasa Indonesia)."""


class StorageError(JobError):
    """Gagal menyimpan MP3 di server (mis. disk penuh). Job dibiarkan tertunda agar bisa dicoba lagi."""


class UncertainSubmitError(JobError):
    """Koneksi putus saat /run: Runpod mungkin sudah menerima job ini."""


def _iso(ts: float | None) -> str | None:
    if not ts:
        return None
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds")


def safe_output_name(name: Any, fallback: str) -> str:
    raw = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode("ascii")
    raw = _NAME_RE.sub("-", raw).strip("-._")[:80]
    if raw.lower().endswith(".mp3"):
        raw = raw[:-4].rstrip("-._")
    return raw or fallback


def _looks_like_mp3(data: bytes) -> bool:
    return data[:3] == b"ID3" or (len(data) > 1 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0)


def _explicit_voice(value: Any) -> bool:
    """Apakah pemanggil memilih pembicara (bukan None / teks kosong)?"""
    return value is not None and not (isinstance(value, str) and not value.strip())


def _requested_voice(value: Any) -> str | None:
    """Nilai voice_id persis seperti diketik pemanggil (tanpa spasi di tepi), atau None bila tidak dipilih."""
    return script_parser.canonical_speaker(value) if _explicit_voice(value) else None


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_option(key: str, kind: str, low: Any, high: Any, value: Any) -> Any:
    if kind == "bool":
        if not isinstance(value, bool):
            raise JobError(f"Opsi '{key}' harus true atau false.")
        return value
    if kind in ("int", "int_or_null"):
        if value is None and kind == "int_or_null":
            return None
        if not _is_int(value) or not low <= value <= high:
            raise JobError(f"Opsi '{key}' harus bilangan bulat {low}-{high}.")
        return value
    if kind in ("number", "number_or_null"):
        if value is None and kind == "number_or_null":
            return None
        if not _is_number(value) or not low <= value <= high:
            extra = " (server ini memakai /run Runpod yang dibatasi 10 MB)" if key == "max_output_mb" else ""
            raise JobError(f"Opsi '{key}' harus angka {low:g} sampai {high:g}{extra}.")
        return value
    if kind == "choice":
        if not isinstance(value, str) or value.strip().lower() not in low:
            raise JobError(f"Opsi '{key}' harus salah satu dari: {', '.join(low)}.")
        return value.strip().lower()
    if kind == "int_choice_or_null":
        if value is None:
            return None
        if not _is_int(value) or value not in low:
            raise JobError(f"Opsi '{key}' harus salah satu dari: {', '.join(map(str, low))} (atau null).")
        return value
    if kind == "emotion":
        name = script_parser.canonical_emotion(value) if isinstance(value, str) else ""
        if not _VOICE_NAME_RE.match(name or ""):
            raise JobError(f"Opsi '{key}' harus nama suara/emosi yang valid (mis. default, santai).")
        return name
    if kind == "lexicon":
        if not isinstance(value, dict):
            raise JobError(f"Opsi '{key}' harus objek {{\"kata\": \"pelafalan\"}}.")
        if len(value) > MAX_LEXICON_ENTRIES:
            raise JobError(f"Opsi '{key}' maksimal {MAX_LEXICON_ENTRIES} entri per request di server ini.")
        lexicon: dict[str, str] = {}
        for word, spoken in value.items():
            if not isinstance(word, str) or not isinstance(spoken, str) or not word.strip():
                raise JobError(f"Opsi '{key}': kunci dan nilai harus string tidak kosong (masalah di {word!r}).")
            if len(word) > MAX_LEXICON_KEY or len(spoken) > MAX_LEXICON_VALUE:
                raise JobError(
                    f"Opsi '{key}': kunci maksimal {MAX_LEXICON_KEY} karakter dan nilai maksimal "
                    f"{MAX_LEXICON_VALUE} karakter."
                )
            lexicon[word.strip()] = spoken.strip()
        return lexicon
    raise JobError(f"Opsi '{key}' tidak didukung.")  # pragma: no cover


class JobService:
    def __init__(self, cfg: Config, store: JobStore | None = None, runpod: RunpodClient | None = None) -> None:
        self.cfg = cfg
        self.store = store or JobStore(cfg.db_path)
        self.runpod = runpod or RunpodClient(cfg)
        cfg.audio_dir.mkdir(parents=True, exist_ok=True)
        self.voices = VoiceCatalogCache(cfg)
        self._lexicon = self._load_lexicon()
        self._locks: dict[str, asyncio.Lock] = {}
        self._events: dict[str, asyncio.Event] = {}
        self._tasks: list[asyncio.Task] = []
        self._background: set[asyncio.Task] = set()
        self._stopping = asyncio.Event()
        self._reserved = 0
        self._voices_job: dict[str, Any] | None = None
        self._voices_lock = asyncio.Lock()
        self._webhook_inflight: set[str] = set()
        self._adopt_seen: OrderedDict[str, float] = OrderedDict()
        self._adopt_times: deque[float] = deque()
        self.webhook_retry_delays: tuple[float, ...] = (0, 2, 5, 10)

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        self._stopping.clear()
        self._tasks = [
            asyncio.create_task(self._poll_loop(), name="marclabs-poller"),
            asyncio.create_task(self._cleanup_loop(), name="marclabs-cleanup"),
        ]

    async def stop(self) -> None:
        self._stopping.set()
        for event in self._events.values():
            event.set()  # bangunkan get_voiceover yang sedang menunggu
        for task in [*self._tasks, *self._background]:
            task.cancel()
        await asyncio.gather(*self._tasks, *self._background, return_exceptions=True)
        self._tasks = []
        self._background.clear()
        await self.runpod.aclose()
        self.store.close()

    def _spawn(self, coro: Coroutine[Any, Any, Any], name: str) -> None:
        task = asyncio.create_task(coro, name=name)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def drain(self) -> None:
        """Tunggu semua pekerjaan webhook di background selesai (dipakai tes)."""
        while self._background:
            await asyncio.gather(*list(self._background), return_exceptions=True)

    # ------------------------------------------------------------------ helpers
    def _load_lexicon(self) -> dict[str, str]:
        path = self.cfg.lexicon_file
        if not path:
            return {}
        try:
            return script_parser.load_lexicon_file(path)
        except (script_parser.ScriptParseError, OSError) as exc:
            logger.warning("Leksikon lokal %s diabaikan: %s", path, exc)
            return {}

    def _lock(self, job_id: str) -> asyncio.Lock:
        return self._locks.setdefault(job_id, asyncio.Lock())

    def _event(self, job_id: str) -> asyncio.Event:
        return self._events.setdefault(job_id, asyncio.Event())

    def _wake(self, job_id: str) -> None:
        self._event(job_id).set()

    def _require_row(self, job_id: str) -> dict[str, Any]:
        row = self.store.get(str(job_id or "").strip())
        if row is None:
            raise JobError(f"Job '{job_id}' tidak dikenal oleh server ini. Lihat list_voiceovers untuk job terbaru.")
        return row

    def _reserve(self, count: int) -> None:
        """Pesan slot job secara atomik (tanpa await di antara cek & tambah) agar batas tidak tertembus paralel."""
        used = self.store.count_pending() + self._reserved
        if used + count > self.cfg.max_pending_jobs:
            raise JobError(
                f"Batas {self.cfg.max_pending_jobs} job yang belum selesai tercapai ({used} sedang berjalan/antre). "
                "Tunggu sebagian selesai dulu."
            )
        self._reserved += count

    def _release(self, count: int = 1) -> None:
        self._reserved = max(0, self._reserved - count)

    def _check_script(self, script: Any) -> str:
        if not isinstance(script, str) or not script.strip():
            raise JobError("Naskah kosong.")
        if len(script) > self.cfg.max_script_chars:
            raise JobError(
                f"Naskah {len(script)} karakter, maksimal {self.cfg.max_script_chars} per job. "
                "Pecah menjadi beberapa job (satu bagian video per job)."
            )
        return script

    def _clean_options(self, options: Any) -> dict[str, Any]:
        if options is None:
            return {}
        if not isinstance(options, dict):
            raise JobError("options harus berupa objek JSON, mis. {\"mp3_bitrate\": \"128k\"}.")
        unknown = sorted(set(options) - ALLOWED_OPTIONS)
        if unknown:
            raise JobError(
                f"Opsi tidak dikenal: {', '.join(unknown)}. Opsi yang tersedia: {', '.join(sorted(ALLOWED_OPTIONS))}."
            )
        return {key: _check_option(key, *OPTION_SPECS[key], value) for key, value in options.items()}

    def _job_speaker(self, voice_id: Any) -> Speaker:
        """Pembicara untuk seluruh job: ``voice_id`` (id/nama) atau default katalog. Dicek gratis."""
        if voice_id is None or (isinstance(voice_id, str) and not voice_id.strip()):
            return self.voices.default
        if isinstance(voice_id, bool) or not isinstance(voice_id, (str, int)):
            raise JobError("voice_id harus berupa id atau nama pembicara, mis. \"kPqRzXaB\" atau \"efrizal1\".")
        if not SPEAKER_ID_RE.fullmatch(script_parser.canonical_speaker(voice_id)):
            # Aturan yang sama dengan worker (huruf/angka ASCII, '-', '_'): yang lolos di sini juga lolos di worker.
            raise JobError(f"voice_id tidak valid ({voice_id!r}); pakai huruf, angka, '-' atau '_' (maks. 64).")
        speaker = self.voices.resolve(voice_id)
        if speaker is None:
            raise JobError(
                f"voice_id '{script_parser.canonical_speaker(voice_id)}' tidak ada di katalog suara. Tersedia: "
                f"{self.voices.available()}. Bila pembicara baru saja ditambahkan di volume, panggil refresh_voices "
                "dulu."
            )
        return speaker

    def _speaker_problems(self, result: script_parser.ParseResult) -> tuple[dict[str, Speaker], list[str]]:
        """Pembicara dari tag [suara: ...] -> (pemetaan yang dikenal, daftar masalah)."""
        known: dict[str, Speaker] = {}
        problems: list[str] = []
        if result.speakers and self.voices.mode == "lama":
            problems.append(
                "Worker belum punya katalog suara (voices/catalog.json), jadi tag [suara: ...] belum bisa dipakai. "
                "Hapus tag itu atau siapkan katalognya dulu."
            )
            return known, problems
        if result.speakers and self.voices.mode == "bawaan":
            problems.append(
                "Katalog pembicara belum pernah dibaca dari worker, jadi tag [suara: ...] belum bisa dicek. Panggil "
                "refresh_voices sekali dulu."
            )
            return known, problems
        reported: set[str] = set()
        for tag in result.speakers:
            speaker = self.voices.resolve(tag)
            if speaker is None:
                if tag.lower() in reported:
                    continue  # ejaan lain dari pembicara yang sama sudah dilaporkan
                reported.add(tag.lower())
                problems.append(
                    f"Pembicara '{tag}' di tag [suara: {tag}] tidak ada di katalog suara. Tersedia: "
                    f"{self.voices.available()}. Bila baru ditambahkan di volume, panggil refresh_voices dulu."
                )
            else:
                known[tag] = speaker
        return known, problems

    def _parse(self, script: str, opts: dict[str, Any]) -> script_parser.ParseResult:
        """Parse sinkron (dipanggil lewat asyncio.to_thread agar tidak membekukan server)."""
        lexicon = dict(self._lexicon)
        lexicon.update(opts.get("lexicon") or {})
        try:
            config = script_parser.ParserConfig(
                default_emotion=opts.get("default_emotion", "default"),
                known_emotions=(
                    set(self.cfg.known_voices) | set(script_parser.DEFAULT_EMOTIONS) | self.voices.all_styles()
                ),
                normalize=bool(opts.get("normalize_text", True)),
                lexicon=lexicon or None,
                max_chars_per_chunk=int(opts.get("max_chars_per_chunk", 200)),
                sentence_pause=float(opts.get("sentence_pause", 0.30)),
                clause_pause=float(opts.get("clause_pause", 0.15)),
                paragraph_pause=float(opts.get("paragraph_pause", 0.60)),
            )
            return script_parser.parse_tagged_script(script, config)
        except script_parser.ScriptParseError as exc:
            raise JobError(f"Naskah tidak valid: {exc}") from exc
        except (TypeError, ValueError) as exc:
            raise JobError(f"Opsi tidak valid: {exc}") from exc

    def _worker_limit_problem(self, result: script_parser.ParseResult, opts: dict[str, Any]) -> tuple[str, str] | None:
        """Aturan yang sama dengan worker (gpu/handler.py). Mengembalikan (jenis, pesan) bila naskah akan ditolak."""
        if result.total_chars > self.cfg.max_script_chars:
            return "chars", (
                f"Setelah normalisasi (angka dieja, leksikon diterapkan) naskah menjadi {result.total_chars} karakter "
                f"ucapan; worker menolak di atas {self.cfg.max_script_chars}. Pecah menjadi beberapa job."
            )
        max_mb = float(opts.get("max_output_mb", RUN_OUTPUT_LIMIT_MB))
        worker_sec = result.total_chars / WORKER_CHARS_PER_SEC + result.total_pause
        if worker_sec * 8000.0 > max_mb * 1_000_000 * 1.25:
            return "size", (
                f"Perkiraan audio ±{worker_sec / 60:.1f} menit terlalu panjang untuk satu job (batas output "
                f"{max_mb:g} MB). Pecah naskah menjadi beberapa job."
            )
        return None

    async def _parse_checked(self, script: str, opts: dict[str, Any]) -> script_parser.ParseResult:
        result = await asyncio.to_thread(self._parse, script, opts)
        problem = self._worker_limit_problem(result, opts)
        if problem:
            raise JobError(problem[1])
        _, speaker_problems = self._speaker_problems(result)
        if speaker_problems:
            raise JobError(" ".join(speaker_problems))
        return result

    @staticmethod
    def _estimate_sec(result: script_parser.ParseResult) -> float:
        return result.total_chars / CHARS_PER_SEC + result.total_pause

    def _preview_dict(
        self,
        result: script_parser.ParseResult,
        extra_warnings: list[str] | None = None,
        job_speaker: Speaker | None = None,
    ) -> dict[str, Any]:
        job_speaker = job_speaker or self.voices.default
        tagged, _ = self._speaker_problems(result)
        segments = []
        fallback: list[tuple[str, str]] = []
        used_speakers: list[str] = []
        used = 0
        hidden = 0
        for seg in result.segments:
            speaker = job_speaker if seg.speaker is None else tagged.get(seg.speaker)
            styles = set(speaker.styles) if speaker is not None else set()
            voice = seg.emotion if seg.emotion in styles else "default"
            if seg.text and speaker is not None:
                if seg.emotion not in styles and (speaker.name, seg.emotion) not in fallback:
                    fallback.append((speaker.name, seg.emotion))
                if speaker.name not in used_speakers:
                    used_speakers.append(speaker.name)
            item = {
                "index": seg.index,
                "pembicara": speaker.name if speaker is not None else seg.speaker,
                "emosi": seg.emotion,
                "suara": voice,
                "teks": seg.raw_text,
                "teks_tts": [chunk.text for chunk in seg.chunks],
                "jeda_setelah_detik": round(seg.pause_after, 2),
            }
            size = len(json.dumps(item, ensure_ascii=False))
            if used + size > RESULT_CHAR_BUDGET:
                hidden += 1  # hasil tool tetap ringkas; naskah tetap diproses utuh
                continue
            used += size
            segments.append(item)
        warnings = list(result.warnings) + [
            f"Gaya '{style}' belum direkam untuk pembicara {name}; bagian itu memakai suara 'default' milik {name}."
            for name, style in fallback
        ] + list(extra_warnings or [])
        if hidden:
            warnings.append(f"Daftar segmen dipotong: {hidden} segmen tidak ditampilkan agar hasil tetap ringkas.")
        est = self._estimate_sec(result)
        return {
            "pembicara": {"voice_id": job_speaker.id, "nama": job_speaker.name},
            "pembicara_dipakai": used_speakers,
            "segmen_terpotong": hidden,
            "segmen": segments,
            "jumlah_segmen": len(result.segments),
            "jumlah_chunk": result.chunk_count,
            "total_karakter": result.total_chars,
            "total_jeda_detik": round(result.total_pause, 1),
            "estimasi_durasi_detik": round(est, 1),
            "perkiraan_biaya_gpu_usd": round(est * RTF_ESTIMATE * self.cfg.gpu_price_per_sec, 4),
            "catatan_biaya": (
                f"Perkiraan kasar. Tambah ±${COLD_START_SEC * self.cfg.gpu_price_per_sec:.3f} (cold start "
                f"±{COLD_START_SEC:.0f} detik) bila worker sedang mati."
            ),
            "peringatan": warnings,
        }

    def file_url(self, row: dict[str, Any], download: bool = True) -> str:
        url = f"{self.cfg.public_base_url}/files/{row['file_token']}/{quote(row['file_name'])}"
        return url if download else f"{url}?inline=1"

    # ------------------------------------------------------------------ tools
    def preview(self, script: Any, options: Any = None, voice_id: Any = None) -> dict[str, Any]:
        """Sinkron: panggil lewat asyncio.to_thread."""
        script = self._check_script(script)
        opts = self._clean_options(options)
        speaker = self._job_speaker(voice_id)
        result = self._parse(script, opts)
        problem = self._worker_limit_problem(result, opts)
        if problem and problem[0] == "chars":
            raise JobError(problem[1])  # hasil preview akan terlalu besar; tolak dengan pesan jelas
        extra = [f"AKAN DITOLAK WORKER: {problem[1]}"] if problem else []
        extra += [f"AKAN DITOLAK: {message}" for message in self._speaker_problems(result)[1]]
        return self._preview_dict(result, extra or None, speaker)

    async def submit(
        self, script: Any, output_name: Any = None, options: Any = None, voice_id: Any = None
    ) -> dict[str, Any]:
        script = self._check_script(script)
        opts = self._clean_options(options)
        speaker = self._job_speaker(voice_id)
        result = await self._parse_checked(script, opts)
        fallback = f"voiceover-{time.strftime('%Y%m%d-%H%M%S')}"
        self._reserve(1)
        try:
            return await self._submit_parsed(
                script, output_name, fallback, opts, result, speaker=speaker, requested=_requested_voice(voice_id)
            )
        finally:
            self._release(1)

    async def submit_batch(
        self, items: list[dict[str, Any]], options: Any = None, voice_id: Any = None
    ) -> dict[str, Any]:
        if not isinstance(items, list) or not items:
            raise JobError("items harus berupa daftar naskah yang tidak kosong.")
        if len(items) > self.cfg.max_batch:
            raise JobError(f"Maksimal {self.cfg.max_batch} naskah per batch; kirim sisanya di batch berikutnya.")
        opts = self._clean_options(options)
        batch_speaker = self._job_speaker(voice_id)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        deadline = time.monotonic() + BATCH_SUBMIT_BUDGET_SEC  # mencakup parsing + pengiriman (< 240 s)
        parsed: list[tuple[str, Any, str, script_parser.ParseResult]] = []
        speakers: list[tuple[Speaker, str | None]] = []
        problems: list[str] = []
        for number, item in enumerate(items, start=1):
            if time.monotonic() > deadline - 30:
                raise JobError(
                    "Belum ada job yang dikirim: memeriksa naskah batch ini terlalu lama. Kirim lebih sedikit naskah "
                    "per batch."
                )
            script = item.get("script") if isinstance(item, dict) else None
            name = item.get("output_name") if isinstance(item, dict) else None
            item_voice = item.get("voice_id") if isinstance(item, dict) else None
            try:
                checked = self._check_script(script)
                if _explicit_voice(item_voice):
                    speaker, requested = self._job_speaker(item_voice), _requested_voice(item_voice)
                else:
                    speaker, requested = batch_speaker, _requested_voice(voice_id)
                result = await self._parse_checked(checked, opts)
                parsed.append((checked, name, f"voiceover-{stamp}-{number:02d}", result))
                speakers.append((speaker, requested))
            except JobError as exc:
                problems.append(f"Naskah #{number} ({name or 'tanpa nama'}): {exc}")
        if problems:
            raise JobError("Belum ada job yang dikirim karena ada naskah bermasalah:\n- " + "\n- ".join(problems))
        self._reserve(len(parsed))
        reserved = len(parsed)
        jobs: list[dict[str, Any]] = []
        try:
            for number, (script, name, fallback, result) in enumerate(parsed, start=1):
                if time.monotonic() > deadline - 5:
                    return self._partial_batch(jobs, parsed, number, "batas waktu pengiriman batch habis")
                speaker, requested = speakers[number - 1]
                try:
                    jobs.append(await self._submit_parsed(
                        script, name, fallback, opts, result, deadline=deadline, speaker=speaker, requested=requested
                    ))
                except UncertainSubmitError as exc:
                    return self._partial_batch(jobs, parsed, number, str(exc), uncertain=True)
                except JobError as exc:
                    return self._partial_batch(jobs, parsed, number, str(exc))
                finally:
                    self._release(1)
                    reserved -= 1
        finally:
            self._release(reserved)
        return {
            "jobs": jobs,
            "terkirim": len(jobs),
            "pesan": (
                f"{len(jobs)} job masuk antrean dan dikerjakan berurutan oleh satu worker (cold start dibayar "
                "sekali). Ambil hasil tiap job dengan get_voiceover(job_id, wait_seconds=60)."
            ),
        }

    @staticmethod
    def _partial_batch(
        jobs: list[dict[str, Any]], parsed: list[Any], number: int, reason: str, uncertain: bool = False
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "jobs": jobs,
            "terkirim": len(jobs),
            "error": f"Pengiriman berhenti di naskah #{number}: {reason}",
        }
        if uncertain:
            current = parsed[number - 1]
            result["status_tidak_pasti"] = current[1] or current[2]
            result["belum_dikirim"] = [p[1] or p[2] for p in parsed[number:]]
            result["pesan"] = (
                "Sebagian job sudah terkirim. Jangan kirim ulang yang sudah punya job_id, dan JANGAN kirim ulang "
                "naskah berstatus tidak pasti sebelum dicek di list_voiceovers. Kirim yang belum_dikirim saja."
            )
        else:
            result["belum_dikirim"] = [p[1] or p[2] for p in parsed[number - 1:]]
            result["pesan"] = "Sebagian job sudah terkirim. Jangan kirim ulang yang sudah punya job_id; kirim sisanya saja."
        return result

    async def _submit_parsed(
        self,
        script: str,
        output_name: Any,
        fallback: str,
        opts: dict[str, Any],
        result: script_parser.ParseResult,
        deadline: float | None = None,
        speaker: Speaker | None = None,
        requested: str | None = None,
    ) -> dict[str, Any]:
        name = safe_output_name(output_name, fallback)
        speaker = speaker or self.voices.default
        worker_opts = dict(opts)
        # Selalu kirim batas output /run agar tidak bergantung pada env MAX_OUTPUT_MB di endpoint.
        worker_opts.setdefault("max_output_mb", RUN_OUTPUT_LIMIT_MB)
        job_input: dict[str, Any] = {"script": script, "output_name": name, "options": worker_opts}
        # voice_id hanya dikirim bila dipilih pemanggil (worker memakai default katalognya sendiri), dan yang dikirim
        # adalah nilai yang DIKETIK pemanggil, bukan id dari salinan katalog di server ini: salinan itu bisa basi
        # setelah regen-id, sedangkan worker selalu mencocokkan dengan catalog.json terbaru. Worker tanpa katalog
        # hanya punya satu suara dan menolak voice_id, jadi tidak dikirim dalam mode "lama".
        # Mode "bawaan": satu-satunya pembicara yang dikenal adalah pembicara default, jadi tidak perlu dikirim (worker
        # tanpa katalog akan menolaknya setelah cold start).
        if requested is not None and self.voices.mode == "katalog":
            job_input["voice_id"] = requested
        est = self._estimate_sec(result)
        # Naskah panjang bisa melewati timeout endpoint (600 s): naikkan per job sesuai estimasi.
        exec_timeout = min(MAX_EXEC_TIMEOUT_SEC, max(MIN_EXEC_TIMEOUT_SEC, est * 1.5 + 120))
        policy = {"executionTimeout": int(exec_timeout * 1000)}
        timeout = None if deadline is None else max(1.0, min(30.0, deadline - time.monotonic()))
        try:
            resp = await self.runpod.run(job_input, self.cfg.webhook_url, policy, timeout=timeout)
        except RunpodError as exc:
            if exc.uncertain:
                hint = (
                    "Bila ternyata diterima, server mencatatnya otomatis begitu job itu selesai; cek list_voiceovers "
                    "nanti sebelum mengirim ulang."
                    if self.cfg.webhook_url
                    else "Cek endpoint_status (antrean) sebelum mengirim ulang."
                )
                raise UncertainSubmitError(
                    f"Status pengiriman tidak pasti ({exc}). Runpod mungkin sudah menerima job ini; jangan langsung "
                    f"kirim ulang. {hint}"
                ) from exc
            raise JobError(str(exc)) from exc
        job_id = str(resp["id"])
        status = str(resp.get("status") or "IN_QUEUE").upper()
        self.store.insert(job_id, name, status, len(script), est, voice_id=speaker.id, voice_name=speaker.name)
        self._event(job_id)
        logger.info("Job %s dikirim (%s, %d karakter, webhook=%s)", job_id, name, len(script),
                    bool(self.cfg.webhook_url))
        return {
            "job_id": job_id,
            "status": status,
            "output_name": name,
            "pembicara": {"voice_id": speaker.id, "nama": speaker.name},
            "estimasi_durasi_detik": round(est, 1),
            "peringatan_naskah": self._preview_dict(result, job_speaker=speaker)["peringatan"],
            "pesan": (
                "Job terkirim. Ambil hasilnya dengan get_voiceover(job_id, wait_seconds=60). Bila worker sedang "
                "mati, job pertama butuh cold start ±1-2 menit."
            ),
        }

    async def get(self, job_id: str, wait_seconds: float = 0, include_timeline: bool = False) -> dict[str, Any]:
        row = self._require_row(job_id)
        job_id = row["job_id"]
        wait = max(0.0, min(float(wait_seconds or 0), MAX_WAIT_SEC))
        wait_deadline = time.monotonic() + wait
        call_deadline = wait_deadline + CALL_GRACE_SEC  # status terakhir tetap dibatasi (< 240 s total)
        while row["status"] not in TERMINAL_STATUSES and not self._stopping.is_set():
            row = await self._refresh_row(row, deadline=call_deadline)
            remaining = wait_deadline - time.monotonic()
            if row["status"] in TERMINAL_STATUSES or remaining <= 0 or self._stopping.is_set():
                break
            try:
                await asyncio.wait_for(self._event(job_id).wait(), timeout=min(5.0, remaining))
            except asyncio.TimeoutError:
                pass
            row = self.store.get(job_id) or row
        return self.describe(row, include_timeline=include_timeline)

    def list_jobs(self, limit: int = 20) -> dict[str, Any]:
        limit = max(1, min(int(limit or 20), 100))
        rows = self.store.recent(limit)
        jobs = []
        for row in rows:
            item = {
                "job_id": row["job_id"],
                "output_name": row["output_name"],
                "status": row["status"],
                "dibuat_utc": _iso(row["created_at"]),
            }
            if row.get("voice_name"):
                item["pembicara"] = row["voice_name"]
            if row["status"] == "COMPLETED":
                item["durasi_detik"] = row["duration_sec"]
                if row["file_token"] and not row["file_deleted_at"]:
                    item["download_url"] = self.file_url(row)
            elif row["error"]:
                item["error"] = row["error"][:ERROR_SNIPPET_CHARS]
            jobs.append(item)
        return {"jobs": jobs, "jumlah": len(jobs), "belum_selesai": self.store.count_pending()}

    async def cancel(self, job_id: str) -> dict[str, Any]:
        row = self._require_row(job_id)
        if row["status"] in TERMINAL_STATUSES:
            result = self.describe(row)
            result["pesan"] = f"Job sudah berstatus {row['status']}; tidak ada yang dibatalkan."
            return result
        try:
            resp = await self.runpod.cancel(row["job_id"])
        except RunpodError as exc:
            raise JobError(str(exc)) from exc
        resp["id"] = row["job_id"]
        row = await self.handle_payload(resp, source="cancel") or self.store.get(row["job_id"]) or row
        result = self.describe(row)
        result["pesan"] = "Permintaan batal dikirim ke Runpod. Chunk yang sedang diproses tetap diselesaikan dulu."
        return result

    async def health(self) -> dict[str, Any]:
        try:
            data = await self.runpod.health()
        except RunpodError as exc:
            raise JobError(str(exc)) from exc
        return {
            "runpod": data,
            "job_belum_selesai_di_server_ini": self.store.count_pending(),
            "webhook_aktif": bool(self.cfg.webhook_url),
            "catatan": (
                "workers.running > 0 berarti GPU sedang menyala (ditagih). Worker 'idle'/'ready' tanpa job "
                "tidak menjalankan container."
            ),
        }

    def list_voices(self) -> dict[str, Any]:
        default = self.voices.default
        if self.voices.mode == "bawaan":
            source = "konfigurasi server (KNOWN_VOICES, DEFAULT_VOICE_ID/DEFAULT_VOICE_NAME)"
        else:
            source = f"worker, refresh_voices terakhir {_iso(self.voices.updated_at) or '-'}"
        info: dict[str, Any] = {
            "suara": list(default.styles),
            "pembicara_default": {"voice_id": default.id, "nama": default.name, "label": default.label},
            "katalog": [speaker.to_public() for speaker in self.voices.speakers],
            "mode_katalog": self.voices.mode,
            "sumber": source,
            "catatan": (
                "suara = gaya yang sudah direkam untuk pembicara default. Pilih pembicara dengan voice_id (id atau "
                "nama) atau tag [suara: nama] di naskah. Gaya yang belum direkam memakai 'default' milik pembicara "
                "itu. Untuk membaca langsung dari volume Runpod pakai refresh_voices (memicu GPU, ±$0,012 bila "
                "worker mati)."
            ),
        }
        if self.voices.mode == "lama":
            info["catatan"] += " Worker belum punya katalog suara: voice_id lain dan tag [suara: ...] belum bisa dipakai."
        if self.voices.mode == "bawaan":
            info["catatan"] += (
                " Katalog belum pernah dibaca dari worker: semua job memakai pembicara default, dan tag "
                "[suara: ...] ditolak sampai refresh_voices dipanggil sekali."
            )
            if not self.cfg.default_voice_id:
                info["catatan"] += " voice_id asli pembicara default juga belum diketahui (dibuat generator)."
        if self.voices.warnings:
            info["peringatan_katalog"] = list(self.voices.warnings)
        return info

    def _voices_job_current(self) -> dict[str, Any] | None:
        job = self._voices_job
        if job and time.monotonic() - job["t"] > VOICES_JOB_MAX_AGE_SEC:
            self._finish_voices_job(job["id"])
            job = None
        return job

    def _finish_voices_job(self, job_id: str) -> None:
        """Lepas reservasi hanya untuk job yang memang sedang dilacak (aman bila dipanggil dua kali)."""
        if self._voices_job is not None and self._voices_job["id"] == job_id:
            self._voices_job = None
            self._release(1)

    async def refresh_voices(self) -> dict[str, Any]:
        deadline = time.monotonic() + VOICES_REFRESH_BUDGET_SEC
        async with self._voices_lock:  # panggilan paralel memakai job yang sama
            job = self._voices_job_current()
            if job is None:
                self._reserve(1)  # dilepas saat job ini selesai / kedaluwarsa
                try:
                    resp = await self.runpod.run({"action": "list_voices"}, timeout=30.0)
                except RunpodError as exc:
                    self._release(1)
                    raise JobError(str(exc)) from exc
                job = {"id": str(resp["id"]), "t": time.monotonic()}
                self._voices_job = job
        while True:
            try:
                payload = await self.runpod.status(job["id"], deadline=deadline)
            except RunpodError as exc:
                if time.monotonic() >= deadline - 1:
                    break
                raise JobError(str(exc)) from exc
            status = str(payload.get("status") or "").upper()
            if status == "COMPLETED":
                self._finish_voices_job(job["id"])
                output = payload.get("output") or {}
                if isinstance(output, dict) and output.get("error"):
                    raise JobError(f"refresh_voices gagal: {output.get('error')}")
                voices = output.get("voices") if isinstance(output, dict) else None
                catalog_error = self.voices.update_from_worker(output) if isinstance(output, dict) else None
                result = {
                    "suara": [
                        {
                            "nama": v.get("name"),
                            "durasi_detik": v.get("duration_sec"),
                            "punya_transkrip": v.get("has_transcript"),
                            "transkrip": v.get("transcript"),
                            "peringatan": v.get("warnings") or [],
                        }
                        for v in (voices or [])
                        if isinstance(v, dict)
                    ],
                    "peringatan": (output.get("warnings") if isinstance(output, dict) else None) or [],
                    "sumber": "worker (/runpod-volume/voices)",
                    "mode_katalog": self.voices.mode,
                    "pembicara_default": {"voice_id": self.voices.default.id, "nama": self.voices.default.name},
                    "katalog": [speaker.to_public() for speaker in self.voices.speakers],
                    "catatan": (
                        "suara = rekaman milik pembicara default. Katalog pembicara di server ini sudah diperbarui "
                        "dari worker."
                    ),
                }
                if self.voices.mode == "lama":
                    result["catatan"] = (
                        "Worker belum punya katalog suara (voices/catalog.json): hanya satu pembicara, tag "
                        "[suara: ...] dan voice_id lain belum bisa dipakai."
                    )
                if self.voices.warnings:
                    result["peringatan_katalog"] = list(self.voices.warnings)
                if catalog_error:
                    result["katalog_error"] = catalog_error
                    result["catatan"] = (
                        "Katalog suara di volume TIDAK VALID: semua job TTS ditolak worker sampai catalog.json "
                        "diperbaiki. Salinan katalog terakhir di server ini dipertahankan."
                    )
                return result
            if status in TERMINAL_STATUSES:
                self._finish_voices_job(job["id"])
                raise JobError(f"refresh_voices gagal ({status}): {self._error_text(payload)}")
            if time.monotonic() + 4 >= deadline:
                break
            await asyncio.sleep(4)
        return {
            "job_id": job["id"],
            "status": "IN_QUEUE/IN_PROGRESS",
            "pesan": (
                "Job daftar suara masih antre atau diproses (cold start atau worker sedang sibuk). Panggil "
                "refresh_voices lagi untuk melanjutkan job yang SAMA (tidak membuat job baru)."
            ),
        }

    # ------------------------------------------------------------------ webhook (pemicu, bukan sumber data)
    def accept_webhook(self, job_id: str, hint: str = "") -> str:
        """Isi webhook TIDAK dipercaya (Runpod tidak menandatanganinya): webhook hanya memicu pengambilan hasil
        resmi lewat GET /status di background. Mengembalikan status singkat untuk balasan HTTP 200."""
        job_id = str(job_id or "").strip()
        if not _JOB_ID_RE.match(job_id):
            return "ignored"
        row = self.store.get(job_id)
        if row is None:
            if not self._adopt_allowed(job_id):
                return "ignored"
            self._spawn(self._adopt(job_id), name=f"adopt-{job_id}")
            return "checking"
        if row["status"] in TERMINAL_STATUSES:
            return "done"
        if job_id in self._webhook_inflight:
            return "accepted"  # sudah ada pengecekan yang berjalan untuk job ini
        self._webhook_inflight.add(job_id)
        self._spawn(self._webhook_refresh(job_id, str(hint or "").upper()), name=f"webhook-{job_id}")
        return "accepted"

    def _adopt_allowed(self, job_id: str) -> bool:
        now = time.monotonic()
        if job_id in self._adopt_seen:
            return False
        while self._adopt_times and now - self._adopt_times[0] > 60:
            self._adopt_times.popleft()
        if len(self._adopt_times) >= ADOPT_LIMIT_PER_MIN:
            return False
        self._adopt_times.append(now)
        self._adopt_seen[job_id] = now
        while len(self._adopt_seen) > 1000:
            self._adopt_seen.popitem(last=False)
        return True

    async def _adopt(self, job_id: str) -> None:
        """Job yang respons /run-nya hilang: webhook dengan secret yang benar datang untuk id yang belum tercatat.
        Konfirmasi lewat GET /status (hanya job milik endpoint & key ini yang terbaca), lalu catat."""
        try:
            payload = await self.runpod.status(job_id)
        except RunpodError as exc:
            if exc.status_code != 404:
                self._adopt_seen.pop(job_id, None)  # gangguan sementara: izinkan webhook berikutnya mencoba lagi
            return
        if str(payload.get("id") or job_id) != job_id:
            return
        status = str(payload.get("status") or "").upper()
        if not status or self.store.get(job_id) is not None:
            return
        job_input = payload.get("input") if isinstance(payload.get("input"), dict) else {}
        output = payload.get("output") if isinstance(payload.get("output"), dict) else {}
        if job_input.get("action") not in (None, "tts"):
            return
        name = safe_output_name(job_input.get("output_name") or output.get("output_name"), f"voiceover-{job_id[:8]}")
        script = job_input.get("script") or job_input.get("text") or ""
        voice_value = job_input.get("voice_id")
        speaker = self.voices.resolve(voice_value) if isinstance(voice_value, (str, int)) else self.voices.default
        self.store.insert(
            job_id, name, "IN_QUEUE", len(script) if isinstance(script, str) else 0, 0.0,
            voice_id=speaker.id if speaker else str(voice_value), voice_name=speaker.name if speaker else None,
        )
        logger.warning("Job %s dicatat dari webhook (respons /run sebelumnya tidak sampai)", job_id)
        payload["id"] = job_id
        await self.handle_payload(payload, source="webhook-adopt")

    async def _webhook_refresh(self, job_id: str, hint: str) -> None:
        # /status kadang baru menampilkan hasil akhir sesaat setelah webhook; coba beberapa kali.
        try:
            for delay in self.webhook_retry_delays:
                if delay:
                    await asyncio.sleep(delay)
                row = self.store.get(job_id)
                if row is None or row["status"] in TERMINAL_STATUSES:
                    return
                try:
                    row = await self._refresh_row(row, source="webhook")
                except Exception:  # noqa: BLE001 - poller tetap menjadi cadangan
                    logger.exception("Gagal memproses webhook untuk %s", job_id)
                    return
                if row["status"] in TERMINAL_STATUSES or hint not in TERMINAL_STATUSES:
                    return
        finally:
            self._webhook_inflight.discard(job_id)

    # ------------------------------------------------------------------ result handling
    async def _refresh_row(
        self, row: dict[str, Any], source: str = "poll", deadline: float | None = None
    ) -> dict[str, Any]:
        job_id = row["job_id"]
        try:
            payload = await self.runpod.status(job_id, deadline=deadline)
        except RunpodError as exc:
            if exc.status_code == 404 and time.time() - row["created_at"] > RESULT_RETENTION_SEC:
                self.store.update(
                    job_id,
                    status="EXPIRED",
                    finished_at=time.time(),
                    error="Hasil sudah dihapus Runpod (disimpan 30 menit) sebelum sempat diambil. Kirim ulang naskahnya.",
                )
                self._wake(job_id)
            else:
                logger.warning("Status job %s belum terbaca: %s", job_id, exc)
            return self.store.get(job_id) or row
        payload.setdefault("id", job_id)
        if str(payload.get("id")) != job_id:
            logger.warning("Runpod mengembalikan id berbeda untuk %s; diabaikan", job_id)
            return row
        return await self.handle_payload(payload, source=source) or row

    @staticmethod
    def _error_text(payload: dict[str, Any]) -> str:
        error = payload.get("error")
        output = payload.get("output")
        if not error and isinstance(output, dict):
            error = output.get("error")
        if not error and isinstance(output, str):
            error = output
        if isinstance(error, (dict, list)):
            error = json.dumps(error, ensure_ascii=False)
        return str(error or f"Job berakhir dengan status {payload.get('status')}.")[:2000]

    async def handle_payload(self, payload: dict[str, Any], source: str) -> dict[str, Any] | None:
        """Proses hasil job (dari GET /status atau cancel). Aman dipanggil berkali-kali (idempoten)."""
        if not isinstance(payload, dict):
            return None
        job_id = str(payload.get("id") or "")
        if not job_id or self.store.get(job_id) is None:
            return None
        status = str(payload.get("status") or "").upper()
        async with self._lock(job_id):
            row = self.store.get(job_id)
            if row is None or row["status"] in TERMINAL_STATUSES:
                return row
            fields: dict[str, Any] = {}
            for key, column in (("delayTime", "delay_ms"), ("executionTime", "execution_ms")):
                value = payload.get(key)
                if _is_number(value):
                    fields[column] = int(value)
            if status == "COMPLETED":
                try:
                    fields.update(await asyncio.to_thread(self._save_output, row, payload.get("output")))
                    fields.update(status="COMPLETED", error=None, finished_at=time.time(), source=source)
                except StorageError as exc:
                    logger.error("Job %s: %s", job_id, exc)
                    fields["error"] = str(exc)  # tetap tertunda; dicoba lagi oleh poller selama hasil masih ada
                except JobError as exc:
                    fields.update(status="FAILED", error=str(exc), finished_at=time.time(), source=source)
            elif status in ("FAILED", "CANCELLED", "TIMED_OUT"):
                fields.update(status=status, finished_at=time.time(), source=source, error=self._error_text(payload))
            elif status in ("IN_QUEUE", "IN_PROGRESS"):
                fields["status"] = status
            elif status:
                logger.info("Status Runpod tak dikenal untuk %s: %s", job_id, status)
            if fields:
                try:
                    self.store.update(job_id, **fields)
                except sqlite3.Error as exc:
                    if fields.get("file_token"):
                        shutil.rmtree(self.cfg.audio_dir / fields["file_token"], ignore_errors=True)
                    raise StorageError(
                        f"Server gagal menyimpan status job ({exc}); kemungkinan disk VPS penuh. Kosongkan ruang lalu "
                        "panggil get_voiceover lagi (hasil disimpan Runpod 30 menit)."
                    ) from exc
            row = self.store.get(job_id)
        if row and row["status"] in TERMINAL_STATUSES:
            self._wake(job_id)
            logger.info("Job %s selesai: %s (via %s)", job_id, row["status"], source)
        return row

    def _save_output(self, row: dict[str, Any], output: Any) -> dict[str, Any]:
        if not isinstance(output, dict):
            raise JobError("Output job tidak berisi audio.")
        encoded = output.get("audio_base64")
        if not isinstance(encoded, str) or not encoded:
            status = output.get("status")
            raise JobError(f"Output job tidak berisi audio (status worker: {status!r}, error: {output.get('error')!r}).")
        try:
            audio = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise JobError("audio_base64 dari worker rusak.") from exc
        if not _looks_like_mp3(audio):
            raise JobError("Data audio dari worker bukan MP3.")
        token = secrets.token_urlsafe(24)
        file_name = f"{row['output_name']}.mp3"
        directory = self.cfg.audio_dir / token
        meta = {key: value for key, value in output.items() if key != "audio_base64"}
        try:
            directory.mkdir(parents=True, exist_ok=False)
            partial = directory / f".{file_name}.part"
            partial.write_bytes(audio)
            os.replace(partial, directory / file_name)
            (directory / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        except OSError as exc:
            shutil.rmtree(directory, ignore_errors=True)
            raise StorageError(
                f"Server gagal menyimpan MP3 ({exc.strerror or exc}); kemungkinan disk VPS penuh. Hasil masih bisa "
                "diambil ulang dari Runpod selama 30 menit setelah selesai: kosongkan ruang lalu panggil "
                "get_voiceover lagi."
            ) from exc
        duration = output.get("duration_sec")
        speaker_fields: dict[str, Any] = {}
        if isinstance(output.get("voice_id"), str) and isinstance(output.get("voice_name"), str):
            speaker_fields = {"voice_id": output["voice_id"][:64], "voice_name": output["voice_name"][:64]}
        return {
            **speaker_fields,
            "file_token": token,
            "file_name": file_name,
            "size_bytes": len(audio),
            "duration_sec": float(duration) if _is_number(duration) else None,
            "bitrate": str(output.get("bitrate") or "") or None,
            "result_json": json.dumps(meta, ensure_ascii=False),
        }

    def describe(self, row: dict[str, Any], include_timeline: bool = False) -> dict[str, Any]:
        status = row["status"]
        info: dict[str, Any] = {
            "job_id": row["job_id"],
            "output_name": row["output_name"],
            "status": status,
            "dibuat_utc": _iso(row["created_at"]),
        }
        if row.get("voice_id") or row.get("voice_name"):
            info["pembicara"] = {"voice_id": row.get("voice_id"), "nama": row.get("voice_name")}
        if row["finished_at"]:
            info["selesai_utc"] = _iso(row["finished_at"])
        if row["delay_ms"] is not None:
            info["waktu_antre_detik"] = round(row["delay_ms"] / 1000, 1)
        if row["execution_ms"] is not None:
            info["waktu_eksekusi_detik"] = round(row["execution_ms"] / 1000, 1)
            info["biaya_eksekusi_gpu_usd"] = round(row["execution_ms"] / 1000 * self.cfg.gpu_price_per_sec, 4)
            info["catatan_biaya"] = (
                "Hanya waktu eksekusi. Bila worker baru dinyalakan untuk job ini (waktu antre lama), cold start "
                f"±{COLD_START_SEC:.0f} detik (±${COLD_START_SEC * self.cfg.gpu_price_per_sec:.3f}) ikut ditagih, "
                "sekali per worker, bukan per job."
            )
        if status == "COMPLETED":
            meta: dict[str, Any] = json.loads(row["result_json"] or "{}")
            if row["file_token"] and not row["file_deleted_at"]:
                info["download_url"] = self.file_url(row, download=True)
                info["play_url"] = self.file_url(row, download=False)
                if self.cfg.file_retention_days > 0 and row["finished_at"]:
                    info["link_berlaku_sampai_utc"] = _iso(
                        row["finished_at"] + self.cfg.file_retention_days * 86400
                    )
            else:
                info["catatan"] = "File sudah dihapus dari server (lewat masa simpan)."
            info["durasi_detik"] = row["duration_sec"]
            info["ukuran_bytes"] = row["size_bytes"]
            info["bitrate"] = row["bitrate"]
            info["suara_dipakai"] = (meta.get("stats") or {}).get("voices_used")
            speakers_used = (meta.get("stats") or {}).get("speakers_used")
            if speakers_used:
                info["pembicara_dipakai"] = speakers_used
            info["peringatan"] = meta.get("warnings") or []
            if include_timeline:
                timeline: list[dict[str, Any]] = []
                used = hidden = 0
                for seg in meta.get("segments") or []:
                    if not isinstance(seg, dict):
                        continue
                    item = {
                        "index": seg.get("index"),
                        "pembicara": seg.get("speaker"),
                        "emosi": seg.get("emotion"),
                        "suara": seg.get("voice"),
                        "mulai_detik": seg.get("start_sec"),
                        "selesai_detik": seg.get("end_sec"),
                        "teks": seg.get("text"),
                    }
                    size = len(json.dumps(item, ensure_ascii=False))
                    if used + size > RESULT_CHAR_BUDGET:
                        hidden += 1
                        continue
                    used += size
                    timeline.append(item)
                info["timeline"] = timeline
                if hidden:
                    info["timeline_terpotong"] = hidden
            info["pesan"] = "Selesai. Berikan download_url (atau play_url untuk diputar) kepada pengguna."
        elif status in TERMINAL_STATUSES:
            info["error"] = row["error"]
            info["pesan"] = f"Job berakhir dengan status {status}."
        else:
            info["perkiraan_durasi_audio_detik"] = row["estimated_sec"]
            if row["error"]:
                info["error"] = row["error"]
            info["pesan"] = (
                "Masih diproses. Panggil get_voiceover lagi dengan wait_seconds=60. Job pertama setelah worker "
                "idle butuh cold start ±1-2 menit."
            )
        return info

    def file_path(self, token: str, file_name: str) -> Path | None:
        if not _TOKEN_RE.match(token or ""):
            return None
        row = self.store.by_token(token)
        if not row or row["file_deleted_at"] or row["file_name"] != file_name:
            return None
        path = self.cfg.audio_dir / token / row["file_name"]
        return path if path.is_file() else None

    # ------------------------------------------------------------------ background loops
    async def _poll_loop(self) -> None:
        while True:
            for row in self.store.pending():
                try:
                    await self._refresh_row(row)
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001 - satu job bermasalah tidak boleh menghentikan yang lain
                    logger.exception("Poller gagal untuk job %s", row["job_id"])
            await asyncio.sleep(self.cfg.poll_interval_sec)

    async def _cleanup_loop(self) -> None:
        while True:
            try:
                removed = self.cleanup_files()
                if removed:
                    logger.info("Membersihkan %d file lama", removed)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                logger.exception("Pembersihan file gagal")
            await asyncio.sleep(3600)

    def cleanup_files(self, now: float | None = None) -> int:
        if self.cfg.file_retention_days <= 0:
            return 0
        cutoff = (now if now is not None else time.time()) - self.cfg.file_retention_days * 86400
        removed = 0
        for row in self.store.files_finished_before(cutoff):
            shutil.rmtree(self.cfg.audio_dir / row["file_token"], ignore_errors=True)
            self.store.update(row["job_id"], file_deleted_at=time.time())
            removed += 1
        return removed
