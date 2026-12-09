#!/usr/bin/env python3
"""Server HTTP job TTS versi CPU (stdlib ``ThreadingHTTPServer``, satu worker CPU, antrean FIFO).

Jalankan di VPS / WSL (di VPS biasanya lewat systemd ``marclabs-tts.service``):

    python server.py [--host 127.0.0.1] [--port 8000] [--env-file /path/ke/.env]

API meniru RunPod Serverless supaya client mudah diadaptasi. Semua route juga tersedia di bawah
``/v2/<endpoint_id>/`` (endpoint id ``[A-Za-z0-9_-]{1,64}``, diabaikan):

    POST /run                    {"input": {...}} -> {"id": "cpu-...", "status": "IN_QUEUE"}
    POST /runsync?wait=<ms>      kirim lalu tunggu maks. wait ms (default 60000, maks. 300000)
    GET  /status/<id>[?audio=0][&wait=<ms>]  IN_QUEUE / IN_PROGRESS / COMPLETED / FAILED / CANCELLED
                                 (wait: long-poll, tunggu maks. wait ms sampai job selesai; maks. 300000)
    POST /cancel/<id>            antre: langsung batal; berjalan: berhenti di batas chunk berikutnya
    GET  /health                 status engine, jumlah job, worker
    GET  /jobs?limit=N           daftar job terbaru
    GET  /result/<id>.mp3        file MP3 hasil (audio/mpeg)

Satu thread worker memuat model dulu (``pipeline.init_engine()``; di CPU bisa beberapa menit), lalu
memproses job TTS satu per satu. Bila model gagal dimuat, antrean tidak disentuh (job tetap IN_QUEUE), job
TTS baru ditolak (503), dan pemuatan dicoba lagi berkala atau segera lewat aksi warmup. Naskah job TTS
di-parse saat dikirim, jadi input yang pasti gagal langsung ditolak (400). Aksi info (health / list_voices /
warmup) tidak ikut antre di belakang job TTS. Job disimpan di ``DATA_DIR/jobs`` (``<id>.json`` + ``<id>.mp3``)
sehingga antrean bertahan saat server di-restart; hasil dihapus otomatis setelah ``RESULT_TTL_HOURS``.

Keamanan: bila ``TTS_API_KEY`` diisi, semua route butuh header ``Authorization: Bearer <key>``. Server
menolak start di alamat selain loopback tanpa ``TTS_API_KEY``; tanpa key, request dengan header Origin atau
Host yang bukan loopback (halaman web lain / DNS rebinding) ditolak 403. Log tidak pernah berisi audio/base64
atau naskah (hanya panjangnya).

Env server: TTS_HOST (127.0.0.1), TTS_PORT (8000), TTS_API_KEY, MAX_QUEUE (20), RESULT_TTL_HOURS (72),
MAX_REQUEST_MB (64), LOG_LEVEL, plus env pipeline/engine (DATA_DIR, TTS_ENGINE, TORCH_NUM_THREADS, LOW_MEMORY, ...).
File ``.env`` di folder ini dimuat otomatis (atau ``--env-file``) tanpa menimpa env yang sudah ada.
"""

from __future__ import annotations

import argparse
import base64
import collections
import contextlib
import datetime as _dt
import hmac
import ipaddress
import json
import logging
import math
import os
import re
import signal
import socket
import socketserver
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows: folder job tidak dikunci
    fcntl = None  # type: ignore[assignment]

SERVER_DIR = Path(__file__).resolve().parent
DEFAULT_ENV_FILE = SERVER_DIR / ".env"
_ENV_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


# ---------------------------------------------------------------------------
# File .env (saat dijalankan sebagai script, dimuat SEBELUM pipeline/tts_engine di-import)
# ---------------------------------------------------------------------------


def decode_env_bytes(data: bytes) -> str:
    """Decode isi file .env: UTF-8 (dengan/tanpa BOM) atau UTF-16 ber-BOM (mis. disimpan Notepad)."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    return data.decode("utf-8-sig", errors="replace")


def parse_env_text(text: str) -> dict[str, str]:
    """Parse .env sederhana: ``KEY=VALUE``, komentar ``#``, prefiks ``export``, kutip '...' atau "..."."""
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(("export ", "export\t")):
            line = line[len("export"):].lstrip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not _ENV_KEY_RE.fullmatch(key):
            continue
        value = value.strip()
        if value[:1] in ("'", '"'):
            end = value.find(value[0], 1)
            value = value[1:end] if end != -1 else value[1:]
        else:
            comment = re.search(r"\s#", value)
            if comment:
                value = value[: comment.start()].rstrip()
        values[key] = value
    return values


def load_env_file(path: str | Path) -> dict[str, str]:
    """Baca & parse file .env (OSError diteruskan bila file tidak bisa dibaca)."""
    return parse_env_text(decode_env_bytes(Path(path).read_bytes()))


def apply_env(values: dict[str, str]) -> list[str]:
    """Pasang nilai ke ``os.environ`` TANPA menimpa variabel yang sudah ada. Return nama yang dipasang."""
    applied: list[str] = []
    for key, value in values.items():
        if key not in os.environ:
            os.environ[key] = value
            applied.append(key)
    return applied


def _env_file_arg(argv: list[str]) -> str | None:
    """Nilai ``--env-file`` dari argv (parser mini; argumen lain divalidasi argparse di ``main``)."""
    for index, arg in enumerate(argv):
        if arg == "--":
            break
        if arg == "--env-file":
            return argv[index + 1] if index + 1 < len(argv) else None
        if arg.startswith("--env-file="):
            return arg.split("=", 1)[1]
    return None


def _env_file_usable(path: Path) -> bool:
    """File env bisa dibaca: ada dan bukan folder (``/dev/null`` juga boleh = tanpa env)."""
    return path.exists() and not path.is_dir()


def _preload_env(argv: list[str]) -> None:
    """Muat .env sebelum pipeline/tts_engine di-import (env thread OMP/MKL & cache HF dibaca saat import)."""
    try:
        explicit = _env_file_arg(argv)
        path = Path(explicit).expanduser() if explicit else DEFAULT_ENV_FILE
        if _env_file_usable(path):
            apply_env(load_env_file(path))
    except (OSError, ValueError):
        pass  # main() memuat ulang file yang sama dan melaporkan masalahnya


if __name__ == "__main__":
    _preload_env(sys.argv[1:])

import pipeline  # noqa: E402 - sengaja setelah .env dimuat
import tts_engine  # noqa: E402

logger = logging.getLogger("tts.server")

__all__ = [
    "DEFAULT_ENV_FILE",
    "STATUSES",
    "TERMINAL_STATUSES",
    "RESTART_ERROR",
    "LOAD_RETRY_DELAYS_SEC",
    "ConfigError",
    "QueueFullError",
    "ShuttingDownError",
    "StorageError",
    "EngineUnavailableError",
    "ServerConfig",
    "JobManager",
    "TTSHTTPServer",
    "TTSRequestHandler",
    "ServerApp",
    "decode_env_bytes",
    "parse_env_text",
    "load_env_file",
    "apply_env",
    "is_loopback_host",
    "bind_security_error",
    "new_job_id",
    "valid_job_id",
    "make_http_server",
    "build_arg_parser",
    "main",
]

_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
_V2_RE = re.compile(r"/v2/([^/]+)(/.*)")
STATUSES = ("IN_QUEUE", "IN_PROGRESS", "COMPLETED", "FAILED", "CANCELLED")
TERMINAL_STATUSES = frozenset(("COMPLETED", "FAILED", "CANCELLED"))
_COUNT_KEYS = {
    "IN_QUEUE": "inQueue",
    "IN_PROGRESS": "inProgress",
    "COMPLETED": "completed",
    "FAILED": "failed",
    "CANCELLED": "cancelled",
}
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_MAX_QUEUE = 20
DEFAULT_RESULT_TTL_HOURS = 72.0
DEFAULT_MAX_REQUEST_MB = 64.0
RUNSYNC_DEFAULT_WAIT_MS = 60_000
RUNSYNC_MAX_WAIT_MS = 300_000
JOBS_LIMIT_DEFAULT = 20
JOBS_LIMIT_MAX = 1000
RECORD_FORMAT = 1
RESTART_ERROR = "Server dimulai ulang saat job diproses; kirim ulang."
CANCEL_BY_USER = "Job dibatalkan oleh pengguna."
CANCEL_BY_SHUTDOWN = "Job dibatalkan karena server berhenti; kirim ulang bila masih diperlukan."
# Jeda (detik) sebelum mencoba memuat ulang model yang gagal dimuat; nilai terakhir dipakai seterusnya.
LOAD_RETRY_DELAYS_SEC = (60.0, 300.0, 900.0)
_IO_CHUNK = 256 * 1024
_B64_BLOCK = 3 * 64 * 1024  # kelipatan 3: potongan base64 bisa disambung tanpa padding di tengah
_LINGER_SEC = 5.0
LOCK_FILE_NAME = ".server.lock"
_LOG_ERROR_CHARS = 300


class ConfigError(ValueError):
    """Konfigurasi server tidak valid (exit code 2)."""


class QueueFullError(RuntimeError):
    """Antrean job TTS penuh (HTTP 429)."""


class ShuttingDownError(RuntimeError):
    """Server sedang berhenti; job baru ditolak (HTTP 503)."""


class StorageError(RuntimeError):
    """Job tidak bisa disimpan ke DATA_DIR/jobs (HTTP 500)."""


class EngineUnavailableError(RuntimeError):
    """Model gagal dimuat; job TTS baru ditolak sampai pemuatan ulang berhasil (HTTP 503)."""

    def __init__(self, message: str, retry_after_sec: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_sec = retry_after_sec


# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------


def _env_number(name: str, default: float, low: float, high: float, cast: Callable[[float], Any] = float) -> Any:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return cast(default)
    try:
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(raw)
        value = cast(value)
    except (ValueError, OverflowError):
        logger.warning("Env %s=%r bukan angka; memakai default %s.", name, raw, default)
        return cast(default)
    if not low <= value <= high:
        logger.warning("Env %s=%r di luar rentang %s-%s; memakai default %s.", name, raw, low, high, default)
        return cast(default)
    return value


@dataclass
class ServerConfig:
    """Pengaturan server (lihat ``from_env``). ``port=0`` = port acak (untuk pengujian)."""

    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    api_key: str | None = None
    max_queue: int = DEFAULT_MAX_QUEUE
    result_ttl_sec: float = DEFAULT_RESULT_TTL_HOURS * 3600.0
    max_request_bytes: int = int(DEFAULT_MAX_REQUEST_MB * 1_000_000)
    cleanup_interval_sec: float = 600.0

    @classmethod
    def from_env(cls, *, host: str | None = None, port: int | None = None) -> ServerConfig:
        """Baca TTS_HOST, TTS_PORT, TTS_API_KEY, MAX_QUEUE, RESULT_TTL_HOURS, MAX_REQUEST_MB.

        ``host`` / ``port`` (dari argumen CLI) menang atas env. Port tidak valid -> ``ConfigError``;
        angka lain yang tidak valid -> peringatan + default.
        """
        if host is None:
            host = os.environ.get("TTS_HOST", "").strip() or DEFAULT_HOST
        if port is None:
            raw = os.environ.get("TTS_PORT", "").strip()
            if raw:
                try:
                    port = int(raw)
                except ValueError:
                    raise ConfigError(f"TTS_PORT={raw!r} bukan nomor port yang valid (0-65535).") from None
            else:
                port = DEFAULT_PORT
        if not 0 <= int(port) <= 65535:
            raise ConfigError(f"Port {port} di luar rentang 0-65535.")
        ttl_sec = float(_env_number("RESULT_TTL_HOURS", DEFAULT_RESULT_TTL_HOURS, 0.001, 87600.0)) * 3600.0
        max_mb = float(_env_number("MAX_REQUEST_MB", DEFAULT_MAX_REQUEST_MB, 1.0, 4096.0))
        return cls(
            host=host.strip(),
            port=int(port),
            api_key=os.environ.get("TTS_API_KEY", "").strip() or None,
            max_queue=int(_env_number("MAX_QUEUE", DEFAULT_MAX_QUEUE, 1, 100_000, int)),
            result_ttl_sec=ttl_sec,
            max_request_bytes=int(max_mb * 1_000_000),
            cleanup_interval_sec=min(600.0, max(5.0, ttl_sec / 4.0)),
        )


def is_loopback_host(host: str) -> bool:
    """True bila ``host`` hanya bisa diakses dari mesin ini (127.0.0.0/8, ::1, localhost)."""
    value = (host or "").strip().strip("[]").lower()
    if value in ("localhost", "localhost.", "ip6-localhost", "ip6-loopback"):
        return True
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return False
    if address.is_loopback:
        return True
    mapped = getattr(address, "ipv4_mapped", None)
    return bool(mapped is not None and mapped.is_loopback)


def _authority_is_loopback(authority: str) -> bool:
    """Header ``Host`` (mis. ``127.0.0.1:8000``, ``localhost``, ``[::1]:8000``) menunjuk ke loopback?"""
    try:
        hostname = urllib.parse.urlsplit("//" + authority.strip()).hostname
    except ValueError:
        return False
    return bool(hostname) and is_loopback_host(hostname)


def _origin_is_loopback(origin: str) -> bool:
    """Header ``Origin`` berasal dari halaman di mesin ini (http(s)://127.0.0.1 / localhost / [::1])?"""
    try:
        parsed = urllib.parse.urlsplit(origin.strip())
        hostname = parsed.hostname
    except ValueError:
        return False
    return parsed.scheme in ("http", "https") and bool(hostname) and is_loopback_host(hostname)


def bind_security_error(host: str, api_key: str | None) -> str | None:
    """Pesan penolakan bila server akan terbuka ke jaringan tanpa API key; None bila aman."""
    if api_key or is_loopback_host(host):
        return None
    shown = host or "(semua antarmuka)"
    return (
        f"Menolak start: host {shown} bukan loopback, tetapi TTS_API_KEY kosong. Isi TTS_API_KEY dengan "
        "string acak panjang (mis. hasil 'openssl rand -hex 32') di .env, atau jalankan dengan "
        "--host 127.0.0.1 dan akses lewat SSH tunnel (ssh -N -L 8000:127.0.0.1:8000 user@vps)."
    )


# ---------------------------------------------------------------------------
# Utilitas record job
# ---------------------------------------------------------------------------


def new_job_id() -> str:
    """ID job baru: ``cpu-`` + uuid4 hex (36 karakter)."""
    return "cpu-" + uuid.uuid4().hex


def valid_job_id(value: Any) -> bool:
    """True bila ``value`` cocok ``^[A-Za-z0-9_-]{1,64}$`` (aman dipakai sebagai nama file)."""
    return isinstance(value, str) and _ID_RE.fullmatch(value) is not None


def _as_ts(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) and value >= 0 else None


def _iso(ts: float | None) -> str | None:
    """Epoch -> ISO 8601 waktu lokal server dengan offset, mis. 2026-12-02T13:45:10+07:00."""
    if ts is None:
        return None
    try:
        return _dt.datetime.fromtimestamp(float(ts)).astimezone().isoformat(timespec="seconds")
    except (OverflowError, OSError, ValueError):
        return None


def _short(text: Any, limit: int = _LOG_ERROR_CHARS) -> str:
    value = " ".join(str(text).split())
    return value if len(value) <= limit else value[: limit - 3] + "..."


def _atomic_write(path: Path, data: bytes) -> None:
    """Tulis file secara atomik: file sementara di folder yang sama + fsync + os.replace."""
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def _new_record(job_id: str, *, action: str, output_name: str, created_ts: float, seq: int) -> dict[str, Any]:
    return {
        "format": RECORD_FORMAT,
        "id": job_id,
        "status": "IN_QUEUE",
        "action": action,
        "output_name": output_name,
        "seq": int(seq),
        "created_ts": float(created_ts),
        "started_ts": None,
        "finished_ts": None,
        "script_chars": None,
        "segment_count": None,
        "has_audio": False,
        "output": None,
        "error": None,
        "error_type": None,
    }


def _restore_record(job_id: str, data: Any) -> tuple[dict[str, Any], Any]:
    """Record dari file JSON -> (record tanpa input, input). ValueError bila isinya tidak valid."""
    if not isinstance(data, dict):
        raise ValueError("isi file bukan objek JSON")
    if data.get("id") != job_id:
        raise ValueError("id di dalam file tidak cocok dengan nama file")
    status = data.get("status")
    if status not in STATUSES:
        raise ValueError(f"status {status!r} tidak dikenal")
    created = _as_ts(data.get("created_ts"))
    if created is None:
        raise ValueError("created_ts tidak valid")
    seq = data.get("seq")
    record = _new_record(
        job_id,
        action=str(data.get("action") or "tts"),
        output_name=str(data.get("output_name") or "tts-output"),
        created_ts=created,
        seq=seq if isinstance(seq, int) and not isinstance(seq, bool) and seq >= 0 else 0,
    )
    output = data.get("output")
    record.update(
        status=status,
        started_ts=_as_ts(data.get("started_ts")),
        finished_ts=_as_ts(data.get("finished_ts")),
        script_chars=data.get("script_chars") if isinstance(data.get("script_chars"), int) else None,
        segment_count=data.get("segment_count") if isinstance(data.get("segment_count"), int) else None,
        has_audio=data.get("has_audio") is True,
        output=output if isinstance(output, dict) else None,
        error=str(data["error"]) if data.get("error") is not None else None,
        error_type=str(data["error_type"]) if data.get("error_type") is not None else None,
    )
    return record, data.get("input")


def _new_progress(stage: str) -> dict[str, Any]:
    return {"stage": stage, "done": 0, "total": 0, "t_first": None, "t_last": None}


def _eta_sec(progress: dict[str, Any], now_mono: float) -> float | None:
    """Sisa waktu (detik) dari rata-rata durasi chunk yang sudah selesai; None bila belum bisa ditaksir."""
    done, total = int(progress.get("done") or 0), int(progress.get("total") or 0)
    t_first, t_last = progress.get("t_first"), progress.get("t_last")
    if progress.get("stage") != "tts" or done <= 0 or total <= done or t_first is None or t_last is None:
        return None
    per_chunk = max(0.0, t_last - t_first) / done
    return round(max(0.0, per_chunk * (total - done) - (now_mono - t_last)), 1)


def _progress_output(progress: dict[str, Any] | None, started_ts: float | None, now: float) -> dict[str, Any]:
    info = progress or _new_progress("tts")
    elapsed = max(0.0, now - started_ts) if started_ts is not None else 0.0
    return {
        "stage": info["stage"],
        "done": int(info["done"]),
        "total": int(info["total"]),
        "elapsed_sec": round(elapsed, 1),
        "eta_sec": _eta_sec(info, time.monotonic()),
    }


def _timing_ms(record: dict[str, Any], now: float) -> dict[str, int]:
    """delayTime (ms menunggu di antrean) & executionTime (ms diproses), seperti RunPod."""
    created, started, finished = record["created_ts"], record.get("started_ts"), record.get("finished_ts")
    end = finished if finished is not None else now
    if started is None:
        delay, execution = end - created, 0.0
    else:
        delay, execution = started - created, end - started
    return {"delayTime": max(0, int(round(delay * 1000))), "executionTime": max(0, int(round(execution * 1000)))}


def _chunk_detail(progress: dict[str, Any] | None) -> str:
    if not progress or int(progress.get("total") or 0) <= 0:
        return ""
    return f"(berhenti setelah {int(progress['done'])}/{int(progress['total'])} chunk)"


def _describe_request(request: dict[str, Any]) -> str:
    """Ringkasan input untuk log: hanya panjang, tidak pernah isi naskah."""
    if "script" in request:
        return f"naskah {len(request['script'])} karakter"
    if "segments" in request:
        return f"{len(request['segments'])} segmen"
    return f"aksi {request.get('action')}"


# ---------------------------------------------------------------------------
# Antrean & penyimpanan job
# ---------------------------------------------------------------------------


class JobManager:
    """Antrean job FIFO + satu thread worker + persistensi di ``jobs_dir``.

    State dalam memori dilindungi satu lock (``_cond``); pemanggilan pipeline (sintesis, info) selalu
    dilakukan di luar lock. File: ``<id>.json`` (record; berisi ``input`` selama job masih antre) dan
    ``<id>.mp3`` (hasil). Panggil ``recover()`` lalu ``start()``.
    """

    def __init__(
        self,
        jobs_dir: str | Path,
        *,
        max_queue: int = DEFAULT_MAX_QUEUE,
        result_ttl_sec: float = DEFAULT_RESULT_TTL_HOURS * 3600.0,
        cleanup_interval_sec: float = 600.0,
        load_retry_delays: tuple[float, ...] | list[float] | None = None,
    ) -> None:
        self.jobs_dir = Path(jobs_dir)
        self.max_queue = max(1, int(max_queue))
        self.result_ttl_sec = float(result_ttl_sec)
        self.cleanup_interval_sec = max(0.05, float(cleanup_interval_sec))
        delays = LOAD_RETRY_DELAYS_SEC if load_retry_delays is None else load_retry_delays
        self.load_retry_delays = tuple(max(0.01, float(value)) for value in delays) or LOAD_RETRY_DELAYS_SEC
        self.started_at = time.time()
        self._cond = threading.Condition(threading.Lock())
        self._records: dict[str, dict[str, Any]] = {}
        self._queue: collections.deque[str] = collections.deque()
        self._progress: dict[str, dict[str, Any]] = {}
        self._reserved = 0
        self._seq = 0
        self._running_id: str | None = None
        self._cancel_event: threading.Event | None = None
        self._worker_state = "stopped"  # starting | loading | error | idle | running | stopped
        self._load_retry_at: float | None = None  # time.monotonic() percobaan muat ulang berikutnya (state error)
        self._retry_now = False
        self._stopping = False
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._cleaner: threading.Thread | None = None
        self._lock_fd: int | None = None
        self._recovered: dict[str, int] | None = None

    # -- path & penyimpanan ------------------------------------------------

    def record_path(self, job_id: str) -> Path:
        if not valid_job_id(job_id):
            raise ValueError("ID job tidak valid")
        return self.jobs_dir / f"{job_id}.json"

    def audio_path(self, job_id: str) -> Path:
        if not valid_job_id(job_id):
            raise ValueError("ID job tidak valid")
        return self.jobs_dir / f"{job_id}.mp3"

    def _write_record(self, record: dict[str, Any], job_input: Any = None) -> None:
        data = dict(record)
        if job_input is not None:
            data["input"] = job_input
        payload = json.dumps(data, allow_nan=False, separators=(",", ":"))  # ASCII: aman untuk surrogate
        _atomic_write(self.record_path(record["id"]), payload.encode("ascii"))

    def _save(self, record: dict[str, Any]) -> None:
        """Simpan record tanpa input. Gagal -> hanya dicatat (state di memori tetap acuan)."""
        try:
            self._write_record(record)
        except (OSError, ValueError, TypeError) as exc:
            logger.error("Gagal menyimpan record job %s: %s", record.get("id"), exc)

    def _remove_files(self, job_id: str) -> None:
        for path in (self.record_path(job_id), self.audio_path(job_id)):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            except OSError as exc:
                logger.warning("Tidak bisa menghapus %s: %s", path, exc)

    # -- siklus hidup ------------------------------------------------------

    def _lock_jobs_dir(self) -> None:
        """Kunci ``jobs_dir`` (fcntl.flock) agar dua proses server tidak memproses antrean yang sama."""
        if fcntl is None or self._lock_fd is not None:
            return
        path = self.jobs_dir / LOCK_FILE_NAME
        try:
            fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o600)
        except OSError as exc:
            logger.warning("Tidak bisa membuat file kunci %s (%s); lanjut tanpa kunci.", path, exc)
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                holder = os.pread(fd, 32, 0).decode("ascii", errors="replace").strip()
            except OSError:
                holder = ""
            os.close(fd)
            who = f" (PID {holder})" if holder.isdigit() else ""
            raise StorageError(
                f"Folder job {self.jobs_dir} sedang dipakai server lain{who}. Hentikan server itu dulu "
                "(mis. sudo systemctl stop marclabs-tts) atau pakai DATA_DIR lain."
            ) from None
        except OSError as exc:
            os.close(fd)
            logger.warning("Kunci %s tidak didukung filesystem ini (%s); lanjut tanpa kunci.", path, exc)
            return
        with contextlib.suppress(OSError):
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        self._lock_fd = fd

    def close(self) -> None:
        """Lepas kunci folder job (dipanggil ``stop``; aman dipanggil berulang)."""
        fd, self._lock_fd = self._lock_fd, None
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)

    def recover(self) -> dict[str, int]:
        """Kunci folder job lalu muat record dari disk (panggil sekali sebelum ``start``).

        IN_QUEUE -> masuk antrean lagi (urut waktu dibuat); IN_PROGRESS -> FAILED (server mati saat job
        diproses); hasil kedaluwarsa dihapus; file sementara & MP3 yatim dibersihkan; record rusak
        diganti nama menjadi ``<id>.json.bad``. ``StorageError`` bila folder tidak bisa dibuat atau sedang
        dipakai server lain.
        """
        if self._recovered is not None:
            return dict(self._recovered)
        try:
            self.jobs_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        except OSError as exc:
            raise StorageError(f"Tidak bisa membuat folder job {self.jobs_dir}: {exc}") from exc
        self._lock_jobs_dir()
        summary = {"loaded": 0, "requeued": 0, "interrupted": 0, "expired": 0, "invalid": 0, "orphans": 0}
        now = time.time()
        records: dict[str, dict[str, Any]] = {}
        queued: list[dict[str, Any]] = []
        max_seq = 0
        for path in sorted(self.jobs_dir.glob("*.json")):
            job_id = path.name[: -len(".json")]
            if not valid_job_id(job_id):
                continue
            try:
                record, job_input = _restore_record(job_id, json.loads(path.read_text(encoding="utf-8")))
            except (OSError, UnicodeDecodeError, ValueError, TypeError, RecursionError) as exc:
                summary["invalid"] += 1
                bad = path.with_name(path.name + ".bad")
                logger.warning("Record job %s rusak (%s); dipindah ke %s.", job_id, exc, bad.name)
                with contextlib.suppress(OSError):
                    os.replace(path, bad)
                continue
            max_seq = max(max_seq, record["seq"])
            status = record["status"]
            if status == "IN_QUEUE":
                if record["action"] == "tts" and isinstance(job_input, dict):
                    queued.append(record)
                else:
                    record.update(
                        status="FAILED", finished_ts=now, error_type="internal_error",
                        error="Input job tidak ditemukan saat server dimulai ulang; kirim ulang.",
                    )
                    self._save(record)
            elif status == "IN_PROGRESS":
                record.update(status="FAILED", finished_ts=now, error=RESTART_ERROR, error_type="internal_error")
                self._save(record)
                summary["interrupted"] += 1
            else:
                if record["finished_ts"] is None:
                    record["finished_ts"] = now
                    self._save(record)
                elif now - record["finished_ts"] > self.result_ttl_sec:
                    self._remove_files(job_id)
                    summary["expired"] += 1
                    continue
                elif job_input is not None:
                    self._save(record)  # buang input yang tertinggal
            records[job_id] = record
        for path in self.jobs_dir.iterdir():
            name = path.name
            if name.startswith(".") and name.endswith(".tmp"):
                with contextlib.suppress(OSError):
                    path.unlink()
            elif name.endswith(".mp3"):
                owner = records.get(name[: -len(".mp3")])
                if owner is None or owner["status"] != "COMPLETED" or not owner["has_audio"]:
                    summary["orphans"] += 1
                    with contextlib.suppress(OSError):
                        path.unlink()
        queued.sort(key=lambda rec: (rec["created_ts"], rec["seq"]))
        with self._cond:
            self._records.update(records)
            self._queue.extend(rec["id"] for rec in queued)
            self._seq = max(self._seq, max_seq)
        summary["loaded"] = len(records)
        summary["requeued"] = len(queued)
        self._recovered = dict(summary)
        if any(summary.values()):
            logger.info(
                "Memulihkan job dari %s: %d record, %d kembali ke antrean, %d gagal karena server dimulai ulang, "
                "%d kedaluwarsa dihapus, %d rusak, %d file MP3 yatim dihapus.",
                self.jobs_dir, summary["loaded"], summary["requeued"], summary["interrupted"],
                summary["expired"], summary["invalid"], summary["orphans"],
            )
        return summary

    def start(self) -> None:
        """Jalankan thread worker (memuat model dulu) dan thread pembersih hasil kedaluwarsa."""
        with self._cond:
            if self._worker is not None:
                return
            self._worker_state = "starting"
        self._worker = threading.Thread(target=self._worker_main, name="tts-worker", daemon=True)
        self._cleaner = threading.Thread(target=self._cleaner_main, name="tts-cleanup", daemon=True)
        self._worker.start()
        self._cleaner.start()

    def begin_shutdown(self) -> None:
        """Berhenti menerima job; antrean tetap tersimpan untuk start berikutnya.

        Job TTS yang sedang berjalan berhenti di batas chunk berikutnya (``stop_event``) dan dicatat CANCELLED
        oleh worker; bila semua chunk-nya sudah selesai (tinggal encode MP3), hasilnya tetap disimpan
        (COMPLETED). Aksi warmup yang masih menunggu model langsung dicatat CANCELLED.
        """
        cancelled: list[str] = []
        with self._cond:
            if self._stopping:
                return
            self._stopping = True
            running = self._running_id
            for job_id, record in self._records.items():
                if record["status"] == "IN_PROGRESS" and job_id != running and record["action"] != "tts":
                    self._mark_cancelled(record, CANCEL_BY_SHUTDOWN)
                    self._save(record)
                    cancelled.append(job_id)
            self._cond.notify_all()
            queued = len(self._queue)
        self._stop_event.set()
        for job_id in cancelled:
            logger.warning("Job %s dibatalkan karena server berhenti.", job_id)
        if running is not None:
            logger.warning(
                "Job %s sedang diproses: berhenti di batas chunk berikutnya (dicatat CANCELLED); bila semua chunk "
                "sudah selesai, hasilnya tetap disimpan.", running,
            )
        if queued:
            logger.info("%d job antre disimpan dan diproses lagi saat server start berikutnya.", queued)

    def stop(self, timeout: float | None = None) -> bool:
        """``begin_shutdown`` + tunggu worker menyelesaikan chunk yang sedang berjalan (atau encode MP3 bila
        semua chunk sudah selesai), lalu lepas kunci.

        Bila model masih dimuat, worker tidak ditunggu (pemuatan tidak bisa dihentikan). Return True bila
        thread worker sudah berhenti.
        """
        self.begin_shutdown()
        worker = self._worker
        if worker is not None and worker.is_alive():
            if self.worker_state in ("starting", "loading"):
                logger.warning("Model masih dimuat; server keluar tanpa menunggu pemuatan selesai.")
            else:
                with self._cond:
                    busy = self._running_id is not None
                if busy:
                    logger.info("Menunggu chunk yang sedang berjalan selesai (bisa beberapa menit di CPU)...")
                worker.join(timeout)
        cleaner = self._cleaner
        if cleaner is not None and cleaner.is_alive():
            cleaner.join(2.0)
        self.close()
        return worker is None or not worker.is_alive()

    @property
    def worker_state(self) -> str:
        with self._cond:
            return self._worker_state

    @property
    def stopping(self) -> bool:
        with self._cond:
            return self._stopping

    # -- worker ------------------------------------------------------------

    def _set_worker_stopped(self) -> None:
        with self._cond:
            self._worker_state = "stopped"
            self._load_retry_at = None
            self._cond.notify_all()

    def _load_engine(self) -> bool:
        """Muat model (``pipeline.init_engine``). Bila gagal: antrean TIDAK disentuh (job tetap IN_QUEUE beserta
        inputnya), job TTS baru ditolak (503), lalu pemuatan dicoba lagi setelah ``load_retry_delays`` atau
        segera lewat ``request_load_retry`` (aksi warmup). Return False bila server berhenti lebih dulu.
        """
        failures = 0
        while True:
            with self._cond:
                if self._stopping:
                    break
                self._worker_state = "loading"
                self._load_retry_at = None
            try:
                pipeline.init_engine()
            except BaseException:  # noqa: BLE001 - init_engine hanya meneruskan KeyboardInterrupt/SystemExit
                logger.exception("Worker berhenti saat memuat model.")
                break
            state = pipeline.engine_state()
            if state["state"] == "ready":
                return True
            if state["state"] != "error":
                continue  # error baru saja dihapus (warmup): muat / tunggu pemuatan lagi
            delay = self.load_retry_delays[min(failures, len(self.load_retry_delays) - 1)]
            failures += 1
            with self._cond:
                if self._stopping:
                    break
                queued = len(self._queue)
                self._worker_state = "error"
                self._load_retry_at = time.monotonic() + delay
                self._cond.notify_all()
            logger.error(
                "Model gagal dimuat: %s | %d job antre TIDAK dijalankan (tetap tersimpan) dan job TTS baru ditolak "
                "(HTTP 503). Pemuatan dicoba lagi otomatis dalam %.0f s, atau segera lewat aksi warmup setelah "
                "penyebabnya diperbaiki.", state["error"], queued, delay,
            )
            with self._cond:
                while not self._stopping and not self._retry_now:
                    remaining = (self._load_retry_at or 0.0) - time.monotonic()
                    if remaining <= 0:
                        break
                    self._cond.wait(remaining)
                self._retry_now = False
            pipeline.clear_engine_error()  # 'error' -> 'not_loaded'; no-op bila warmup sudah memuat ulang
        self._set_worker_stopped()
        return False

    def request_load_retry(self) -> None:
        """Coba muat model lagi sekarang (dipanggil aksi warmup saat model berstatus error)."""
        pipeline.clear_engine_error()
        with self._cond:
            self._retry_now = True
            self._cond.notify_all()

    def load_retry_in_sec(self) -> float | None:
        """Detik sampai percobaan muat ulang otomatis berikutnya (None bila tidak sedang menunggu)."""
        with self._cond:
            retry_at = self._load_retry_at if self._worker_state == "error" else None
        return None if retry_at is None else round(max(0.0, retry_at - time.monotonic()), 1)

    def _worker_main(self) -> None:
        if not self._load_engine():
            return
        while True:
            with self._cond:
                self._worker_state = "idle"
                while not self._stopping and not self._queue:
                    self._cond.wait()
                if self._stopping:
                    break
                job_id = self._queue.popleft()
                record = self._records.get(job_id)
                if record is None or record["status"] != "IN_QUEUE":
                    continue
                cancel_event = threading.Event()
                record["status"] = "IN_PROGRESS"
                record["started_ts"] = time.time()
                self._progress[job_id] = _new_progress("tts" if pipeline.ENGINE is not None else "loading")
                self._running_id, self._cancel_event = job_id, cancel_event
                self._worker_state = "running"
                self._cond.notify_all()
            try:
                outcome = self._execute(job_id, cancel_event)
            except Exception as exc:  # noqa: BLE001 - worker tidak boleh mati karena satu job
                logger.exception("Kesalahan tak terduga di worker saat memproses job %s.", job_id)
                outcome = pipeline.JobOutcome(
                    output={"error": f"Kesalahan internal server: {type(exc).__name__}: {exc}",
                            "error_type": "internal_error"}
                )
            try:
                self._finish_tts(job_id, outcome, cancel_event)
            except Exception:  # noqa: BLE001
                logger.exception("Gagal mencatat hasil job %s.", job_id)
                with self._cond:
                    self._progress.pop(job_id, None)
                    if self._running_id == job_id:
                        self._running_id, self._cancel_event = None, None
                    self._cond.notify_all()
        with self._cond:
            self._worker_state = "stopped"
            self._cond.notify_all()

    def _read_input(self, job_id: str) -> tuple[Any, str | None]:
        try:
            data = json.loads(self.record_path(job_id).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError, RecursionError) as exc:
            return None, f"Input job tidak bisa dibaca dari disk: {exc}"
        job_input = data.get("input") if isinstance(data, dict) else None
        if not isinstance(job_input, dict):
            return None, "Input job tidak ditemukan di disk; kirim ulang."
        return job_input, None

    def _execute(self, job_id: str, cancel_event: threading.Event) -> Any:
        job_input, problem = self._read_input(job_id)
        with self._cond:
            record = self._records.get(job_id)
            if record is not None and record["status"] == "IN_PROGRESS":
                self._save(record)  # IN_PROGRESS, input dibuang dari file
        if job_input is None:
            return pipeline.JobOutcome(output={"error": problem, "error_type": "internal_error"})
        logger.info("Job %s mulai diproses.", job_id)
        return pipeline.run_job(
            {"id": job_id, "input": job_input},
            cancel_event=cancel_event,
            progress=self._progress_callback(job_id),
            stop_event=self._stop_event,  # server berhenti: hanya di batas chunk; chunk yang lengkap tetap di-encode
        )

    def _progress_callback(self, job_id: str) -> Callable[[int, int], None]:
        def report(done: int, total: int) -> None:
            now = time.monotonic()
            with self._cond:
                info = self._progress.get(job_id)
                if info is None:
                    return
                if info["t_first"] is None or done <= 0:
                    info["t_first"] = now
                info["t_last"] = now
                info["done"], info["total"] = int(done), int(total)
                info["stage"] = "encode" if total > 0 and done >= total else "tts"
                eta = _eta_sec(info, now)
            if done > 0:
                logger.info(
                    "Job %s: chunk %d/%d selesai%s.", job_id, done, total,
                    f", sisa sekitar {eta:.0f} s" if eta is not None else "",
                )

        return report

    def _finish_tts(self, job_id: str, outcome: Any, cancel_event: threading.Event) -> None:
        output = outcome.output if isinstance(getattr(outcome, "output", None), dict) else {}
        mp3 = getattr(outcome, "mp3", None)
        cancelled = cancel_event.is_set() or output.get("error_type") == "cancelled"
        saved = False
        save_error: str | None = None
        if not cancelled and "error" not in output and mp3 is not None:
            try:
                _atomic_write(self.audio_path(job_id), mp3)
                saved = True
            except OSError as exc:
                save_error = f"Gagal menyimpan MP3 hasil ke disk: {exc}"
        drop_audio = False
        final: dict[str, Any] | None = None
        with self._cond:
            progress = self._progress.pop(job_id, None)
            if self._running_id == job_id:
                self._running_id, self._cancel_event = None, None
            record = self._records.get(job_id)
            if record is None:
                drop_audio = saved
            else:
                if record["status"] == "CANCELLED" or cancelled:
                    if record["status"] == "CANCELLED":
                        reason = record.get("error")
                    elif self._stopping and not cancel_event.is_set():
                        reason = CANCEL_BY_SHUTDOWN  # berhenti di batas chunk karena server berhenti
                    else:
                        reason = None
                    message = reason or str(output.get("error") or CANCEL_BY_USER)
                    detail = _chunk_detail(progress)
                    if detail and detail not in message:
                        message = f"{message} {detail}"
                    self._set_terminal(record, "CANCELLED", error=message, error_type="cancelled")
                    drop_audio = saved
                elif save_error is not None:
                    self._set_terminal(record, "FAILED", error=save_error, error_type="internal_error")
                elif "error" in output:
                    self._set_terminal(
                        record, "FAILED", error=str(output.get("error")),
                        error_type=str(output.get("error_type") or "internal_error"),
                    )
                else:
                    self._set_terminal(record, "COMPLETED", output=output, has_audio=saved)
                self._save(record)
                final = dict(record)
            self._cond.notify_all()
        if drop_audio:
            with contextlib.suppress(OSError):
                self.audio_path(job_id).unlink()
        if final is not None:
            self._log_finished(final)

    @staticmethod
    def _set_terminal(
        record: dict[str, Any],
        status: str,
        *,
        error: str | None = None,
        error_type: str | None = None,
        output: dict[str, Any] | None = None,
        has_audio: bool = False,
    ) -> None:
        record.update(
            status=status, finished_ts=time.time(), error=error, error_type=error_type, output=output,
            has_audio=has_audio,
        )

    def _mark_cancelled(self, record: dict[str, Any], reason: str) -> None:
        self._set_terminal(record, "CANCELLED", error=reason, error_type="cancelled")

    @staticmethod
    def _log_finished(record: dict[str, Any]) -> None:
        timing = _timing_ms(record, time.time())
        exec_sec = timing["executionTime"] / 1000.0
        if record["status"] == "COMPLETED":
            output = record.get("output") or {}
            if record["action"] == "tts":
                logger.info(
                    "Job %s selesai: %.1f s audio, %s byte, diproses %.1f s (antre %.1f s).",
                    record["id"], float(output.get("duration_sec") or 0.0), output.get("size_bytes"), exec_sec,
                    timing["delayTime"] / 1000.0,
                )
            else:
                logger.info("Job %s (%s) selesai.", record["id"], record["action"])
            return
        error_type = record.get("error_type") or "?"
        if error_type == "invalid_input":
            detail = ""  # pesan validasi bisa mengutip naskah: tidak dicatat
        else:
            detail = ": " + _short(record.get("error") or "")
        logger.warning("Job %s %s [%s] setelah %.1f s%s", record["id"], record["status"], error_type, exec_sec, detail)

    # -- API untuk handler HTTP --------------------------------------------

    def submit(self, job_input: Any) -> dict[str, Any]:
        """Validasi & terima job. Return ``{"id", "status"}``.

        Raise ``pipeline.InputError`` (400), ``QueueFullError`` (429), ``ShuttingDownError`` (503),
        ``EngineUnavailableError`` (503, model gagal dimuat), ``StorageError`` (500). Aksi info dijalankan
        langsung (warmup saat model dimuat: thread pembantu). Naskah job TTS langsung di-parse dan dicek
        panjangnya (``pipeline.precheck_job``), jadi input yang pasti gagal ditolak sekarang, bukan setelah antre.
        """
        request = pipeline.validate_job_input(job_input)
        if request["action"] != "tts":
            return self._submit_info(request, job_input)
        try:
            pipeline.precheck_job(request)
        except pipeline.InputError:
            raise
        except Exception as exc:  # noqa: BLE001 - cek awal hanya membantu; sisanya dicek lagi saat diproses
            logger.warning("Cek awal input gagal (%s); job tetap diterima dan dicek lagi saat diproses.",
                           type(exc).__name__)
        engine = pipeline.engine_state()
        if engine["state"] == "error":
            retry = self.load_retry_in_sec()
            when = f"sekitar {retry:.0f} s lagi" if retry is not None else "segera"
            raise EngineUnavailableError(
                f"Model gagal dimuat: {engine['error']} | Job TTS baru ditolak sampai model berhasil dimuat. "
                f"Server mencoba memuat ulang otomatis ({when}), atau segera lewat aksi warmup setelah penyebabnya "
                "diperbaiki. Job yang sudah antre tetap disimpan.",
                retry_after_sec=retry,
            )
        with self._cond:
            if self._stopping:
                raise ShuttingDownError("Server sedang berhenti; job baru tidak diterima. Coba lagi nanti.")
            if len(self._queue) + self._reserved >= self.max_queue:
                raise QueueFullError(
                    f"Antrean penuh ({len(self._queue)} job menunggu, maks. {self.max_queue} = env MAX_QUEUE). "
                    "Coba lagi nanti."
                )
            self._reserved += 1
            self._seq += 1
            seq = self._seq
        job_id = new_job_id()
        record = _new_record(job_id, action="tts", output_name=request["output_name"], created_ts=time.time(), seq=seq)
        if "script" in request:
            record["script_chars"] = len(request["script"])
        else:
            record["segment_count"] = len(request["segments"])
        try:
            self._write_record(record, job_input)
        except Exception as exc:  # noqa: BLE001 - slot antrean harus selalu dikembalikan
            with self._cond:
                self._reserved -= 1
            if isinstance(exc, (ValueError, TypeError, RecursionError)):  # json.dumps: input bukan JSON valid
                raise pipeline.InputError(
                    "Input berisi nilai yang tidak bisa disimpan sebagai JSON (mis. angka tak hingga atau NaN)."
                ) from exc
            raise StorageError(f"Gagal menyimpan job ke {self.jobs_dir}: {type(exc).__name__}: {exc}") from exc
        with self._cond:
            self._reserved -= 1
            self._records[job_id] = record
            self._queue.append(job_id)
            position = len(self._queue)
            self._cond.notify_all()
        logger.info("Job %s masuk antrean (posisi %d): %s.", job_id, position, _describe_request(request))
        return {"id": job_id, "status": "IN_QUEUE"}

    def _submit_info(self, request: dict[str, Any], job_input: Any) -> dict[str, Any]:
        action = request["action"]
        job_id = new_job_id()
        now = time.time()
        with self._cond:
            if self._stopping:
                raise ShuttingDownError("Server sedang berhenti; job baru tidak diterima. Coba lagi nanti.")
        engine_state = pipeline.engine_state()["state"]
        if action == "warmup" and engine_state == "error":
            logger.info("Aksi warmup: mencoba memuat ulang model yang sebelumnya gagal dimuat.")
            self.request_load_retry()
            engine_state = pipeline.engine_state()["state"]
        with self._cond:
            if self._stopping:
                raise ShuttingDownError("Server sedang berhenti; job baru tidak diterima. Coba lagi nanti.")
            self._seq += 1
            record = _new_record(job_id, action=action, output_name=request["output_name"], created_ts=now, seq=self._seq)
            record["status"], record["started_ts"] = "IN_PROGRESS", now
            self._records[job_id] = record
            self._progress[job_id] = _new_progress("loading")
        if action == "warmup" and engine_state in ("not_loaded", "loading"):
            with self._cond:
                if record["status"] == "IN_PROGRESS":
                    self._save(record)
            helper = threading.Thread(
                target=self._run_info_job, args=(job_id, job_input), name=f"tts-warmup-{job_id[4:12]}", daemon=True
            )
            helper.start()
            logger.info("Job %s (warmup) menunggu model selesai dimuat.", job_id)
            return {"id": job_id, "status": "IN_PROGRESS"}
        self._run_info_job(job_id, job_input)
        with self._cond:
            return {"id": job_id, "status": record["status"]}

    def _run_info_job(self, job_id: str, job_input: Any) -> None:
        try:
            outcome = pipeline.run_job({"id": job_id, "input": job_input})
        except Exception as exc:  # noqa: BLE001 - run_job seharusnya tidak raise
            logger.exception("Aksi info job %s gagal.", job_id)
            outcome = pipeline.JobOutcome(
                output={"error": f"Kesalahan internal: {type(exc).__name__}: {exc}", "error_type": "internal_error"}
            )
        output = outcome.output if isinstance(outcome.output, dict) else {}
        final: dict[str, Any] | None = None
        with self._cond:
            self._progress.pop(job_id, None)
            record = self._records.get(job_id)
            if record is not None and record["status"] == "IN_PROGRESS":
                if "error" in output:
                    error_type = str(output.get("error_type") or "internal_error")
                    status = "CANCELLED" if error_type == "cancelled" else "FAILED"
                    self._set_terminal(record, status, error=str(output.get("error")), error_type=error_type)
                else:
                    self._set_terminal(record, "COMPLETED", output=output)
                self._save(record)
                final = dict(record)
            self._cond.notify_all()
        if final is not None:
            self._log_finished(final)

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        """Batalkan job. Antre: langsung CANCELLED; berjalan: CANCELLED + worker berhenti di batas chunk
        berikutnya; sudah selesai: tidak berubah. None bila job tidak dikenal."""
        with self._cond:
            record = self._records.get(job_id)
            if record is None:
                return None
            status = record["status"]
            if status in TERMINAL_STATUSES:
                return {"id": job_id, "status": status}
            if status == "IN_QUEUE":
                with contextlib.suppress(ValueError):
                    self._queue.remove(job_id)
            elif job_id == self._running_id and self._cancel_event is not None:
                self._cancel_event.set()
            self._mark_cancelled(record, CANCEL_BY_USER)
            self._save(record)
            self._cond.notify_all()
        logger.info("Job %s dibatalkan (sebelumnya %s).", job_id, status)
        return {"id": job_id, "status": "CANCELLED"}

    def get_record(self, job_id: str) -> dict[str, Any] | None:
        """Salinan record job (tanpa input) atau None."""
        with self._cond:
            record = self._records.get(job_id)
            return dict(record) if record is not None else None

    def queue_ids(self) -> list[str]:
        with self._cond:
            return list(self._queue)

    def wait_for(self, job_id: str, timeout_sec: float) -> None:
        """Tunggu sampai job selesai (COMPLETED/FAILED/CANCELLED), server berhenti, atau timeout."""
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        with self._cond:
            while True:
                record = self._records.get(job_id)
                if record is None or record["status"] in TERMINAL_STATUSES or self._stopping:
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                self._cond.wait(remaining)

    def status_payload(self, job_id: str, *, include_audio: bool = True) -> dict[str, Any] | None:
        """Respons ``/status/<id>`` gaya RunPod (``audio_base64`` dibaca dari disk); None bila tidak dikenal."""
        payload, audio_path = self.status_parts(job_id, include_audio=include_audio)
        if payload is not None and audio_path is not None:
            output = payload["output"]
            try:
                output["audio_base64"] = base64.b64encode(audio_path.read_bytes()).decode("ascii")
            except OSError as exc:
                output["error"] = f"File MP3 hasil tidak bisa dibaca di server: {exc}"
                output["error_type"] = "internal_error"
        return payload

    def status_parts(self, job_id: str, *, include_audio: bool = True) -> tuple[dict[str, Any] | None, Path | None]:
        """Seperti ``status_payload`` tetapi MP3 tidak dibaca: ``(payload, path MP3 untuk audio_base64)``.

        Path hanya diisi untuk job COMPLETED yang punya audio bila ``include_audio``; handler HTTP lalu
        men-stream base64-nya sebagai key terakhir ``output`` (hemat RAM).
        """
        with self._cond:
            record = self._records.get(job_id)
            if record is None:
                return None, None
            record = dict(record)
            progress = dict(self._progress[job_id]) if job_id in self._progress else None
            position = None
            if record["status"] == "IN_QUEUE":
                with contextlib.suppress(ValueError):
                    position = self._queue.index(job_id) + 1
        now = time.time()
        status = record["status"]
        payload: dict[str, Any] = {"id": job_id, "status": status}
        payload.update(_timing_ms(record, now))
        audio_path: Path | None = None
        if status == "IN_QUEUE":
            payload["queuePosition"] = position
            engine = pipeline.engine_state()
            payload["engine_state"] = engine["state"]
            if engine["state"] == "error":  # job tetap antre sampai model berhasil dimuat ulang
                payload["engine_error"] = engine["error"]
                payload["load_retry_in_sec"] = self.load_retry_in_sec()
        elif status == "IN_PROGRESS":
            payload["output"] = _progress_output(progress, record.get("started_ts"), now)
        elif status == "COMPLETED":
            output = dict(record.get("output") or {})
            if record.get("has_audio"):
                if include_audio:
                    audio_path = self.audio_path(job_id)
                else:
                    output["audio_url"] = f"/result/{job_id}.mp3"
            payload["output"] = output  # selalu key terakhir (handler menyisipkan audio_base64 di ujungnya)
        else:
            cancelled = status == "CANCELLED"
            payload["error"] = record.get("error") or ("Job dibatalkan." if cancelled else "Job gagal.")
            payload["error_type"] = record.get("error_type") or ("cancelled" if cancelled else "internal_error")
        return payload, audio_path

    def health(self) -> dict[str, Any]:
        """Ringkasan ``/health``: status engine, jumlah job per status, dan keadaan worker.

        ``load_retry_in_sec``: detik sampai model dicoba dimuat ulang otomatis (hanya saat status error).
        """
        engine = pipeline.engine_state()
        with self._cond:
            counts = dict.fromkeys(_COUNT_KEYS.values(), 0)
            for record in self._records.values():
                counts[_COUNT_KEYS[record["status"]]] += 1
            worker = self._worker_state
        return {
            "status": {"ready": "ok", "error": "error"}.get(engine["state"], "loading"),
            "engine": engine,
            "jobs": counts,
            "workers": {
                "idle": int(worker == "idle"),
                "running": int(worker == "running"),
                "initializing": int(worker in ("starting", "loading")),
            },
            "load_retry_in_sec": self.load_retry_in_sec(),
            "max_queue": self.max_queue,
            "uptime_sec": round(max(0.0, time.time() - self.started_at), 1),
        }

    def list_jobs(self, limit: int = JOBS_LIMIT_DEFAULT) -> list[dict[str, Any]]:
        """Job terbaru dulu (maks. ``limit``): ringkasan tanpa input/output lengkap."""
        with self._cond:
            ordered = sorted(self._records.values(), key=lambda rec: (rec["created_ts"], rec["seq"]), reverse=True)
            records = [dict(rec) for rec in ordered[: max(0, int(limit))]]
            positions = {job_id: index + 1 for index, job_id in enumerate(self._queue)}
        now = time.time()
        jobs: list[dict[str, Any]] = []
        for record in records:
            output = record.get("output") or {}
            timing = _timing_ms(record, now)
            item: dict[str, Any] = {
                "id": record["id"],
                "status": record["status"],
                "action": record["action"],
                "output_name": record["output_name"],
                "created_at": _iso(record["created_ts"]),
                "started_at": _iso(record.get("started_ts")),
                "finished_at": _iso(record.get("finished_ts")),
                "duration_sec": output.get("duration_sec") if record.get("has_audio") else None,
                "size_bytes": output.get("size_bytes") if record.get("has_audio") else None,
                "execution_sec": round(timing["executionTime"] / 1000.0, 1),
                "error_type": record.get("error_type"),
            }
            if record["status"] == "IN_QUEUE":
                item["queuePosition"] = positions.get(record["id"])
            jobs.append(item)
        return jobs

    def cleanup_expired(self, now: float | None = None) -> int:
        """Hapus record + MP3 job yang selesai lebih dari ``result_ttl_sec`` lalu. Return jumlahnya."""
        now = time.time() if now is None else float(now)
        expired: list[str] = []
        with self._cond:
            for job_id, record in list(self._records.items()):
                finished = record.get("finished_ts")
                if (
                    record["status"] in TERMINAL_STATUSES
                    and finished is not None
                    and now - finished > self.result_ttl_sec
                    and job_id != self._running_id
                    and job_id not in self._progress
                ):
                    del self._records[job_id]
                    expired.append(job_id)
        for job_id in expired:
            self._remove_files(job_id)
        if expired:
            logger.info("%d job kedaluwarsa dihapus (lebih dari %.1f jam).", len(expired), self.result_ttl_sec / 3600)
        return len(expired)

    def _cleaner_main(self) -> None:
        while not self._stop_event.wait(self.cleanup_interval_sec):
            try:
                self.cleanup_expired()
            except Exception:  # noqa: BLE001
                logger.exception("Pembersihan job kedaluwarsa gagal.")


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

_ROUTES: tuple[tuple[str, re.Pattern[str], tuple[str, ...]], ...] = (
    ("run", re.compile(r"/run"), ("POST",)),
    ("runsync", re.compile(r"/runsync"), ("POST",)),
    ("status", re.compile(r"/status/([^/]+)"), ("GET",)),
    ("cancel", re.compile(r"/cancel/([^/]+)"), ("POST",)),
    ("health", re.compile(r"/health"), ("GET",)),
    ("jobs", re.compile(r"/jobs"), ("GET",)),
    ("result", re.compile(r"/result/([^/]+)"), ("GET",)),
)


def _error_body(message: str, error_type: str) -> dict[str, str]:
    return {"error": message, "error_type": error_type}


def _reject_json_constant(name: str) -> Any:
    raise ValueError(f"nilai {name} tidak diizinkan")


def _finite_json_float(text: str) -> float:
    """Angka desimal JSON; angka di luar jangkauan float (mis. 1e999 -> inf) ditolak seperti NaN/Infinity."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"angka {text[:40]} di luar jangkauan")
    return value


def _query_value(query: dict[str, list[str]], name: str) -> str | None:
    values = query.get(name)
    return values[-1] if values else None


def _query_int(query: dict[str, list[str]], name: str, default: int, low: int, high: int) -> int:
    raw = (_query_value(query, name) or "").strip()
    if not raw:
        return default
    try:
        value = int(float(raw))
    except (ValueError, OverflowError):
        return default
    return max(low, min(high, value))


def _audio_flag(query: dict[str, list[str]]) -> bool:
    return (_query_value(query, "audio") or "").strip().lower() not in ("0", "false", "no", "off")


def _safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-.") or "tts-output"


class TTSRequestHandler(BaseHTTPRequestHandler):
    """Handler route JSON server TTS. Satu request per koneksi (``Connection: close``)."""

    server: TTSHTTPServer
    server_version = "marclabs-tts-cpu"
    protocol_version = "HTTP/1.1"
    timeout = 60  # detik per operasi socket (baca header/body, tulis respons)

    _sent = False
    _chunked = False
    _body_remaining: int | None = 0  # None = panjang body tidak diketahui (chunked / Content-Length rusak)

    def version_string(self) -> str:
        return self.server_version

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - signature dari stdlib
        logger.debug("%s %s", self.address_string(), format % args)

    def log_error(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.info("%s %s", self.address_string(), format % args)

    def do_GET(self) -> None:  # noqa: N802 - nama dari BaseHTTPRequestHandler
        self._dispatch()

    do_POST = do_HEAD = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_GET

    # -- body & respons ------------------------------------------------------

    def _prepare_body_state(self) -> None:
        self._sent = False
        self._chunked = "chunked" in (self.headers.get("Transfer-Encoding") or "").lower()
        raw = self.headers.get("Content-Length")
        if self._chunked:
            self._body_remaining = None
        elif raw is None:
            self._body_remaining = 0
        else:
            try:
                length = int(raw.strip())
            except ValueError:
                length = -1
            self._body_remaining = length if length >= 0 else None

    def handle_expect_100(self) -> bool:
        """Tolak sebelum client mengirim body (Expect: 100-continue) bila key salah atau body terlalu besar."""
        self.close_connection = True
        self._prepare_body_state()
        if not self._authorized():
            self._body_remaining = 0
            self._send_unauthorized()
            return False
        problem = self._browser_request_problem()
        if problem is not None:
            self._body_remaining = 0
            self._send_forbidden(problem)
            return False
        length = self._body_remaining
        if length is not None and length > self.server.max_request_bytes:
            self._body_remaining = 0
            self._send_too_large(length)
            return False
        return super().handle_expect_100()

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        """Error protokol dari BaseHTTPRequestHandler (400/414/431/501) dalam format JSON."""
        self.close_connection = True
        if self._sent:
            return
        short = self.responses.get(code, ("Error", ""))[0]
        with contextlib.suppress(OSError):
            self._send_json(code, _error_body(message or short, "http_error"))

    def _start_response(self, code: int, content_type: str, length: int, headers: dict[str, str] | None = None) -> None:
        self._sent = True
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.send_header("Connection", "close")
        self.end_headers()

    def _finish_response(self) -> None:
        if self._body_remaining != 0:
            self._linger_drain()

    def _send_bytes(self, code: int, body: bytes, content_type: str, headers: dict[str, str] | None = None) -> None:
        self._start_response(code, content_type, len(body), headers)
        if self.command != "HEAD" and body:
            view = memoryview(body)
            for start in range(0, len(view), _IO_CHUNK):
                self.wfile.write(view[start : start + _IO_CHUNK])
        self._finish_response()

    def _send_json(self, code: int, payload: Any, headers: dict[str, str] | None = None) -> None:
        body = json.dumps(payload, allow_nan=False).encode("ascii")  # ASCII-escaped: aman untuk teks apa pun
        self._send_bytes(code, body, "application/json; charset=utf-8", headers)

    def _send_status(self, job_id: str, include_audio: bool) -> bool:
        """Kirim status job (200). ``audio_base64`` di-stream dari file MP3 per blok, tidak dimuat utuh ke RAM.

        Return False (tanpa respons) bila job tidak dikenal.
        """
        payload, audio_path = self.server.manager.status_parts(job_id, include_audio=include_audio)
        if payload is None:
            return False
        if audio_path is None:
            self._send_json(200, payload)
            return True
        output = payload["output"]
        try:
            fh = open(audio_path, "rb")  # noqa: SIM115 - ditutup oleh with di bawah
        except OSError as exc:
            output["error"] = f"File MP3 hasil tidak bisa dibaca di server: {exc}"
            output["error_type"] = "internal_error"
            self._send_json(200, payload)
            return True
        with fh:
            size = os.fstat(fh.fileno()).st_size
            # "output" adalah key terakhir payload -> JSON berakhir dengan "}}"; sisipkan audio_base64 di sana.
            head = json.dumps(payload, allow_nan=False).encode("ascii")[:-2]
            prefix = head + (b', "audio_base64": "' if output else b'"audio_base64": "')
            suffix = b'"}}'
            length = len(prefix) + 4 * ((size + 2) // 3) + len(suffix)
            self._start_response(200, "application/json; charset=utf-8", length)
            if self.command != "HEAD":
                self.wfile.write(prefix)
                remaining = size
                while remaining > 0:
                    block = fh.read(min(_B64_BLOCK, remaining))
                    if not block:
                        raise ConnectionError(f"file MP3 {audio_path.name} terpotong saat dikirim")
                    self.wfile.write(base64.b64encode(block))
                    remaining -= len(block)
                self.wfile.write(suffix)
        self._finish_response()
        return True

    def _linger_drain(self) -> None:
        """Body request yang belum dibaca: tutup sisi tulis lalu buang sisa body (maks. 5 s).

        Tanpa ini, menutup socket yang masih berisi data masuk membuat kernel mengirim RST sehingga client
        bisa kehilangan respons error (mis. 401/413) dan hanya melihat 'connection reset'.
        """
        remaining = self._body_remaining
        self._body_remaining = 0
        try:
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_WR)
        except OSError:
            return
        budget = remaining if remaining is not None else 1 << 62
        deadline = time.monotonic() + _LINGER_SEC
        try:
            self.connection.settimeout(1.0)
            while budget > 0 and time.monotonic() < deadline:
                chunk = self.rfile.read1(min(_IO_CHUNK, budget))
                if not chunk:
                    break
                budget -= len(chunk)
        except (OSError, ValueError):
            pass

    def _send_unauthorized(self) -> None:
        logger.warning(
            "Request ditolak (API key salah/tidak ada) dari %s: %s %s", self.address_string(), self.command,
            urllib.parse.urlsplit(self.path).path[:120],
        )
        self._send_json(
            401,
            _error_body("API key tidak valid atau tidak dikirim. Kirim header 'Authorization: Bearer <TTS_API_KEY>'.",
                        "unauthorized"),
            headers={"WWW-Authenticate": 'Bearer realm="marclabs-tts"'},
        )

    def _browser_request_problem(self) -> str | None:
        """Tanpa TTS_API_KEY: tolak request dari browser yang bukan milik mesin ini.

        - Header ``Origin`` bukan loopback: halaman web lain (CSRF) mencoba memakai server lokal ini.
        - Header ``Host`` bukan loopback: DNS rebinding (nama domain penyerang diarahkan ke 127.0.0.1).
        client_local.py, curl, dan SSH tunnel selalu mengirim Host loopback tanpa Origin, jadi tidak terpengaruh.
        Dengan TTS_API_KEY tidak dicek: browser tidak tahu key-nya (dan reverse proxy boleh meneruskan Host-nya).
        """
        if self.server.api_key:
            return None
        origin = self.headers.get("Origin")
        if origin is not None and not _origin_is_loopback(origin):
            return (
                "Request dari halaman web lain ditolak (header Origin bukan localhost). Server tanpa TTS_API_KEY "
                "hanya melayani client di mesin ini (mis. client_local.py)."
            )
        host = self.headers.get("Host")
        if host is not None and not _authority_is_loopback(host):
            return (
                f"Host '{_short(host, 80)}' ditolak: server tanpa TTS_API_KEY hanya menerima Host localhost / "
                "127.0.0.1 / [::1]. Isi TTS_API_KEY bila server diakses lewat nama host lain (mis. reverse proxy)."
            )
        return None

    def _send_forbidden(self, message: str) -> None:
        logger.warning(
            "Request ditolak (Host/Origin bukan loopback, server tanpa API key) dari %s: %s %s",
            self.address_string(), self.command, urllib.parse.urlsplit(self.path).path[:120],
        )
        self._send_json(403, _error_body(message, "forbidden"))

    def _send_too_large(self, length: int) -> None:
        limit = self.server.max_request_bytes
        self._send_json(
            413,
            _error_body(
                f"Request terlalu besar: {length} byte (maksimal {limit} byte = MAX_REQUEST_MB {limit / 1e6:g}). "
                "Kurangi suara inline atau pecah naskah.",
                "payload_too_large",
            ),
        )

    def _send_not_found(self) -> None:
        self._send_json(
            404,
            _error_body(
                "Route tidak ditemukan. Route: POST /run, POST /runsync, GET /status/<id>, POST /cancel/<id>, "
                "GET /health, GET /jobs, GET /result/<id>.mp3 (juga di bawah /v2/<endpoint_id>/).",
                "not_found",
            ),
        )

    def _send_job_not_found(self, job_id: str) -> None:
        self._send_json(404, _error_body(f"Job {job_id} tidak ditemukan (salah ID atau sudah kedaluwarsa).", "not_found"))

    def _read_body(self) -> bytes | None:
        """Body request (dibatasi MAX_REQUEST_MB). None = respons error sudah dikirim."""
        if self._chunked:
            self._send_json(411, _error_body("Transfer-Encoding chunked tidak didukung; kirim header Content-Length.",
                                             "length_required"))
            return None
        length = self._body_remaining
        if length is None:
            self._send_json(400, _error_body("Header Content-Length tidak valid.", "invalid_input"))
            return None
        if length > self.server.max_request_bytes:
            self._send_too_large(length)
            return None
        data = self.rfile.read(length) if length else b""
        self._body_remaining = 0
        if len(data) != length:
            raise ConnectionError(f"body request terpotong ({len(data)}/{length} byte)")
        return data

    def _read_json_body(self) -> dict[str, Any] | None:
        body = self._read_body()
        if body is None:
            return None
        payload: Any = {}
        if body.strip():
            try:
                payload = json.loads(
                    body.decode("utf-8-sig"), parse_constant=_reject_json_constant, parse_float=_finite_json_float
                )
            except (UnicodeDecodeError, ValueError, RecursionError):
                self._send_json(400, _error_body('Body request harus JSON (UTF-8) yang valid, mis. {"input": {...}}.',
                                                 "invalid_input"))
                return None
        if not isinstance(payload, dict):
            self._send_json(400, _error_body('Body request harus objek JSON {"input": {...}}.', "invalid_input"))
            return None
        return payload

    # -- routing -------------------------------------------------------------

    def _authorized(self) -> bool:
        key = self.server.api_key
        if not key:
            return True
        scheme, _, token = (self.headers.get("Authorization") or "").strip().partition(" ")
        if scheme.lower() != "bearer":
            token = ""
        return hmac.compare_digest(token.strip().encode("utf-8"), key.encode("utf-8"))

    def _dispatch(self) -> None:
        self.close_connection = True
        self._prepare_body_state()
        try:
            self._route()
        except (ConnectionError, TimeoutError) as exc:
            logger.debug("Koneksi %s terputus: %s", self.address_string(), exc)
        except Exception:  # noqa: BLE001
            logger.exception(
                "Kesalahan internal saat menangani %s %s.", self.command, urllib.parse.urlsplit(self.path).path[:120]
            )
            if not self._sent:
                with contextlib.suppress(OSError):
                    self._send_json(500, _error_body("Kesalahan internal server; lihat log server.", "internal_error"))

    def _route(self) -> None:
        split = urllib.parse.urlsplit(self.path)
        if not self._authorized():
            self._send_unauthorized()
            return
        problem = self._browser_request_problem()
        if problem is not None:
            self._send_forbidden(problem)
            return
        path = split.path
        if path.startswith("/v2/"):
            prefix = _V2_RE.fullmatch(path)
            if prefix is None or not valid_job_id(urllib.parse.unquote(prefix.group(1))):
                self._send_not_found()
                return
            path = prefix.group(2)
        if len(path) > 1 and path.endswith("/"):
            path = path[:-1]
        for name, pattern, methods in _ROUTES:
            match = pattern.fullmatch(path)
            if match is not None:
                break
        else:
            self._send_not_found()
            return
        method = "GET" if self.command == "HEAD" else self.command
        if method not in methods:
            allow = ", ".join(methods + (("HEAD",) if "GET" in methods else ()))
            self._send_json(
                405,
                _error_body(f"Metode {self.command} tidak didukung untuk route ini (pakai {allow}).",
                            "method_not_allowed"),
                headers={"Allow": allow},
            )
            return
        query = urllib.parse.parse_qs(split.query, keep_blank_values=True)
        args = [urllib.parse.unquote(group) for group in match.groups()]
        getattr(self, f"_route_{name}")(args, query)

    def _valid_id(self, value: str) -> str | None:
        if valid_job_id(value):
            return value
        self._send_json(
            400, _error_body("ID job tidak valid: hanya huruf, angka, '_' dan '-' (maks. 64 karakter).", "invalid_input")
        )
        return None

    def _route_run(self, args: list[str], query: dict[str, list[str]]) -> None:
        self._submit(sync=False, query=query)

    def _route_runsync(self, args: list[str], query: dict[str, list[str]]) -> None:
        self._submit(sync=True, query=query)

    def _submit(self, *, sync: bool, query: dict[str, list[str]]) -> None:
        payload = self._read_json_body()
        if payload is None:
            return
        manager = self.server.manager
        try:
            accepted = manager.submit(payload.get("input"))
        except pipeline.InputError as exc:
            self._send_json(400, _error_body(str(exc), "invalid_input"))
            return
        except QueueFullError as exc:
            self._send_json(429, _error_body(str(exc), "queue_full"), headers={"Retry-After": "60"})
            return
        except ShuttingDownError as exc:
            self._send_json(503, _error_body(str(exc), "shutting_down"), headers={"Retry-After": "30"})
            return
        except EngineUnavailableError as exc:
            retry = exc.retry_after_sec
            retry_after = str(max(1, int(math.ceil(retry)))) if retry is not None else "60"
            self._send_json(503, _error_body(str(exc), "tts_engine_error"), headers={"Retry-After": retry_after})
            return
        except StorageError as exc:
            logger.error("%s", exc)
            self._send_json(500, _error_body(str(exc), "internal_error"))
            return
        if not sync:
            self._send_json(200, accepted)
            return
        wait_ms = _query_int(query, "wait", RUNSYNC_DEFAULT_WAIT_MS, 0, RUNSYNC_MAX_WAIT_MS)
        manager.wait_for(accepted["id"], wait_ms / 1000.0)
        if not self._send_status(accepted["id"], _audio_flag(query)):
            self._send_json(200, accepted)

    def _route_status(self, args: list[str], query: dict[str, list[str]]) -> None:
        job_id = self._valid_id(args[0])
        if job_id is None:
            return
        # ?wait=<ms>: long-poll, tunggu maks. min(wait, 300000) ms sampai job selesai (dipakai --mode runsync).
        wait_ms = _query_int(query, "wait", 0, 0, RUNSYNC_MAX_WAIT_MS)
        if wait_ms > 0:
            self.server.manager.wait_for(job_id, wait_ms / 1000.0)
        if not self._send_status(job_id, _audio_flag(query)):
            self._send_job_not_found(job_id)

    def _route_cancel(self, args: list[str], query: dict[str, list[str]]) -> None:
        if self._read_body() is None:
            return
        job_id = self._valid_id(args[0])
        if job_id is None:
            return
        result = self.server.manager.cancel(job_id)
        if result is None:
            self._send_job_not_found(job_id)
            return
        self._send_json(200, result)

    def _route_health(self, args: list[str], query: dict[str, list[str]]) -> None:
        self._send_json(200, self.server.manager.health())

    def _route_jobs(self, args: list[str], query: dict[str, list[str]]) -> None:
        limit = _query_int(query, "limit", JOBS_LIMIT_DEFAULT, 1, JOBS_LIMIT_MAX)
        jobs = self.server.manager.list_jobs(limit)
        self._send_json(200, {"jobs": jobs, "count": len(jobs), "limit": limit})

    def _route_result(self, args: list[str], query: dict[str, list[str]]) -> None:
        name = args[0]
        if not name.endswith(".mp3"):
            self._send_not_found()
            return
        job_id = self._valid_id(name[: -len(".mp3")])
        if job_id is None:
            return
        manager = self.server.manager
        record = manager.get_record(job_id)
        if record is None:
            self._send_job_not_found(job_id)
            return
        if record["status"] != "COMPLETED" or not record.get("has_audio"):
            if record["status"] in ("IN_QUEUE", "IN_PROGRESS"):
                message = f"Job {job_id} belum selesai (status {record['status']})."
            else:
                message = f"Job {job_id} tidak punya audio (status {record['status']}, aksi {record['action']})."
            self._send_json(409, _error_body(message, "not_completed"))
            return
        try:
            fh = open(manager.audio_path(job_id), "rb")  # noqa: SIM115 - ditutup oleh with di bawah
        except FileNotFoundError:
            self._send_json(
                404, _error_body(f"File MP3 job {job_id} tidak ditemukan di server (mungkin sudah dihapus).", "not_found")
            )
            return
        with fh:
            size = os.fstat(fh.fileno()).st_size
            filename = _safe_filename(str(record.get("output_name") or job_id)) + ".mp3"
            self._start_response(200, "audio/mpeg", size, {"Content-Disposition": f'attachment; filename="{filename}"'})
            if self.command != "HEAD":
                remaining = size
                while remaining > 0:
                    chunk = fh.read(min(_IO_CHUNK, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        self._finish_response()


class TTSHTTPServer(ThreadingHTTPServer):
    """``ThreadingHTTPServer`` yang membawa JobManager, API key, dan batas ukuran request."""

    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64

    def __init__(
        self,
        address: tuple[str, int],
        manager: JobManager,
        *,
        api_key: str | None = None,
        max_request_bytes: int = int(DEFAULT_MAX_REQUEST_MB * 1_000_000),
    ) -> None:
        self.manager = manager
        self.api_key = api_key or None
        self.max_request_bytes = int(max_request_bytes)
        super().__init__(address, TTSRequestHandler)

    def server_bind(self) -> None:
        # Tanpa socket.getfqdn() milik HTTPServer (bisa lambat karena reverse DNS).
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name, self.server_port = str(host), int(port)

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError)):
            logger.debug("Koneksi %s terputus: %s", client_address, exc)
            return
        logger.exception("Kesalahan saat melayani %s.", client_address)


class TTSHTTPServerV6(TTSHTTPServer):
    address_family = socket.AF_INET6


def make_http_server(
    host: str,
    port: int,
    manager: JobManager,
    *,
    api_key: str | None = None,
    max_request_bytes: int = int(DEFAULT_MAX_REQUEST_MB * 1_000_000),
) -> TTSHTTPServer:
    """Buat & bind server HTTP (IPv6 bila host berisi ':'). OSError bila port tidak bisa dibuka."""
    bind_host = (host or "").strip().strip("[]")
    server_cls = TTSHTTPServerV6 if ":" in bind_host else TTSHTTPServer
    return server_cls((bind_host, int(port)), manager, api_key=api_key, max_request_bytes=max_request_bytes)


class ServerApp:
    """Gabungan JobManager + server HTTP (dipakai ``main()`` dan pengujian)."""

    def __init__(self, config: ServerConfig, *, jobs_dir: str | Path | None = None) -> None:
        self.config = config
        self.manager = JobManager(
            jobs_dir if jobs_dir is not None else tts_engine.STORAGE.jobs_dir,
            max_queue=config.max_queue,
            result_ttl_sec=config.result_ttl_sec,
            cleanup_interval_sec=config.cleanup_interval_sec,
        )
        self.httpd: TTSHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self, *, poll_interval: float = 0.5) -> None:
        """Pulihkan job dari disk, buka port, jalankan worker (memuat model) dan thread HTTP.

        ``StorageError`` (folder job tidak bisa dipakai / dikunci server lain) atau ``OSError`` (port).
        """
        try:
            self.manager.recover()
            self.httpd = make_http_server(
                self.config.host, self.config.port, self.manager,
                api_key=self.config.api_key, max_request_bytes=self.config.max_request_bytes,
            )
        except BaseException:
            self.manager.close()
            raise
        self.manager.start()
        self._thread = threading.Thread(
            target=self.httpd.serve_forever, kwargs={"poll_interval": poll_interval}, name="tts-http", daemon=True
        )
        self._thread.start()

    @property
    def address(self) -> tuple[str, int]:
        if self.httpd is None:
            raise RuntimeError("server belum dijalankan")
        host, port = self.httpd.server_address[:2]
        return str(host), int(port)

    @property
    def url(self) -> str:
        host, port = self.address
        if ":" in host:
            host = f"[{host}]"
        return f"http://{host}:{port}"

    def stop(self, timeout: float | None = None) -> bool:
        """Berhenti menerima job, tutup port, hentikan job berjalan di batas chunk, tunggu worker. True = worker
        berhenti."""
        self.manager.begin_shutdown()
        if self.httpd is not None:
            if self._thread is not None and self._thread.is_alive():
                self.httpd.shutdown()
            self.httpd.server_close()
        if self._thread is not None:
            self._thread.join(5.0)
        return self.manager.stop(timeout)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_EPILOG = """\
Route (juga tersedia di bawah /v2/<endpoint_id>/):
  POST /run  POST /runsync?wait=MS  GET /status/<id>[?audio=0][&wait=MS]  POST /cancel/<id>
  GET /health  GET /jobs?limit=N  GET /result/<id>.mp3

Env: TTS_HOST, TTS_PORT, TTS_API_KEY (wajib bila host bukan loopback), MAX_QUEUE (20),
RESULT_TTL_HOURS (72), MAX_REQUEST_MB (64), LOG_LEVEL, DATA_DIR, TTS_ENGINE, TORCH_NUM_THREADS, ...

Contoh: python server.py                       (127.0.0.1:8000, akses lewat SSH tunnel)
        python server.py --host 0.0.0.0        (butuh TTS_API_KEY)
"""


def _port_arg(value: str) -> int:
    try:
        port = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"port tidak valid: {value!r}") from None
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError(f"port harus 0-65535 (didapat {port})")
    return port


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="server.py",
        description="Server HTTP job TTS versi CPU: satu worker, antrean FIFO, API mirip RunPod Serverless.",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,  # --env-file juga dibaca sebelum import (lihat _preload_env); tanpa singkatan
    )
    parser.add_argument(
        "--host", help="Alamat bind (default env TTS_HOST atau 127.0.0.1). Selain loopback WAJIB mengisi TTS_API_KEY."
    )
    parser.add_argument("--port", type=_port_arg, help="Port (default env TTS_PORT atau 8000; 0 = port acak).")
    parser.add_argument(
        "--env-file", metavar="PATH",
        help="File .env (default: .env di folder server.py). Env yang sudah ada tidak ditimpa.",
    )
    return parser


def _install_signal_handlers(stop_event: threading.Event) -> dict[int, Any]:
    previous: dict[int, Any] = {}

    def handle(signum: int, frame: Any) -> None:
        name = signal.Signals(signum).name
        if stop_event.is_set():
            logger.warning("Sinyal %s kedua: keluar paksa tanpa menunggu worker.", name)
            os._exit(128 + signum)
        logger.info("Sinyal %s diterima.", name)
        stop_event.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            previous[sig] = signal.signal(sig, handle)
        except (ValueError, OSError):  # bukan main thread / platform tidak mendukung
            pass
    return previous


def _restore_signal_handlers(previous: dict[int, Any]) -> None:
    for sig, handler in previous.items():
        with contextlib.suppress(ValueError, OSError, TypeError):
            signal.signal(sig, handler)


def main(argv: list[str] | None = None) -> int:
    """Entry point CLI. Exit code: 0 berhenti normal, 1 gagal start, 2 konfigurasi salah."""
    args = build_arg_parser().parse_args(argv)
    env_path = Path(args.env_file).expanduser() if args.env_file else DEFAULT_ENV_FILE
    env_error: str | None = None
    env_used = False
    if _env_file_usable(env_path):
        try:
            apply_env(load_env_file(env_path))
            env_used = True
        except OSError as exc:
            env_error = f"Tidak bisa membaca file env {env_path}: {exc}"
    elif args.env_file:
        env_error = f"File env tidak ditemukan (atau berupa folder): {env_path}"
    pipeline.setup_logging()
    if env_error:
        logger.error("%s", env_error)
        return 2
    if env_used:
        logger.info("Memakai file env %s (env yang sudah ada tidak ditimpa).", env_path)
    storage = tts_engine.reload_storage()
    try:
        config = ServerConfig.from_env(host=args.host, port=args.port)
    except ConfigError as exc:
        logger.error("%s", exc)
        return 2
    problem = bind_security_error(config.host, config.api_key)
    if problem:
        logger.error("%s", problem)
        return 2
    if config.api_key and len(config.api_key) < 16 and not is_loopback_host(config.host):
        logger.warning("TTS_API_KEY hanya %d karakter; untuk server publik pakai minimal 32 karakter acak.",
                       len(config.api_key))
    app = ServerApp(config, jobs_dir=storage.jobs_dir)
    try:
        app.start()
    except (OSError, StorageError) as exc:
        logger.error("Server gagal start di %s:%s: %s", config.host or "*", config.port, exc)
        return 1
    stop_event = threading.Event()
    previous = _install_signal_handlers(stop_event)
    logger.info(
        "Server TTS CPU siap di %s | auth %s | DATA_DIR %s | antrean maks. %d | hasil disimpan %.1f jam. "
        "Model dimuat di latar belakang (di CPU bisa beberapa menit).",
        app.url, "aktif (Bearer)" if config.api_key else "mati (hanya loopback)", storage.data_dir,
        config.max_queue, config.result_ttl_sec / 3600.0,
    )
    if tts_engine.low_memory_enabled():
        logger.info(
            "Mode hemat RAM aktif (LOW_MEMORY=1): bobot %s int8, cache KV %s, potongan teks default %d karakter.",
            tts_engine.low_memory_scope(), tts_engine.kv_max_length(True), pipeline.default_max_chars_per_chunk(),
        )
    try:
        while not stop_event.wait(1.0):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        logger.info(
            "Menghentikan server: job baru ditolak, job yang berjalan berhenti di batas chunk berikutnya (bila semua "
            "chunk sudah selesai, hasilnya tetap disimpan), antrean disimpan untuk start berikutnya (Ctrl+C lagi = "
            "keluar paksa)."
        )
        app.stop()
        _restore_signal_handlers(previous)
    logger.info("Server berhenti.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
