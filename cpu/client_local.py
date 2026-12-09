#!/usr/bin/env python3
"""Client lokal untuk server TTS marclabs-tts versi CPU (server.py), untuk Windows/Linux/macOS, Python 3.10+.

HANYA memakai standard library: tidak perlu `pip install` apa pun.

server.py di VPS biasanya hanya mendengarkan di 127.0.0.1. Dari laptop, buka tunnel SSH dulu dan biarkan
jendelanya terbuka selama memakai client:
    ssh -N -L 8000:127.0.0.1:8000 user@ip-vps

Contoh (PowerShell, dari folder cpu/):
    python client_local.py naskah.txt                       # kirim, tunggu, simpan naskah.mp3
    python client_local.py ep01.txt ep02.txt ep03.txt       # batch: masuk antrean, diproses satu per satu
    python client_local.py ep01.txt ep02.txt --detach       # kirim saja lalu keluar (laptop boleh dimatikan)
    python client_local.py --fetch cpu-1a2b... cpu-3c4d...  # tunggu job yang sudah dikirim, lalu simpan MP3-nya
    python client_local.py --jobs                           # daftar job terbaru di server
    python client_local.py --cancel cpu-1a2b...             # batalkan job di server
    python client_local.py naskah.txt --timesteps 8         # lebih cepat di CPU, kualitas sedikit turun
    python client_local.py naskah.txt --preview             # cek tag & normalisasi secara lokal (tanpa server)
    python client_local.py --action warmup                  # muat model di server (di CPU bisa beberapa menit)
    python client_local.py --action list_voices             # cek suara referensi di server
    python client_local.py --server-health                  # status model, antrean, dan worker server

Ctrl+C saat menunggu membatalkan job yang belum selesai di server. Ctrl+C saat --fetch hanya berhenti
menunggu (job di server tetap diproses dan bisa diambil lagi dengan --fetch).

Konfigurasi dibaca dari file .env (lihat .env.example): TTS_SERVER_URL (default http://127.0.0.1:8000) dan
TTS_API_KEY (wajib bila server memakai TTS_API_KEY).
"""

from __future__ import annotations

import argparse
import base64
import datetime
import http.client
import ipaddress
import json
import math
import os
import re
import socket
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

DEFAULT_SERVER_URL = "http://127.0.0.1:8000"
USER_AGENT = "marclabs-tts-cpu-client/1.0"
TERMINAL_STATUSES = ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT")
# server.py menolak body > MAX_REQUEST_MB (default 64); client menolak lebih awal di 60 MB (desimal).
REQUEST_PAYLOAD_LIMIT = 60_000_000
# server.py membatasi /runsync?wait= ke 300000 ms.
RUNSYNC_MAX_WAIT_SEC = 300
DEFAULT_POLL_INTERVAL = 10.0
DEFAULT_TIMEOUT = 8 * 3600.0  # per job, dihitung sejak job mulai diproses (IN_PROGRESS)
# Status tidak bisa dicek selama ini (atau --timeout bila lebih kecil) -> berhenti menunggu TANPA membatalkan.
UNREACHABLE_GIVE_UP_SEC = 1800.0
DEFAULT_JOBS_LIMIT = 20
INLINE_AUDIO_EXTS = (".wav", ".flac", ".ogg", ".mp3")
JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
SSH_TUNNEL_HINT = "ssh -N -L 8000:127.0.0.1:8000 user@ip-vps"
ENGINE_STATE_TEXT = {
    "not_loaded": "belum dimuat",
    "loading": "sedang dimuat",
    "ready": "siap",
    "error": "GAGAL dimuat",
}

# Dibaca saat dipanggil (bukan saat fungsi didefinisikan) agar bisa di-patch di pengujian.
_sleep: Callable[[float], None] = time.sleep
_clock: Callable[[], float] = time.monotonic


class UsageError(Exception):
    """Kesalahan pemakaian/argumen (exit code 2)."""


class ServerError(RuntimeError):
    """Kegagalan HTTP/koneksi ke server TTS."""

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


def _short(text: Any, limit: int = 400) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _fmt_num(value: Any, digits: int = 1) -> str:
    number = _as_number(value)
    return f"{number:.{digits}f}" if number is not None else "?"


def fmt_duration(seconds: Any) -> str:
    """Durasi ringkas: 45s, 12m03s, 1j05m (j = jam). Nilai bukan angka -> '?'."""
    number = _as_number(seconds)
    if number is None:
        return "?"
    total = int(round(max(0.0, number)))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}j{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def format_progress(done: int, total: int, elapsed_sec: Any = None, eta_sec: Any = None) -> str:
    """Baris progres, mis. 'chunk 3/40 (8%) | berjalan 2m10s | sisa ~25m03s'.

    Bila ``eta_sec`` kosong, sisa waktu diperkirakan dari ``elapsed_sec`` (rata-rata per chunk).
    """
    percent = f" ({100.0 * done / total:.0f}%)" if total else ""
    parts = [f"chunk {done}/{total}{percent}"]
    elapsed = _as_number(elapsed_sec)
    eta = _as_number(eta_sec)
    if elapsed is not None:
        parts.append(f"berjalan {fmt_duration(elapsed)}")
    if total and done >= total:
        return " | ".join(parts)
    if eta is None and elapsed is not None and done > 0:
        eta = elapsed / done * (total - done)
    parts.append(f"sisa ~{fmt_duration(eta)}" if eta is not None else "sisa: menghitung...")
    return " | ".join(parts)


def _display_id(job_id: str) -> str:
    return job_id if len(job_id) <= 12 else job_id[:12]


def _short_tag(job_id: Any) -> str:
    """Penanda pendek dari id job untuk nama file cadangan (tanpa prefiks 'cpu-')."""
    text = str(job_id or "")
    if text.startswith("cpu-"):
        text = text[4:]
    return re.sub(r"[^A-Za-z0-9_-]", "", text)[:8] or "hasil"


def _safe_stem(name: Any) -> str:
    if not isinstance(name, str):
        return ""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip("-._")[:120]


def _quote_arg(text: str) -> str:
    if not text or re.search(r"[\s\"'&|<>^()$`;]", text):
        return '"' + text.replace('"', '\\"') + '"'
    return text


def insecure_url_warning(url: str) -> str | None:
    """Peringatan bila TTS_SERVER_URL memakai http:// ke host selain localhost (tanpa enkripsi)."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "http":
        return None
    host = (parsed.hostname or "").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return None
    try:
        if ipaddress.ip_address(host).is_loopback:
            return None
    except ValueError:
        pass
    return (
        f"TTS_SERVER_URL memakai http:// ke {host} (bukan localhost): naskah dan TTS_API_KEY dikirim tanpa enkripsi. "
        f"Disarankan lewat tunnel SSH ({SSH_TUNNEL_HINT}) dengan TTS_SERVER_URL={DEFAULT_SERVER_URL}."
    )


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


_ENV_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def parse_env_text(text: str) -> dict[str, str]:
    """Parse isi .env: ``KEY=VALUE``, komentar ``#``, prefiks ``export``, kutip '...' atau "...".

    Aturannya SAMA dengan ``parse_env_text`` di server.py (dan parser di setup_vps.sh), jadi server, tts_cli.py,
    dan client membaca .env yang sama dengan hasil yang sama: komentar setelah spasi/tab + '#' dibuang, prefiks
    ``export`` boleh diikuti spasi atau tab, dan nama variabel yang tidak valid dilewati.
    """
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
    """Baca & parse file .env (lihat ``parse_env_text``). File tidak ada -> {}."""
    file_path = Path(path)
    if not file_path.is_file():
        return {}
    try:
        content = decode_text_bytes(file_path.read_bytes(), file_path.name)
    except OSError as exc:
        raise UsageError(f"Tidak bisa membaca {file_path}: {exc}") from exc
    return parse_env_text(content)


def apply_env(values: dict[str, str]) -> None:
    """Masukkan nilai .env ke os.environ tanpa menimpa variabel yang sudah ada."""
    for key, value in values.items():
        os.environ.setdefault(key, value)


def load_env_files(env_file: str | None = None) -> Path | None:
    """Muat .env: ``env_file`` (wajib ada), atau .env di folder script ini, atau .env di folder kerja.

    Variabel yang sudah ada di environment tidak ditimpa. Return path yang dimuat (atau None).
    """
    if env_file:
        path = Path(env_file)
        if not path.is_file():
            raise UsageError(f"File env tidak ditemukan: {env_file}")
        apply_env(load_env_file(path))
        return path
    for candidate in (Path(__file__).resolve().parent / ".env", Path.cwd() / ".env"):
        if candidate.is_file():
            apply_env(load_env_file(candidate))
            return candidate
    return None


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


def preview_max_chars() -> int:
    """Panjang potongan default untuk ``--preview``, aturannya sama dengan server (pipeline):
    ``MAX_CHARS_PER_CHUNK`` (60-600) bila valid, selain itu 120 bila ``LOW_MEMORY`` aktif, selain itu 200.

    Dibaca dari env/.env client: di laptop, client dan server memakai .env yang sama. Untuk server lain yang memakai
    ``LOW_MEMORY=1``, isi baris yang sama di .env client atau pakai ``--option max_chars_per_chunk=120``.
    """
    low_memory = os.environ.get("LOW_MEMORY", "").strip().lower() in ("1", "true", "yes", "on", "y")
    fallback = 120 if low_memory else 200
    raw = os.environ.get("MAX_CHARS_PER_CHUNK", "").strip()
    try:
        value = float(raw)
    except ValueError:
        return fallback
    return int(value) if math.isfinite(value) and 60 <= int(value) <= 600 else fallback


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
# HTTP client server.py
# ---------------------------------------------------------------------------

_HTTP_HINTS = {
    401: " Periksa TTS_API_KEY (harus sama dengan TTS_API_KEY di server).",
    # server.py memakai 403 hanya untuk Host/Origin bukan loopback saat server berjalan tanpa TTS_API_KEY.
    403: (
        " Server tanpa TTS_API_KEY hanya menerima client di mesin itu (Host 127.0.0.1/localhost): pakai "
        "TTS_SERVER_URL=http://127.0.0.1:8000 (lewat SSH tunnel), atau isi TTS_API_KEY yang sama di server dan client."
    ),
    404: " Periksa TTS_SERVER_URL dan id job (hasil job dihapus server setelah RESULT_TTL_HOURS).",
    413: " Payload melebihi MAX_REQUEST_MB di server; perkecil naskah atau suara inline.",
    429: " Antrean server penuh (MAX_QUEUE); coba lagi setelah job lain selesai.",
}


def _error_detail(body: str) -> str:
    try:
        data = json.loads(body)
    except ValueError:
        return _short(body)
    if isinstance(data, dict) and data.get("error"):
        detail = str(data["error"])
        if data.get("error_type"):
            detail = f"[{data['error_type']}] {detail}"
        return _short(detail)
    return _short(body)


class ServerClient:
    """Client minimal HTTP job server marclabs-tts (server.py): /run, /runsync, /status, /cancel, /health, /jobs."""

    def __init__(
        self,
        base_url: str = DEFAULT_SERVER_URL,
        api_key: str = "",
        timeout: float = 60.0,
        max_retries: int = 6,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        raw = (base_url or "").strip()
        if raw and "://" not in raw:
            raw = "http://" + raw  # mis. TTS_SERVER_URL=127.0.0.1:8000
        base = raw.rstrip("/") or DEFAULT_SERVER_URL
        parsed = urllib.parse.urlsplit(base)
        try:
            parsed.port  # noqa: B018 - ValueError bila port tidak valid
        except ValueError as exc:
            raise UsageError(f"TTS_SERVER_URL tidak valid: {base_url!r} (contoh: {DEFAULT_SERVER_URL}).") from exc
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.query or parsed.fragment:
            raise UsageError(f"TTS_SERVER_URL tidak valid: {base_url!r} (contoh: {DEFAULT_SERVER_URL}).")
        self.base = base
        self.api_key = (api_key or "").strip()
        self.timeout = timeout
        self.max_retries = max(1, int(max_retries))
        self._sleep = sleep

    def _pause(self, seconds: float) -> None:
        (self._sleep or _sleep)(seconds)

    def _send(
        self,
        method: str,
        path: str,
        payload: dict | None = None,
        *,
        timeout: float | None = None,
        idempotent: bool = True,
        accept: str = "application/json",
        retries: int | None = None,
    ) -> bytes:
        url = self.base + path
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Accept": accept, "User-Agent": USER_AGENT}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if data is not None:
            headers["Content-Type"] = "application/json"
        delay = 1.0
        max_retries = self.max_retries if retries is None else max(1, int(retries))
        for attempt in range(1, max_retries + 1):
            request = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                    return response.read()
            except urllib.error.HTTPError as exc:
                try:
                    body = exc.read().decode("utf-8", errors="replace")
                except (OSError, http.client.HTTPException):
                    body = ""
                retryable = exc.code == 429 or (idempotent and exc.code >= 500)
                if retryable and attempt < max_retries:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    wait = float(retry_after) if retry_after and retry_after.isdigit() else delay
                    self._pause(min(wait, 60.0))
                    delay = min(delay * 2.0, 30.0)
                    continue
                hint = _HTTP_HINTS.get(exc.code, "")
                raise ServerError(
                    f"HTTP {exc.code} dari server ({method} {path}): {_error_detail(body)}{hint}", exc.code
                ) from exc
            except urllib.error.URLError as exc:
                reason = exc.reason
                timed_out = isinstance(reason, (TimeoutError, socket.timeout))
                before_send = isinstance(reason, (ConnectionRefusedError, socket.gaierror))
                if (idempotent or before_send) and attempt < max_retries:
                    self._pause(delay)
                    delay = min(delay * 2.0, 30.0)
                    continue
                if timed_out:
                    raise ServerError(f"Timeout ke server {self.base} ({method} {path}): {reason}") from exc
                raise ServerError(
                    f"Koneksi ke server {self.base} gagal ({method} {path}): {reason}. Pastikan server.py berjalan "
                    f"dan TTS_SERVER_URL benar; bila server di VPS, buka tunnel SSH: {SSH_TUNNEL_HINT}"
                ) from exc
            except (TimeoutError, socket.timeout, http.client.HTTPException, ssl.SSLError, OSError) as exc:
                # Timeout baca, koneksi putus, IncompleteRead (body besar), error TLS, dsb.
                if idempotent and attempt < max_retries:
                    self._pause(delay)
                    delay = min(delay * 2.0, 30.0)
                    continue
                raise ServerError(f"Timeout/putus koneksi ke server {self.base} ({method} {path}): {exc}") from exc
        raise ServerError(f"Gagal menghubungi server ({method} {path}).")  # pragma: no cover

    def _request(self, method: str, path: str, payload: dict | None = None, **kwargs: Any) -> dict:
        body = self._send(method, path, payload, **kwargs)
        if not body:
            return {}
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ServerError(f"Respons server bukan JSON ({method} {path}): {_short(body[:300])}") from exc
        return parsed if isinstance(parsed, dict) else {"data": parsed}

    def run(self, payload: dict) -> dict:
        return self._request("POST", "/run", payload, idempotent=False)

    def run_sync(self, payload: dict, wait_ms: int) -> dict:
        """POST /runsync (id job baru diketahui setelah respons; --mode runsync memakai run + status(wait_ms))."""
        wait_ms = max(1000, min(int(wait_ms), RUNSYNC_MAX_WAIT_SEC * 1000))
        return self._request(
            "POST", f"/runsync?wait={wait_ms}", payload, timeout=wait_ms / 1000.0 + 30.0, idempotent=False
        )

    def status(self, job_id: str, *, wait_ms: int = 0, retries: int | None = None) -> dict:
        """GET /status/<id>. ``wait_ms`` > 0: long-poll, server menunggu maks. sekian ms (maks. 300000) sampai
        job selesai. ``retries``: jumlah percobaan untuk panggilan ini (default ``max_retries``)."""
        path = f"/status/{urllib.parse.quote(job_id, safe='')}"
        if wait_ms > 0:
            wait_ms = min(int(wait_ms), RUNSYNC_MAX_WAIT_SEC * 1000)
            return self._request("GET", f"{path}?wait={wait_ms}", timeout=wait_ms / 1000.0 + 30.0, retries=retries)
        return self._request("GET", path, retries=retries)

    def cancel(self, job_id: str) -> dict:
        return self._request("POST", f"/cancel/{urllib.parse.quote(job_id, safe='')}", None)

    def health(self) -> dict:
        return self._request("GET", "/health")

    def jobs(self, limit: int = DEFAULT_JOBS_LIMIT) -> dict:
        return self._request("GET", f"/jobs?limit={int(limit)}")

    def download(self, url_path: str) -> bytes:
        """Unduh file hasil (mis. ``/result/<id>.mp3``) relatif terhadap TTS_SERVER_URL."""
        if not isinstance(url_path, str) or not url_path.startswith("/") or url_path.startswith("//"):
            raise ServerError(f"audio_url dari server tidak valid: {url_path!r}")
        return self._send("GET", url_path, accept="audio/mpeg", timeout=max(self.timeout, 300.0))


def client_from_env() -> ServerClient:
    """Buat client dari env TTS_SERVER_URL & TTS_API_KEY (+ peringatan bila http:// ke host non-lokal)."""
    client = ServerClient(
        os.environ.get("TTS_SERVER_URL", "").strip() or DEFAULT_SERVER_URL,
        os.environ.get("TTS_API_KEY", "").strip(),
    )
    warning = insecure_url_warning(client.base)
    if warning:
        print(f"PERINGATAN: {warning}", file=sys.stderr)
    return client


# ---------------------------------------------------------------------------
# Membangun input job & menyimpan hasil (dipakai juga oleh tts_cli.py)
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


def build_job_input(path: Path, args: argparse.Namespace) -> dict:
    """Bangun objek ``input`` untuk satu file naskah (.txt) atau segmen (.json).

    Prioritas opsi: env TTS_* < 'options' di file .json < flag CLI < --option KEY=VALUE.
    """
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

    if getattr(args, "emotion", None):
        options["default_emotion"] = args.emotion
    if getattr(args, "bitrate", None):
        options["mp3_bitrate"] = args.bitrate
    lufs_set, lufs_value = _parse_lufs(getattr(args, "lufs", None))
    if lufs_set:
        options["target_lufs"] = lufs_value
    if getattr(args, "crossfade_ms", None) is not None:
        options["crossfade_ms"] = args.crossfade_ms
    if getattr(args, "seed", None) is not None:
        options["seed"] = args.seed
    if getattr(args, "timesteps", None) is not None:
        options["inference_timesteps"] = args.timesteps
    if getattr(args, "lexicon", None):
        lexicon_path = Path(args.lexicon)
        try:
            lexicon = json.loads(read_text_file(lexicon_path))
        except (OSError, json.JSONDecodeError) as exc:
            raise UsageError(f"Leksikon {lexicon_path} tidak valid: {exc}") from exc
        if not isinstance(lexicon, dict):
            raise UsageError(f"Leksikon {lexicon_path} harus objek JSON {{\"kata\": \"pelafalan\"}}.")
        existing = options.get("lexicon")
        options["lexicon"] = {**(existing if isinstance(existing, dict) else {}), **lexicon}
    for item in getattr(args, "option", None) or []:
        if "=" not in item:
            raise UsageError(f"--option harus berformat KEY=VALUE, bukan {item!r}.")
        key, raw = item.split("=", 1)
        options[key.strip()] = _parse_json_value(raw.strip())
    job_input["options"] = options

    inline_folder = getattr(args, "inline_voices", None)
    if inline_folder:
        job_input["voices_inline"] = {
            **(job_input.get("voices_inline") or {}),
            **load_inline_voices(Path(inline_folder)),
        }
    return job_input


def default_output_path(input_path: Path, args: argparse.Namespace) -> Path:
    if getattr(args, "output", None):
        return Path(args.output)
    out_dir = getattr(args, "out_dir", None) or os.environ.get("TTS_OUTPUT_DIR", "").strip()
    folder = Path(out_dir) if out_dir else input_path.parent
    return folder / f"{input_path.stem}.mp3"


def plan_outputs(paths: list[Path], args: argparse.Namespace) -> list[tuple[Path, Path]]:
    """Pasangan (file input, file .mp3 tujuan). UsageError bila dua input akan menulis file yang sama."""
    planned: list[tuple[Path, Path]] = []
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
        planned.append((path, out_path))
    return planned


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Tulis ke ``<nama>.part`` lalu ganti nama (file tujuan tidak pernah setengah jadi)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _meta_path(out_path: Path) -> Path:
    return out_path.with_name(out_path.stem + ".meta.json")


def save_audio(data: bytes, meta: dict | None, out_path: Path, save_meta: bool) -> Path:
    """Simpan MP3 secara atomic; opsional metadata ``<nama>.meta.json``. OSError diteruskan."""
    write_bytes_atomic(out_path, data)
    if save_meta and meta is not None:
        write_bytes_atomic(_meta_path(out_path), json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8"))
    return out_path


def save_output(output: dict, out_path: Path, save_meta: bool) -> Path:
    """Decode ``audio_base64`` -> file .mp3 (atomic); opsional simpan metadata <nama>.meta.json."""
    data = base64.b64decode(output["audio_base64"], validate=False)
    meta = {key: value for key, value in output.items() if key != "audio_base64"}
    return save_audio(data, meta, out_path, save_meta)


def save_with_fallback(
    data: bytes,
    meta: dict | None,
    out_path: Path,
    save_meta: bool,
    *,
    fallback_tag: str,
    name: str,
) -> Path | None:
    """Simpan MP3; bila gagal (mis. file lama sedang dibuka editor video di Windows) pakai nama cadangan
    ``<stem>-<tag>.mp3``. Metadata yang gagal ditulis hanya diperingatkan. Return path atau None bila gagal.
    """
    target = out_path
    try:
        write_bytes_atomic(target, data)
    except OSError as exc:
        fallback = out_path.with_name(f"{out_path.stem}-{fallback_tag or 'hasil'}{out_path.suffix or '.mp3'}")
        print(f"[{name}] gagal menulis {out_path} ({exc}); mencoba {fallback.name}", file=sys.stderr)
        try:
            write_bytes_atomic(fallback, data)
        except OSError as exc2:
            print(f"[{name}] GAGAL menyimpan MP3: {exc2}", file=sys.stderr)
            return None
        target = fallback
    if save_meta and meta is not None:
        meta_path = _meta_path(target)
        try:
            write_bytes_atomic(meta_path, json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8"))
        except OSError as exc:
            print(f"[{name}] PERINGATAN: metadata gagal disimpan ke {meta_path}: {exc}", file=sys.stderr)
    return target


# ---------------------------------------------------------------------------
# Menjalankan job
# ---------------------------------------------------------------------------


def describe_error(status: dict) -> str:
    """Pesan error yang mudah dibaca dari respons /status (error bisa berupa string JSON)."""
    error = status.get("error")
    error_type = status.get("error_type")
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
            error_type = output["error_type"]
    if error_type:
        message = f"[{error_type}] {message}".rstrip()
    return message or f"status {status.get('status')}"


def _engine_state_name(value: Any) -> str | None:
    if isinstance(value, dict):
        value = value.get("state")
    return value.strip() if isinstance(value, str) and value.strip() else None


def _progress_line(output: dict) -> str | None:
    stage = output.get("stage")
    if stage == "loading":
        return "memuat model di server (di CPU bisa beberapa menit)..."
    if stage == "encode":
        return "normalisasi loudness & encode MP3..."
    done, total = output.get("done"), output.get("total")
    if isinstance(done, int) and isinstance(total, int) and total > 0:
        return format_progress(done, total, output.get("elapsed_sec"), output.get("eta_sec"))
    return None


def _job_output_path(job: dict, output: dict, args: argparse.Namespace) -> Path:
    """File tujuan: dari rencana (mode kirim) atau, untuk --fetch, dari ``output_name`` server."""
    if job.get("out") is not None:
        return Path(job["out"])
    stem = _safe_stem(output.get("output_name")) or _short_tag(job.get("id"))
    out_dir = getattr(args, "out_dir", None) or os.environ.get("TTS_OUTPUT_DIR", "").strip()
    folder = Path(out_dir) if out_dir else Path.cwd()
    path = folder / f"{stem}.mp3"
    claimed = job.get("claimed")
    if isinstance(claimed, set):
        key = os.path.normcase(str(path.resolve()))
        if key in claimed:
            path = folder / f"{stem}-{_short_tag(job.get('id'))}.mp3"
            key = os.path.normcase(str(path.resolve()))
        claimed.add(key)
    return path


def _audio_bytes(output: dict, client: ServerClient | None) -> bytes:
    if output.get("audio_base64"):
        return base64.b64decode(output["audio_base64"], validate=False)
    if client is None:
        raise ServerError("Hasil tanpa audio_base64 dan client tidak tersedia untuk mengunduh audio_url.")
    return client.download(output.get("audio_url"))


def _report_completed(job: dict, status: dict, args: argparse.Namespace, client: ServerClient | None = None) -> bool:
    output = status.get("output")
    name = job["name"]
    if isinstance(output, dict) and (output.get("audio_base64") or output.get("audio_url")):
        try:
            data = _audio_bytes(output, client)
        except (ServerError, ValueError) as exc:
            print(f"[{name}] GAGAL mengambil audio: {exc}", file=sys.stderr)
            return False
        meta = {key: value for key, value in output.items() if key != "audio_base64"}
        out_path = _job_output_path(job, output, args)
        saved = save_with_fallback(
            data, meta, out_path, bool(getattr(args, "save_meta", False)),
            fallback_tag=_short_tag(job.get("id")), name=name,
        )
        if saved is None:
            return False
        stats = output.get("stats") or {}
        engine = output.get("engine") or {}
        worker = output.get("worker")
        size_mb = (_as_number(output.get("size_bytes")) or len(data)) / 1_000_000
        execution_sec = (_as_number(status.get("executionTime")) or 0.0) / 1000.0
        delay_sec = (_as_number(status.get("delayTime")) or 0.0) / 1000.0
        duration_sec = _as_number(output.get("duration_sec"))
        # RTF = waktu proses / durasi audio (definisi sama dengan tts_cli.py).
        if execution_sec > 0 and duration_sec:
            rtf = f"{execution_sec / duration_sec:.2f}"
        else:
            rtf = str(stats.get("rtf", "?"))
        print(f"[{name}] SELESAI -> {saved}")
        print(
            f"   durasi {_fmt_num(duration_sec)} s | {output.get('bitrate')} | {size_mb:.2f} MB | "
            f"{stats.get('chunks', '?')} chunk | RTF {rtf}"
        )
        details = [f"proses {fmt_duration(execution_sec)}", f"antre {fmt_duration(delay_sec)}"]
        if _as_number(engine.get("peak_ram_mb")) is not None:
            details.append(f"puncak RAM {engine['peak_ram_mb']:.0f} MB")
        if engine.get("threads"):
            details.append(f"{engine['threads']} thread")
        if engine.get("dtype"):
            details.append(str(engine["dtype"]))
        print("   " + " | ".join(details))
        if isinstance(worker, dict) and worker.get("cold_start") and engine.get("load_sec") is not None:
            print(f"   job pertama sejak server dimulai (model dimuat {engine['load_sec']} s)")
        for warning in output.get("warnings") or []:
            print(f"   ! {warning}")
        return True
    if isinstance(output, dict) and output.get("error"):
        print(f"[{name}] GAGAL: {describe_error(status)}", file=sys.stderr)
        return False
    print(f"[{name}] SELESAI:")
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return True


def _handle_status(
    job: dict, status: dict, args: argparse.Namespace, client: ServerClient | None = None
) -> None:
    state = str(status.get("status") or "UNKNOWN").upper()
    name = job["name"]
    if state != job.get("last_status"):
        job["last_status"] = state
        extra = ""
        delay = _as_number(status.get("delayTime"))
        # Lama antre ditampilkan sekali: saat mulai diproses (atau saat selesai bila IN_PROGRESS terlewat).
        show_delay = state == "IN_PROGRESS" or (state in TERMINAL_STATUSES and not job.get("seen_progress"))
        if delay is not None and show_delay:
            extra = f" (antre {fmt_duration(delay / 1000.0)})"
        if state == "IN_PROGRESS":
            job["seen_progress"] = True
        print(f"[{name}] {state}{extra}", flush=True)
    if state == "IN_QUEUE":
        position = status.get("queuePosition")
        engine_state = _engine_state_name(status.get("engine_state"))
        key = (position, engine_state)
        if key != job.get("last_queue") and (position is not None or engine_state):
            job["last_queue"] = key
            parts = []
            if position is not None:
                parts.append(f"posisi antrean {position}")
            if engine_state:
                parts.append(f"model {ENGINE_STATE_TEXT.get(engine_state, engine_state)}")
            print(f"[{name}]   {' | '.join(parts)}", flush=True)
        if engine_state == "error":
            # Job antre tidak akan jalan sebelum model berhasil dimuat ulang: berhenti menunggu tanpa membatalkan.
            error = status.get("engine_error")
            if not error and isinstance(status.get("engine_state"), dict):
                error = status["engine_state"].get("error")
            job["done"], job["ok"], job["engine_failed"] = True, False, True
            reason = _short(error or "lihat --server-health")
            print(
                f"[{name}] berhenti menunggu: model di server GAGAL dimuat ({reason}). Job {job.get('id')} TIDAK "
                "dibatalkan; tetap antre dan diproses setelah model berhasil dimuat (server mencoba lagi otomatis; "
                "setelah penyebabnya diperbaiki bisa dipercepat dengan --action warmup).",
                file=sys.stderr,
            )
            return
    output = status.get("output")
    if state == "IN_PROGRESS" and isinstance(output, dict):
        line = _progress_line(output)
        key = (output.get("stage"), output.get("done"), output.get("total"))
        if line and key != job.get("last_progress"):
            job["last_progress"] = key
            print(f"[{name}]   {line}", flush=True)
    if getattr(args, "verbose", False):
        shown = {k: v for k, v in status.items() if k != "output"}
        print(f"   status: {json.dumps(shown, ensure_ascii=False)}")
    if state in TERMINAL_STATUSES:
        job["done"] = True
        if state == "COMPLETED":
            job["ok"] = _report_completed(job, status, args, client)
        else:
            job["ok"] = False
            print(f"[{name}] {state}: {describe_error(status)}", file=sys.stderr)


def cancel_pending(client: ServerClient, jobs: list[dict]) -> None:
    for job in jobs:
        if job.get("id") and not job.get("done"):
            try:
                client.cancel(job["id"])
                print(
                    f"[{job['name']}] dibatalkan (job {job['id']}) agar server tidak memproses job yang tidak ditunggu.",
                    file=sys.stderr,
                )
            except ServerError as exc:
                print(f"[{job['name']}] gagal membatalkan job {job['id']}: {exc}", file=sys.stderr)
            job["done"] = True


def fetch_command(jobs: list[dict], args: argparse.Namespace) -> str:
    """Perintah ``--fetch`` untuk mengambil hasil job nanti (folder/nama output ikut bila jelas)."""
    sent = [job for job in jobs if job.get("id")]
    parts = ["python", "client_local.py", "--fetch", *[str(job["id"]) for job in sent]]
    outs = [Path(job["out"]) for job in sent if job.get("out") is not None]
    if outs and len(outs) == len(sent):
        if getattr(args, "output", None) and len(sent) == 1:
            parts += ["-o", str(outs[0].resolve())]
        else:
            folders = {str(path.resolve().parent) for path in outs}
            if len(folders) == 1:
                folder = folders.pop()
                if os.path.normcase(folder) != os.path.normcase(str(Path.cwd().resolve())):
                    parts += ["--out-dir", folder]
    elif getattr(args, "out_dir", None):
        parts += ["--out-dir", str(Path(args.out_dir).resolve())]
    return " ".join(_quote_arg(part) for part in parts)


def _stop_on_timeout(client: ServerClient, job: dict, timeout: float, cancel: bool) -> None:
    limit = fmt_duration(timeout)
    if cancel:
        print(f"[{job['name']}] melebihi batas {limit} sejak mulai diproses; membatalkan.", file=sys.stderr)
        cancel_pending(client, [job])
        job["ok"] = False
        return
    print(
        f"[{job['name']}] melebihi batas {limit} sejak terlihat diproses; berhenti menunggu "
        f"(job {job['id']} TIDAK dibatalkan; batalkan dengan --cancel {job['id']}).",
        file=sys.stderr,
    )
    job["done"], job["ok"] = True, False


def poll_jobs(
    client: ServerClient,
    jobs: list[dict],
    args: argparse.Namespace,
    sleep: Callable[[float], None] | None = None,
    clock: Callable[[], float] | None = None,
    *,
    cancel_on_stop: bool = True,
) -> None:
    """Polling /status semua job sampai selesai (server memproses job FIFO, satu per satu).

    - ``args.timeout`` berlaku PER JOB, dihitung sejak job terlihat IN_PROGRESS. Job yang masih antre
      (IN_QUEUE) di belakang job panjang TIDAK pernah dibatalkan selama server masih menjawab.
    - Setiap cek status hanya SATU percobaan HTTP (loop polling inilah pengulangannya). Bila status sebuah job
      tidak bisa dicek terus-menerus selama min(timeout, 30 menit), dihitung sejak percobaan gagal pertama
      (server mati / tunnel SSH putus), client berhenti menunggu job itu TANPA membatalkannya (ambil nanti
      dengan --fetch). Koneksi gagal = server tidak terjangkau: job lain tidak dicek lagi di putaran itu.
    - Model di server gagal dimuat (IN_QUEUE + engine_state 'error'): berhenti menunggu TANPA membatalkan.
    - ``cancel_on_stop=True`` (kirim + tunggu): Ctrl+C dan batas waktu membatalkan job di server, lalu
      KeyboardInterrupt diteruskan. ``cancel_on_stop=False`` (--fetch): hanya berhenti menunggu.
    """
    sleep = sleep or _sleep
    clock = clock or _clock
    timeout = float(args.timeout)
    give_up = min(timeout, UNREACHABLE_GIVE_UP_SEC)
    try:
        while True:
            pending = [job for job in jobs if job.get("id") and not job.get("done")]
            if not pending:
                return
            unreachable_now: set[int] = set()
            given_up: list[dict] = []
            stalled: list[dict] = []
            server_down = False
            for job in pending:
                if not server_down:
                    try:
                        status = client.status(job["id"], retries=1)
                    except ServerError as exc:
                        if exc.status is not None and 400 <= exc.status < 500 and exc.status not in (408, 429):
                            print(f"[{job['name']}] gagal cek status: {exc}", file=sys.stderr)
                            job["done"], job["ok"] = True, False  # permanen (401 key salah, 404 job tidak ada, ...)
                            continue
                        if "unreachable_since" not in job:
                            print(
                                f"[{job['name']}] gagal cek status: {exc} (dicoba lagi setiap polling; berhenti "
                                f"menunggu setelah {fmt_duration(give_up)} tanpa kontak)",
                                file=sys.stderr,
                            )
                        server_down = exc.status is None  # koneksi gagal: job lain juga tidak bisa dicek sekarang
                    else:
                        job.pop("unreachable_since", None)
                        try:
                            _handle_status(job, status, args, client)
                        except Exception as exc:  # noqa: BLE001 - satu job bermasalah tidak menghentikan yang lain
                            print(f"[{job['name']}] gagal memproses hasil: {type(exc).__name__}: {exc}",
                                  file=sys.stderr)
                            job["done"], job["ok"] = True, False
                        if job.get("engine_failed"):
                            stalled.append(job)
                        continue
                # Status tidak bisa dicek (koneksi gagal / 5xx / 408 / 429): hitung sejak percobaan gagal pertama.
                unreachable_now.add(id(job))
                failed_at = clock()
                since = job.setdefault("unreachable_since", failed_at)
                if failed_at - since > give_up:
                    job["done"], job["ok"] = True, False
                    given_up.append(job)
            now = clock()
            for job in pending:
                if job.get("done") or id(job) in unreachable_now:
                    continue
                if job.get("last_status") == "IN_PROGRESS" and job.get("started_at") is None:
                    job["started_at"] = now
                started_at = job.get("started_at")
                if started_at is not None and now - started_at > timeout:
                    _stop_on_timeout(client, job, timeout, cancel_on_stop)
            if given_up:
                for job in given_up:
                    print(
                        f"[{job['name']}] server tidak bisa dihubungi selama {fmt_duration(give_up)}; berhenti "
                        f"menunggu (job {job['id']} TIDAK dibatalkan).",
                        file=sys.stderr,
                    )
                print(f"Ambil hasilnya nanti: {fetch_command(given_up, args)}", file=sys.stderr)
            if stalled:
                print(f"Ambil hasilnya nanti: {fetch_command(stalled, args)}", file=sys.stderr)
            if all(job.get("done") for job in jobs if job.get("id")):
                return
            sleep(float(args.poll_interval))
    except KeyboardInterrupt:
        if cancel_on_stop:
            print("\nDihentikan (Ctrl+C); membatalkan job yang belum selesai di server.", file=sys.stderr)
            cancel_pending(client, jobs)
            print(
                "Tips: pakai --detach agar job tetap diproses server tanpa ditunggu, lalu ambil hasilnya dengan --fetch.",
                file=sys.stderr,
            )
        else:
            remaining = [job for job in jobs if job.get("id") and not job.get("done")]
            print("\nBerhenti menunggu (Ctrl+C). Job di server TIDAK dibatalkan dan tetap diproses.", file=sys.stderr)
            if remaining:
                print(f"Ambil hasilnya nanti: {fetch_command(remaining, args)}", file=sys.stderr)
        raise


def _check_payload(job: dict) -> bool:
    size = len(json.dumps(job["payload"]).encode("utf-8"))
    if size > REQUEST_PAYLOAD_LIMIT:
        print(
            f"[{job['name']}] payload {size / 1e6:.1f} MB melebihi batas {REQUEST_PAYLOAD_LIMIT / 1e6:.0f} MB "
            "(server: MAX_REQUEST_MB). Pecah naskah atau perkecil suara inline.",
            file=sys.stderr,
        )
        job["done"], job["ok"] = True, False
        return False
    return True


def _valid_job_id(value: Any) -> str | None:
    return value if isinstance(value, str) and JOB_ID_RE.match(value) else None


def _report_detached(jobs: list[dict], args: argparse.Namespace) -> None:
    sent = [job for job in jobs if job.get("id") and not job.get("done")]
    for job in sent:
        job["done"], job["ok"] = True, True
    if not sent:
        return
    print()
    print(f"{len(sent)} job dikirim tanpa menunggu (--detach). Server memproses job satu per satu; client ini boleh ditutup.")
    print("Ambil hasilnya nanti (menunggu sampai selesai, lalu menyimpan MP3):")
    print(f"  {fetch_command(sent, args)}")
    print("Pantau antrean: python client_local.py --jobs   |   Batalkan: python client_local.py --cancel <JOB_ID>")


def run_async(client: ServerClient, jobs: list[dict], args: argparse.Namespace) -> None:
    """Kirim semua job ke /run (masuk antrean server), lalu polling. Dengan --detach: langsung selesai."""
    try:
        for job in jobs:
            if not _check_payload(job):
                continue
            try:
                response = client.run(job["payload"])
            except ServerError as exc:
                print(f"[{job['name']}] gagal dikirim: {exc}", file=sys.stderr)
                job["done"], job["ok"] = True, False
                continue
            job["id"] = _valid_job_id(response.get("id"))
            if not job["id"]:
                print(f"[{job['name']}] respons /run tanpa id yang valid: {_short(json.dumps(response))}", file=sys.stderr)
                job["done"], job["ok"] = True, False
                continue
            print(f"[{job['name']}] dikirim: job {job['id']} ({response.get('status', 'IN_QUEUE')})", flush=True)
    except KeyboardInterrupt:
        print("\nDihentikan saat mengirim; membatalkan job yang sudah terkirim.", file=sys.stderr)
        cancel_pending(client, jobs)
        raise
    if getattr(args, "detach", False):
        _report_detached(jobs, args)
        return
    poll_jobs(client, jobs, args)


def run_sync(client: ServerClient, jobs: list[dict], args: argparse.Namespace) -> None:
    """--mode runsync, per job: kirim (POST /run, id job langsung diketahui), lalu tunggu hasilnya dengan long-poll
    ``GET /status/<id>?wait=`` (server menahan request maks. 300 s); bila belum selesai, lanjut polling.

    Karena id job sudah diketahui sebelum menunggu, koneksi yang putus saat menunggu (mis. tunnel SSH) tidak
    menghilangkan job: client lanjut polling (atau mencetak perintah --fetch), dan Ctrl+C membatalkan job di
    server seperti mode biasa. Long-poll yang gagal tidak diulang (satu percobaan, maks. 330 s): loop polling
    yang mengambil alih, jadi aturan "berhenti menunggu setelah 30 menit tanpa kontak" tetap berlaku.
    """
    wait_ms = int(min(float(args.timeout), RUNSYNC_MAX_WAIT_SEC) * 1000)
    for job in jobs:
        if not _check_payload(job):
            continue
        try:
            response = client.run(job["payload"])
        except ServerError as exc:
            print(f"[{job['name']}] gagal dikirim: {exc}", file=sys.stderr)
            job["done"], job["ok"] = True, False
            continue
        except KeyboardInterrupt:
            print(
                "\nDihentikan saat mengirim. Job mungkin sudah masuk antrean server: cek dengan --jobs dan batalkan "
                "dengan --cancel <JOB_ID> bila perlu.",
                file=sys.stderr,
            )
            raise
        job["id"] = _valid_job_id(response.get("id"))
        if not job["id"]:
            print(f"[{job['name']}] respons /run tanpa id yang valid: {_short(json.dumps(response))}",
                  file=sys.stderr)
            job["done"], job["ok"] = True, False
            continue
        print(
            f"[{job['name']}] dikirim: job {job['id']} ({response.get('status', 'IN_QUEUE')}); runsync: menunggu "
            f"hasil maks. {wait_ms // 1000} s, lalu polling...",
            flush=True,
        )
        status: dict | None = None
        try:
            status = client.status(job["id"], wait_ms=wait_ms, retries=1)
        except ServerError as exc:
            print(f"[{job['name']}] gagal menunggu hasil: {exc}; lanjut polling.", file=sys.stderr)
        except KeyboardInterrupt:
            print("\nDihentikan (Ctrl+C); membatalkan job yang belum selesai di server.", file=sys.stderr)
            cancel_pending(client, [job])
            print(
                "Tips: pakai --detach agar job tetap diproses server tanpa ditunggu, lalu ambil hasilnya dengan "
                "--fetch.",
                file=sys.stderr,
            )
            raise
        if status is not None:
            _handle_status(job, status, args, client)
            if job.get("engine_failed"):
                print(f"Ambil hasilnya nanti: {fetch_command([job], args)}", file=sys.stderr)
        if not job.get("done"):
            poll_jobs(client, [job], args)


def run_fetch(client: ServerClient, job_ids: list[str], args: argparse.Namespace) -> list[dict]:
    """--fetch: tunggu job yang sudah ada di server lalu simpan hasilnya. Tidak pernah membatalkan job.

    Nama file = ``output_name`` dari server (mis. ep01.mp3) di --out-dir / TTS_OUTPUT_DIR / folder kerja,
    atau -o untuk tepat 1 job. Nama yang bentrok diberi akhiran id job.
    """
    claimed: set[str] = set()
    jobs = [
        {
            "name": _display_id(job_id),
            "id": job_id,
            "out": Path(args.output) if getattr(args, "output", None) else None,
            "claimed": claimed,
        }
        for job_id in job_ids
    ]
    print(
        f"Menunggu {len(jobs)} job di server (Ctrl+C hanya berhenti menunggu; job di server tidak dibatalkan)...",
        flush=True,
    )
    poll_jobs(client, jobs, args, cancel_on_stop=False)
    return jobs


def cancel_jobs(client: ServerClient, job_ids: list[str]) -> int:
    code = 0
    for job_id in job_ids:
        try:
            response = client.cancel(job_id)
        except ServerError as exc:
            print(f"[{job_id}] gagal membatalkan: {exc}", file=sys.stderr)
            code = 1
            continue
        state = response.get("status") or "?"
        note = "" if state == "CANCELLED" else " (sudah selesai sebelumnya; tidak diubah)"
        print(f"[{job_id}] status: {state}{note}")
    return code


def _fmt_time(value: Any) -> str:
    """Waktu dari server (epoch detik/ms atau ISO 8601 dengan offset) -> waktu lokal komputer ini."""
    number = _as_number(value)
    if number is not None and number > 0:
        if number > 1e11:  # milidetik
            number /= 1000.0
        try:
            return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(number))
        except (OverflowError, OSError, ValueError):
            return str(value)
    if isinstance(value, str) and value.strip():
        text = value.strip()
        try:
            moment = datetime.datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith("Z") else text)
            return moment.astimezone().strftime("%Y-%m-%d %H:%M:%S")
        except (ValueError, OverflowError, OSError):
            return text.replace("T", " ")[:19]
    return "-"


def print_jobs(client: ServerClient, limit: int, verbose: bool = False) -> None:
    """Tabel job terbaru dari GET /jobs?limit=N (waktu ditampilkan dalam zona waktu komputer ini)."""
    response = client.jobs(limit)
    items = response.get("jobs")
    if not isinstance(items, list):
        items = response.get("data")
    if verbose or not isinstance(items, list):
        print(json.dumps(response, indent=2, ensure_ascii=False))
        return
    if not items:
        print("Belum ada job di server.")
        return
    rows = [("ID", "STATUS", "NAMA", "DIBUAT", "SELESAI", "AUDIO", "PROSES")]
    for item in items:
        if not isinstance(item, dict):
            continue
        state = str(item.get("status") or "-")
        if state == "IN_QUEUE" and item.get("queuePosition") is not None:
            state += f" #{item['queuePosition']}"
        elif state == "FAILED" and item.get("error_type"):
            state += f" ({item['error_type']})"
        duration = _as_number(item.get("duration_sec"))
        execution = _as_number(item.get("execution_sec"))
        rows.append(
            (
                str(item.get("id") or "-"),
                state,
                str(item.get("output_name") or item.get("action") or "-")[:40],
                _fmt_time(item.get("created_at")),
                _fmt_time(item.get("finished_at")),
                fmt_duration(duration) if duration is not None else "-",
                fmt_duration(execution) if execution else "-",
            )
        )
    widths = [max(len(row[index]) for row in rows) for index in range(len(rows[0]))]
    for row in rows:
        print("  ".join(cell.ljust(widths[index]) for index, cell in enumerate(row)).rstrip())
    print()
    print("Ambil hasil: python client_local.py --fetch <ID>   |   Batalkan: python client_local.py --cancel <ID>")


def run_preview(
    paths: list[Path],
    args: argparse.Namespace,
    *,
    base_lexicon: dict[str, str] | None = None,
    known_emotions: set[str] | None = None,
    default_max_chars: int = 200,
) -> int:
    """Parse naskah secara lokal (tanpa server/model) dan tampilkan segmen, chunk, dan peringatan.

    ``base_lexicon`` (mis. leksikon DATA_DIR dari tts_cli.py) digabung di bawah leksikon opsi.
    ``known_emotions`` (nama suara yang tersedia) membuat tag yang tidak dikenal ikut diperingatkan.
    ``default_max_chars``: panjang potongan bila opsi ``max_chars_per_chunk`` tidak diisi (client memakai
    ``preview_max_chars()``; tts_cli.py mengirim default server/CLI, mis. 120 di mode hemat RAM).
    """
    try:
        import script_parser
    except ImportError:
        print("script_parser.py tidak ditemukan di folder yang sama dengan client_local.py.", file=sys.stderr)
        return 2
    code = 0
    for path in paths:
        job_input = build_job_input(path, args)
        options = job_input.get("options", {})
        print(f"===== {path.name} =====")
        option_lexicon = options.get("lexicon")
        lexicon = {**(base_lexicon or {}), **(option_lexicon if isinstance(option_lexicon, dict) else {})}
        known = None
        if known_emotions is not None:
            known = set(known_emotions) | set(script_parser.DEFAULT_EMOTIONS) | set(job_input.get("voices_inline") or {})
        kwargs: dict[str, Any] = {}
        for key in ("sentence_pause", "clause_pause", "paragraph_pause"):
            value = _as_number(options.get(key))
            if value is not None:
                kwargs[key] = value
        try:
            config = script_parser.ParserConfig(
                default_emotion=script_parser.canonical_emotion(str(options.get("default_emotion", "default")))
                or "default",
                known_emotions=known,
                lexicon=lexicon or None,
                normalize=bool(options.get("normalize_text", True)),
                max_chars_per_chunk=int(options.get("max_chars_per_chunk", default_max_chars)),
                **kwargs,
            )
            if "segments" in job_input:
                result = script_parser.parse_segments(job_input["segments"], config)
            else:
                result = script_parser.parse_tagged_script(job_input.get("script", job_input.get("text", "")), config)
        except (script_parser.ScriptParseError, TypeError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            code = 1
            continue
        print(script_parser.format_preview(result))
    return code


def _parse_job_ids(values: list[str] | None, flag: str) -> list[str]:
    ids: list[str] = []
    for value in values or []:
        for part in str(value).replace(",", " ").split():
            if not JOB_ID_RE.match(part):
                raise UsageError(f"{flag}: id job tidak valid: {part!r}.")
            if part not in ids:
                ids.append(part)
    return ids


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Kirim naskah ke server TTS CPU (server.py, VoxCPM2) dan simpan hasilnya sebagai MP3.",
        epilog=(
            "Ctrl+C saat menunggu membatalkan job yang belum selesai. Pakai --detach agar job tetap diproses tanpa "
            "ditunggu, lalu ambil hasilnya dengan --fetch (Ctrl+C saat --fetch hanya berhenti menunggu)."
        ),
    )
    parser.add_argument("files", nargs="*", help="File naskah .txt (bertag) atau .json (segmen)")
    parser.add_argument("-o", "--output", help="Path output .mp3 (hanya untuk 1 file input atau 1 id --fetch)")
    parser.add_argument(
        "--out-dir", help="Folder output (default: env TTS_OUTPUT_DIR, lalu folder naskah; untuk --fetch: folder kerja)"
    )
    parser.add_argument(
        "--mode", choices=("run", "runsync"),
        help="run (kirim + polling, default) atau runsync (kirim, lalu server menahan cek status maks. 300 s "
        "sampai job selesai, lalu polling)",
    )
    parser.add_argument("--emotion", help="Emosi awal bila naskah tidak diawali tag (default: default)")
    parser.add_argument("--bitrate", help="Bitrate MP3, mis. 128k")
    parser.add_argument("--lufs", help="Target loudness, mis. -16 (atau 'off')")
    parser.add_argument("--crossfade-ms", type=float, help="Crossfade antar potongan (ms), disarankan 20-50")
    parser.add_argument("--seed", type=int, help="Seed agar hasil bisa diulang")
    parser.add_argument(
        "--timesteps", type=int,
        help="Langkah difusi (opsi inference_timesteps, 4-30, default server 10); 6-8 lebih cepat di CPU",
    )
    parser.add_argument("--lexicon", help="File JSON leksikon pelafalan tambahan")
    parser.add_argument("--inline-voices", help="Folder berisi <nama>.wav + <nama>.txt untuk dikirim langsung")
    parser.add_argument("--option", action="append", metavar="KEY=VALUE", help="Opsi lanjutan (VALUE JSON), bisa berulang")
    parser.add_argument("--save-meta", action="store_true", help="Simpan metadata (timeline, peringatan) ke <nama>.meta.json")
    parser.add_argument("--preview", action="store_true", help="Parse naskah secara lokal saja (tanpa server)")
    parser.add_argument(
        "--detach", action="store_true", help="Kirim job lalu langsung keluar (cetak id job + perintah --fetch)"
    )
    parser.add_argument(
        "--fetch", nargs="+", metavar="JOB_ID",
        help="Tunggu job yang sudah dikirim lalu simpan MP3-nya (Ctrl+C hanya berhenti menunggu)",
    )
    parser.add_argument(
        "--jobs", nargs="?", const=DEFAULT_JOBS_LIMIT, type=int, metavar="N",
        help=f"Tampilkan N job terbaru di server (default {DEFAULT_JOBS_LIMIT})",
    )
    parser.add_argument("--cancel", nargs="+", metavar="JOB_ID", help="Batalkan job di server")
    parser.add_argument(
        "--timeout", type=float,
        help="Batas waktu proses per job sejak job mulai diproses (detik, default 28800 = 8 jam)",
    )
    parser.add_argument("--poll-interval", type=float, help="Interval polling /status (detik, default 10)")
    parser.add_argument("--env-file", help="Path file .env (default: .env di folder script, lalu folder kerja)")
    parser.add_argument("--action", choices=("warmup", "list_voices", "health"), help="Aksi tanpa audio")
    parser.add_argument(
        "--server-health", "--endpoint-health", dest="server_health", action="store_true",
        help="Tampilkan GET /health server (model, antrean, worker)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Tampilkan detail respons")
    return parser


def main(argv: list[str] | None = None) -> int:
    _setup_console()
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        load_env_files(args.env_file)
        cli_mode = args.mode
        args.mode = args.mode or (os.environ.get("TTS_MODE", "").strip().lower() or "run")
        if args.mode not in ("run", "runsync"):
            raise UsageError("TTS_MODE harus 'run' atau 'runsync'.")
        if args.timeout is None:
            env_timeout = _env_float("TTS_TIMEOUT")
            args.timeout = env_timeout if env_timeout is not None else DEFAULT_TIMEOUT
        if args.poll_interval is None:
            env_poll = _env_float("TTS_POLL_INTERVAL")
            args.poll_interval = env_poll if env_poll is not None else DEFAULT_POLL_INTERVAL
        if not args.timeout > 0 or not args.poll_interval >= 0:
            raise UsageError("Timeout harus > 0 dan interval polling >= 0 (detik).")
        paths = [Path(p) for p in args.files]
        fetch_ids = _parse_job_ids(args.fetch, "--fetch")
        cancel_ids = _parse_job_ids(args.cancel, "--cancel")
        if args.jobs is not None and not 1 <= args.jobs <= 1000:
            raise UsageError("--jobs N harus 1-1000.")
        if fetch_ids and (paths or args.action or args.detach or cancel_ids or args.preview):
            raise UsageError("--fetch tidak bisa digabung dengan file naskah, --action, --detach, --cancel, atau --preview.")
        if cancel_ids and (paths or args.action or args.detach or args.preview):
            raise UsageError("--cancel tidak bisa digabung dengan file naskah, --action, --detach, atau --preview.")
        if args.detach:
            if cli_mode == "runsync":
                raise UsageError("--detach tidak bisa digabung dengan --mode runsync.")
            if not paths and not args.action:
                raise UsageError("--detach butuh minimal 1 file naskah (atau --action).")
            args.mode = "run"
        if args.output and len(paths) + len(fetch_ids) != 1:
            raise UsageError("--output hanya bisa dipakai dengan tepat 1 file input (atau tepat 1 id --fetch).")
        if args.preview:
            if not paths:
                raise UsageError("--preview butuh minimal 1 file naskah.")
            return run_preview(paths, args, default_max_chars=preview_max_chars())
        if not (paths or args.action or fetch_ids or cancel_ids or args.server_health or args.jobs is not None):
            parser.print_help()
            return 2

        # Semua file dibaca & divalidasi dulu: kesalahan input -> exit 2 sebelum ada yang dikirim.
        jobs: list[dict] = []
        if args.action:
            jobs.append({"name": args.action, "out": None, "payload": {"input": {"action": args.action}}})
        for path, out_path in plan_outputs(paths, args):
            jobs.append({"name": path.stem, "out": out_path, "payload": {"input": build_job_input(path, args)}})

        client = client_from_env()
        if args.server_health:
            print(json.dumps(client.health(), indent=2, ensure_ascii=False))
        if args.jobs is not None:
            print_jobs(client, args.jobs, verbose=args.verbose)
        if cancel_ids:
            return cancel_jobs(client, cancel_ids)
        if fetch_ids:
            jobs = run_fetch(client, fetch_ids, args)
        elif not jobs:
            return 0
        elif args.mode == "runsync":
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
    except ServerError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
