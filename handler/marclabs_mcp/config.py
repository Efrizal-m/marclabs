"""Konfigurasi dari environment variable (di VPS: file /etc/marclabs-mcp/env, lihat .env.example)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
from urllib.parse import urlparse

APP_DIR = Path(__file__).resolve().parent.parent
DEFAULT_VOICES = ("default", "santai", "semangat", "serius", "pelan")
_ENDPOINT_ID_RE = re.compile(r"^[a-z0-9]{6,40}$")
_SPEAKER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SPEAKER_NAME_RE = re.compile(r"^[a-z0-9_-]{1,40}$")
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class ConfigError(RuntimeError):
    """Konfigurasi tidak lengkap / tidak valid (pesan berbahasa Indonesia)."""


@dataclass(frozen=True)
class Config:
    runpod_api_key: str
    runpod_endpoint_id: str
    runpod_api_base: str
    mcp_auth_token: str
    public_base_url: str
    webhook_secret: str
    use_webhook: bool
    data_dir: Path
    host: str
    port: int
    file_retention_days: float
    poll_interval_sec: float
    known_voices: tuple[str, ...]
    max_script_chars: int
    max_batch: int
    max_pending_jobs: int
    gpu_price_per_sec: float
    lexicon_file: Path | None
    allowed_hosts: tuple[str, ...]
    log_level: str
    # Pembicara bawaan sebelum refresh_voices pertama (setelah itu katalog diambil dari worker).
    # voice_id kosong = belum diketahui (dibuat generator di worker); nama dipakai sebagai gantinya.
    default_voice_id: str = ""
    default_voice_name: str = "efrizal1"
    default_voice_label: str | None = None

    @property
    def webhook_url(self) -> str | None:
        if not self.use_webhook:
            return None
        return f"{self.public_base_url}/runpod/webhook/{self.webhook_secret}"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "jobs.sqlite3"

    @property
    def audio_dir(self) -> Path:
        return self.data_dir / "audio"


def _get(env: Mapping[str, str], name: str, default: str = "") -> str:
    return (env.get(name) or default).strip()


def _number(env: Mapping[str, str], name: str, default: float, low: float, high: float) -> float:
    raw = _get(env, name)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} harus berupa angka (sekarang: {raw!r}).") from exc
    if not low <= value <= high:
        raise ConfigError(f"{name} harus di antara {low:g} dan {high:g} (sekarang: {value:g}).")
    return value


def _flag(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = _get(env, name).lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on", "ya"):
        return True
    if raw in ("0", "false", "no", "off", "tidak"):
        return False
    raise ConfigError(f"{name} harus true/false (sekarang: {raw!r}).")


def _require(env: Mapping[str, str], name: str, min_len: int = 1) -> str:
    value = _get(env, name)
    if not value or value.startswith("GANTI_"):
        raise ConfigError(f"{name} wajib diisi (lihat .env.example).")
    if len(value) < min_len:
        raise ConfigError(f"{name} terlalu pendek: minimal {min_len} karakter.")
    return value


def load_config(env: Mapping[str, str] | None = None) -> Config:
    env = os.environ if env is None else env

    runpod_api_key = _require(env, "RUNPOD_API_KEY", 20)
    endpoint_id = _require(env, "RUNPOD_ENDPOINT_ID")
    if not _ENDPOINT_ID_RE.match(endpoint_id):
        raise ConfigError(f"RUNPOD_ENDPOINT_ID tidak valid: {endpoint_id!r}.")
    api_base = _get(env, "RUNPOD_API_BASE", "https://api.runpod.ai/v2").rstrip("/")
    if urlparse(api_base).scheme != "https":
        raise ConfigError("RUNPOD_API_BASE harus https://.")

    mcp_auth_token = _require(env, "MCP_AUTH_TOKEN", 32)
    if not re.fullmatch(r"[A-Za-z0-9_\-.~]+", mcp_auth_token):
        raise ConfigError("MCP_AUTH_TOKEN hanya boleh huruf, angka, '-', '_', '.', '~' (aman dipakai di URL).")

    public_base_url = _require(env, "PUBLIC_BASE_URL").rstrip("/")
    parsed = urlparse(public_base_url)
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        raise ConfigError(f"PUBLIC_BASE_URL tidak valid: {public_base_url!r} (contoh: https://tts.domainanda.com).")
    is_local = parsed.hostname in _LOCAL_HOSTS
    if parsed.scheme != "https" and not is_local:
        raise ConfigError("PUBLIC_BASE_URL harus https:// (claude.ai dan webhook Runpod butuh HTTPS).")
    if parsed.path not in ("", "/"):
        raise ConfigError("PUBLIC_BASE_URL cukup skema + host, tanpa path (contoh: https://tts.domainanda.com).")

    use_webhook = _flag(env, "USE_WEBHOOK", True) and not is_local
    webhook_secret = _get(env, "WEBHOOK_SECRET")
    if use_webhook:
        webhook_secret = _require(env, "WEBHOOK_SECRET", 24)
        if not re.fullmatch(r"[A-Za-z0-9_\-]+", webhook_secret):
            raise ConfigError("WEBHOOK_SECRET hanya boleh huruf, angka, '-' dan '_'.")

    voices_raw = _get(env, "KNOWN_VOICES", ",".join(DEFAULT_VOICES))
    known_voices = tuple(v for v in (x.strip().lower() for x in voices_raw.split(",")) if v)
    if "default" not in known_voices:
        raise ConfigError("KNOWN_VOICES wajib memuat 'default'.")

    lexicon_raw = _get(env, "LEXICON_FILE")
    if lexicon_raw:
        lexicon_file: Path | None = Path(lexicon_raw)
    else:
        candidate = APP_DIR / "lexicon.json"
        lexicon_file = candidate if candidate.is_file() else None

    allowed_hosts = tuple(h.strip() for h in _get(env, "ALLOWED_HOSTS").split(",") if h.strip())

    default_voice_id = _get(env, "DEFAULT_VOICE_ID")
    if default_voice_id and not _SPEAKER_ID_RE.fullmatch(default_voice_id):
        raise ConfigError("DEFAULT_VOICE_ID hanya boleh huruf, angka, '-' dan '_' (maks. 64), mis. kPqRzXaB.")
    default_voice_name = _get(env, "DEFAULT_VOICE_NAME", "efrizal1").lower()
    if not _SPEAKER_NAME_RE.fullmatch(default_voice_name):
        raise ConfigError("DEFAULT_VOICE_NAME hanya boleh huruf kecil, angka, '-' dan '_' (maks. 40).")

    return Config(
        runpod_api_key=runpod_api_key,
        runpod_endpoint_id=endpoint_id,
        runpod_api_base=api_base,
        mcp_auth_token=mcp_auth_token,
        public_base_url=public_base_url,
        webhook_secret=webhook_secret,
        use_webhook=use_webhook,
        data_dir=Path(_get(env, "DATA_DIR", "/var/lib/marclabs-mcp")),
        host=_get(env, "HOST", "127.0.0.1"),
        port=int(_number(env, "PORT", 8787, 1, 65535)),
        file_retention_days=_number(env, "FILE_RETENTION_DAYS", 14, 0, 3650),
        poll_interval_sec=_number(env, "POLL_INTERVAL_SEC", 15, 2, 600),
        known_voices=known_voices,
        max_script_chars=int(_number(env, "MAX_SCRIPT_CHARS", 20000, 100, 1_000_000)),
        max_batch=int(_number(env, "MAX_BATCH", 20, 1, 200)),
        max_pending_jobs=int(_number(env, "MAX_PENDING_JOBS", 40, 1, 1000)),
        gpu_price_per_sec=_number(env, "GPU_PRICE_PER_SEC", 0.000161, 0, 1),
        lexicon_file=lexicon_file,
        allowed_hosts=allowed_hosts,
        log_level=_get(env, "LOG_LEVEL", "INFO").upper(),
        default_voice_id=default_voice_id,
        default_voice_name=default_voice_name,
        default_voice_label=_get(env, "DEFAULT_VOICE_LABEL")[:100] or None,
    )
