"""Pipeline job TTS versi CPU (tanpa RunPod): input job -> VoxCPM2 di CPU -> MP3 mono.

Dipakai oleh ``server.py`` (HTTP job server, satu worker) dan ``tts_cli.py`` (CLI lokal). Alur satu job:
    validasi input -> parse tag emosi/jeda + normalisasi teks -> sintesis per chunk (model sudah dimuat
    di RAM) -> trim + jeda + crossfade -> normalisasi loudness (EBU R128, 2-pass) -> MP3 mono via ffmpeg
    (bitrate turun otomatis bila hasil melebihi ``max_output_mb``).

Format input & output sama dengan handler versi GPU (job ``{"id": ..., "input": {...}}``), sehingga client
lama tetap cocok. ``run_job`` mengembalikan ``JobOutcome`` (metadata JSON + byte MP3 terpisah, untuk
disimpan ke disk); ``handle_job`` mengembalikan dict gaya GPU dengan ``audio_base64``. Keduanya tidak
pernah raise.

Model dimuat SEKALI per proses lewat ``init_engine()`` (idempoten & thread-safe; di CPU bisa memakan
beberapa menit). Modul ini tidak mengatur logging saat di-import: entrypoint memanggil ``setup_logging()``.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import re
import shutil
import socket
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

# tts_engine HARUS di-import pertama: modul itu mengisi OMP_NUM_THREADS/MKL_NUM_THREADS (dari TORCH_NUM_THREADS)
# dan cache HF ke DATA_DIR sebelum numpy (lewat audio_utils) atau torch di-import.
import tts_engine  # noqa: I001 - urutan import disengaja
import audio_utils
import script_parser

logger = logging.getLogger("tts.pipeline")

__all__ = [
    "ACTIONS",
    "ENGINE_STATES",
    "BITRATES",
    "OUTPUT_SAMPLE_RATES",
    "MAX_OUTPUT_MB_DEFAULT",
    "MAX_OUTPUT_MB_MIN",
    "MAX_OUTPUT_MB_MAX",
    "InputError",
    "JobOutcome",
    "setup_logging",
    "init_engine",
    "get_engine",
    "engine_state",
    "clear_engine_error",
    "reset_engine",
    "validate_job_input",
    "default_max_chars_per_chunk",
    "precheck_job",
    "run_job",
    "handle_job",
]

ACTIONS = ("tts", "warmup", "list_voices", "health")
ENGINE_STATES = ("not_loaded", "loading", "ready", "error")
BITRATES = ("48k", "64k", "96k", "128k", "160k", "192k")
OUTPUT_SAMPLE_RATES = (24000, 44100, 48000)
MAX_OUTPUT_MB_DEFAULT = 200.0
MAX_OUTPUT_MB_MIN = 1.0
MAX_OUTPUT_MB_MAX = 1000.0
_TOP_LEVEL_KEYS = ("action", "script", "text", "segments", "output_name", "voices_inline", "options")
_MAX_WARNINGS = 100
_JSON_HEADROOM = 4096

ProgressCallback = Callable[[int, int], None]


class InputError(ValueError):
    """Input job tidak valid (pesan berbahasa Indonesia)."""


def setup_logging(level: str | int | None = None, *, stream: Any = None) -> None:
    """Atur logging root untuk entrypoint (server.py / tts_cli.py).

    ``level`` default env ``LOG_LEVEL`` (INFO); nama tidak dikenal -> INFO. ``stream`` default stderr.
    """
    raw = level if level is not None else os.environ.get("LOG_LEVEL", "INFO")
    if isinstance(raw, int) and not isinstance(raw, bool):
        value = raw
    else:
        name = str(raw).strip().upper() or "INFO"
        name = {"WARN": "WARNING", "FATAL": "CRITICAL"}.get(name, name)
        value = getattr(logging, name, None)
        if not isinstance(value, int) or isinstance(value, bool):
            value = logging.INFO
    logging.basicConfig(
        level=value,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=stream if stream is not None else sys.stderr,
    )
    logging.getLogger().setLevel(value)


# ---------------------------------------------------------------------------
# Engine (dimuat sekali per proses)
# ---------------------------------------------------------------------------

ENGINE: tts_engine.BaseTTSEngine | None = None
ENGINE_ERROR: str | None = None
ENGINE_LOAD_SEC: float | None = None
ENGINE_INFO: dict | None = None
JOBS_HANDLED: int = 0
_STATE = "not_loaded"
_INFO_OWNER: Any = None
_INIT_LOCK = threading.Lock()  # dipegang selama model dimuat (pemanggil lain menunggu)
_STATE_LOCK = threading.Lock()  # melindungi variabel state (dibaca cepat dari thread HTTP)
_SYNTH_LOCK = threading.Lock()  # satu sintesis pada satu waktu (model & KV cache tidak thread-safe)
_REGISTRY: tts_engine.VoiceRegistry | None = None  # registri cadangan saat model belum siap
_HOSTNAME: str | None = None


def _describe_load_error(exc: BaseException) -> str:
    message = str(exc) if isinstance(exc, tts_engine.TTSEngineError) else f"{type(exc).__name__}: {exc}"
    if tts_engine.is_memory_error(exc) and tts_engine.MEMORY_HINT not in message:
        message += f" RAM tidak cukup. {tts_engine.MEMORY_HINT}"
    return message


def _engine_info(engine: tts_engine.BaseTTSEngine) -> dict | None:
    try:
        return _json_safe(engine.info())
    except Exception:  # noqa: BLE001 - info hanya pelengkap
        logger.debug("engine.info() gagal", exc_info=True)
        return None


def init_engine() -> None:
    """Muat engine TTS sekali per proses (idempoten, thread-safe, tidak raise untuk Exception biasa).

    Pemanggil lain yang datang saat model sedang dimuat menunggu sampai selesai. Hasil (waktu muat atau
    pesan error) dicatat di ``engine_state()``; setelah gagal, panggilan berikutnya langsung kembali sampai
    ``clear_engine_error()`` dipanggil (server memakainya untuk mencoba ulang berkala).
    KeyboardInterrupt/SystemExit saat memuat diteruskan (state kembali ke 'not_loaded').
    """
    global ENGINE, ENGINE_ERROR, ENGINE_LOAD_SEC, ENGINE_INFO, _STATE, _INFO_OWNER
    if ENGINE is not None or _STATE == "error":
        return
    with _INIT_LOCK:
        if ENGINE is not None or _STATE == "error":
            return
        with _STATE_LOCK:
            _STATE = "loading"
            ENGINE_ERROR = None
        started = time.perf_counter()
        try:
            engine = tts_engine.create_engine_from_env()
        except Exception as exc:  # noqa: BLE001 - dicatat, bukan dilempar
            error = _describe_load_error(exc)
            with _STATE_LOCK:
                ENGINE, ENGINE_ERROR, ENGINE_LOAD_SEC, ENGINE_INFO, _STATE = None, error, None, None, "error"
                _INFO_OWNER = None
            if isinstance(exc, tts_engine.TTSEngineError):
                logger.error("Gagal memuat engine TTS: %s", error)
            else:
                logger.exception("Gagal memuat engine TTS: %s", error)
            return
        except BaseException:
            with _STATE_LOCK:
                _STATE = "not_loaded"
            raise
        load_sec = time.perf_counter() - started
        try:
            engine.registry.scan()
        except Exception:  # noqa: BLE001 - registri suara tidak boleh menggagalkan startup
            logger.exception("Gagal memindai folder suara.")
        info = _engine_info(engine)
        with _STATE_LOCK:
            ENGINE, ENGINE_ERROR, ENGINE_LOAD_SEC, ENGINE_INFO, _STATE = engine, None, load_sec, info, "ready"
            _INFO_OWNER = engine
        logger.info("Engine '%s' siap dalam %.1f s.", engine.engine_name, load_sec)


def get_engine() -> tts_engine.BaseTTSEngine:
    """Engine yang sudah dimuat. Bila belum: muat (atau tunggu pemuatan yang sedang berjalan).

    Raise ``tts_engine.TTSEngineError("Model gagal dimuat: <alasan>")`` bila pemuatan gagal.
    """
    engine = ENGINE
    if engine is not None:
        return engine
    init_engine()
    engine = ENGINE
    if engine is None:
        raise tts_engine.TTSEngineError(f"Model gagal dimuat: {ENGINE_ERROR or 'alasan tidak diketahui'}")
    return engine


def engine_state() -> dict[str, Any]:
    """Status engine tanpa menunggu (aman dari thread mana pun).

    ``{"state": "not_loaded"|"loading"|"ready"|"error", "error": str|None, "load_sec": float|None,
    "info": dict|None}``; ``info`` = ``engine.info()`` yang dicatat saat model selesai dimuat.
    """
    with _STATE_LOCK:
        engine, state, error, load_sec = ENGINE, _STATE, ENGINE_ERROR, ENGINE_LOAD_SEC
        info, owner = ENGINE_INFO, _INFO_OWNER
    if engine is not None:
        state, error = "ready", None
        if info is None or owner is not engine:
            info = _engine_info(engine)
    return {
        "state": state,
        "error": error,
        "load_sec": round(load_sec, 3) if load_sec is not None else None,
        "info": dict(info) if info is not None else None,
    }


def clear_engine_error() -> bool:
    """Hapus status 'error' (-> 'not_loaded') agar ``init_engine()`` berikutnya mencoba memuat model lagi.

    Dipakai server untuk mencoba ulang otomatis (dan lewat aksi warmup) setelah pemuatan gagal. Engine yang sudah
    siap atau sedang dimuat tidak disentuh. Return True bila ada status error yang dihapus.
    """
    global ENGINE_ERROR, _STATE
    with _STATE_LOCK:
        if ENGINE is not None or _STATE != "error":
            return False
        _STATE, ENGINE_ERROR = "not_loaded", None
    return True


def reset_engine() -> None:
    """Kembalikan state ke 'not_loaded' (untuk pengujian). Menunggu pemuatan yang sedang berjalan.

    Engine lama hanya dilepas dari modul ini; kunci ``engine.lock`` milik proses tetap dipegang dan dipakai
    ulang bila engine sungguhan dimuat lagi di proses yang sama.
    """
    global ENGINE, ENGINE_ERROR, ENGINE_LOAD_SEC, ENGINE_INFO, JOBS_HANDLED, _STATE, _INFO_OWNER, _REGISTRY
    with _INIT_LOCK:
        with _STATE_LOCK:
            ENGINE, ENGINE_ERROR, ENGINE_LOAD_SEC, ENGINE_INFO = None, None, None, None
            JOBS_HANDLED, _STATE, _INFO_OWNER, _REGISTRY = 0, "not_loaded", None, None


def _voice_registry() -> tts_engine.VoiceRegistry:
    """Registri engine bila sudah dimuat; bila belum, registri folder suara (tanpa memuat model)."""
    global _REGISTRY
    engine = ENGINE
    if engine is not None:
        return engine.registry
    voices_dir = tts_engine.STORAGE.voices_dir
    with _STATE_LOCK:
        if _REGISTRY is None or _REGISTRY.voices_dir != voices_dir:
            _REGISTRY = tts_engine.VoiceRegistry(voices_dir)
        return _REGISTRY


def _hostname() -> str:
    global _HOSTNAME
    if _HOSTNAME is None:
        try:
            _HOSTNAME = socket.gethostname() or "localhost"
        except OSError:
            _HOSTNAME = "localhost"
    return _HOSTNAME


# ---------------------------------------------------------------------------
# Env & validasi input
# ---------------------------------------------------------------------------


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


def _env_number(name: str, default: float, low: float, high: float, cast: Callable[[Any], Any] = float) -> Any:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return cast(default)
    try:
        value = cast(float(raw)) if cast is int else cast(raw)
    except (TypeError, ValueError, OverflowError):
        logger.warning("Env %s=%r bukan angka; memakai default %s.", name, raw, default)
        return cast(default)
    if not (isinstance(value, (int, float)) and math.isfinite(value) and low <= value <= high):
        logger.warning("Env %s=%r di luar rentang %s-%s; memakai default %s.", name, raw, low, high, default)
        return cast(default)
    return value


def _env_choice(name: str, default: str, allowed: tuple[str, ...]) -> str:
    value = os.environ.get(name, "").strip().lower()
    if not value:
        return default
    if value not in allowed:
        logger.warning("Env %s=%r tidak valid (pilihan: %s); memakai %s.", name, value, ", ".join(allowed), default)
        return default
    return value


def _env_lufs() -> float | None:
    raw = os.environ.get("TARGET_LUFS", "").strip().lower()
    if raw in ("off", "none", "null", "false"):
        return None
    return _env_number("TARGET_LUFS", -16.0, -30.0, -8.0)


def default_max_chars_per_chunk() -> int:
    """Default opsi ``max_chars_per_chunk``: env ``MAX_CHARS_PER_CHUNK`` (60-600), bila kosong/tidak valid 120 di
    mode hemat RAM (``LOW_MEMORY=1``) atau 200. Opsi ``max_chars_per_chunk`` di job tetap menang."""
    fallback = tts_engine.LOW_MEMORY_MAX_CHARS if tts_engine.low_memory_enabled() else 200
    return int(_env_number("MAX_CHARS_PER_CHUNK", fallback, 60, 600, int))


def _option_specs() -> dict[str, tuple[str, Any, Any, Any]]:
    """Spesifikasi opsi: key -> (jenis, batas bawah / pilihan, batas atas, default)."""
    return {
        "default_emotion": ("emotion", None, None, _env_str("TTS_DEFAULT_EMOTION", "default")),
        "normalize_text": ("bool", None, None, True),
        "lexicon": ("lexicon", None, None, {}),
        "max_chars_per_chunk": ("int", 60, 600, default_max_chars_per_chunk()),
        "sentence_pause": ("number", 0.0, 3.0, 0.30),
        "clause_pause": ("number", 0.0, 2.0, 0.15),
        "paragraph_pause": ("number", 0.0, 5.0, 0.60),
        "crossfade_ms": ("number", 0.0, 100.0, _env_number("CROSSFADE_MS", 30.0, 0.0, 100.0)),
        "cfg_value": ("number", 1.0, 3.0, _env_number("VOXCPM_CFG", 2.0, 1.0, 3.0)),
        "inference_timesteps": ("int", 4, 30, _env_number("VOXCPM_TIMESTEPS", 10, 4, 30, int)),
        "clone_mode": ("choice", tts_engine.CLONE_MODES, None,
                       _env_choice("VOXCPM_CLONE_MODE", "ref_continuation", tts_engine.CLONE_MODES)),
        "seed": ("int_or_null", 0, 2**31 - 1, None),
        "quality_retries": ("int", 0, 3, _env_number("QUALITY_RETRIES", 1, 0, 3, int)),
        "trim_silence": ("bool", None, None, True),
        "target_lufs": ("number_or_null", -30.0, -8.0, _env_lufs()),
        "true_peak_db": ("number", -6.0, 0.0, -1.5),
        "mp3_bitrate": ("choice", BITRATES, None, _env_choice("MP3_BITRATE", "128k", BITRATES)),
        "output_sample_rate": ("int_choice_or_null", OUTPUT_SAMPLE_RATES, None, None),
        "max_output_mb": ("number", MAX_OUTPUT_MB_MIN, MAX_OUTPUT_MB_MAX,
                          _env_number("MAX_OUTPUT_MB", MAX_OUTPUT_MB_DEFAULT, MAX_OUTPUT_MB_MIN, MAX_OUTPUT_MB_MAX)),
        "return_timeline": ("bool", None, None, True),
    }


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_option(key: str, kind: str, low: Any, high: Any, value: Any) -> Any:
    if kind == "bool":
        if not isinstance(value, bool):
            raise InputError(f"Opsi '{key}' harus true atau false.")
        return value
    if kind in ("int", "int_or_null"):
        if value is None and kind == "int_or_null":
            return None
        if not _is_int(value) or not low <= value <= high:
            raise InputError(f"Opsi '{key}' harus bilangan bulat {low}-{high}.")
        return int(value)
    if kind in ("number", "number_or_null"):
        if value is None and kind == "number_or_null":
            return None
        if not _is_number(value) or not low <= value <= high:
            raise InputError(f"Opsi '{key}' harus angka {low:g} sampai {high:g}.")
        return float(value)
    if kind == "choice":
        if not isinstance(value, str) or value.strip().lower() not in low:
            raise InputError(f"Opsi '{key}' harus salah satu dari: {', '.join(low)}.")
        return value.strip().lower()
    if kind == "int_choice_or_null":
        if value is None:
            return None
        if not _is_int(value) or value not in low:
            raise InputError(f"Opsi '{key}' harus salah satu dari: {', '.join(map(str, low))} (atau null).")
        return int(value)
    if kind == "emotion":
        name = script_parser.canonical_emotion(value) if isinstance(value, str) else ""
        if not tts_engine.VOICE_NAME_RE.match(name):
            raise InputError(f"Opsi '{key}' harus nama suara/emosi yang valid (mis. default, santai).")
        return name
    if kind == "lexicon":
        if not isinstance(value, dict):
            raise InputError(f"Opsi '{key}' harus objek {{\"kata\": \"pelafalan\"}}.")
        if len(value) > 2000:
            raise InputError(f"Opsi '{key}' maksimal 2000 entri.")
        lexicon: dict[str, str] = {}
        for word, spoken in value.items():
            if not isinstance(word, str) or not isinstance(spoken, str) or not word.strip():
                raise InputError(f"Opsi '{key}': kunci dan nilai harus string tidak kosong (masalah di {word!r}).")
            lexicon[word.strip()] = spoken.strip()
        return lexicon
    raise InputError(f"Opsi '{key}' tidak didukung.")  # pragma: no cover


def _validate_options(options: Any) -> dict[str, Any]:
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise InputError("'options' harus berupa objek JSON.")
    specs = _option_specs()
    unknown = sorted(set(options) - set(specs))
    if unknown:
        raise InputError(f"Opsi tidak dikenal: {', '.join(unknown)}. Opsi yang didukung: {', '.join(sorted(specs))}.")
    validated: dict[str, Any] = {}
    for key, (kind, low, high, default) in specs.items():
        validated[key] = _check_option(key, kind, low, high, options[key]) if key in options else default
    return validated


def _sanitize_output_name(value: Any) -> str:
    if value is None:
        return "tts-output"
    if not isinstance(value, str):
        raise InputError("'output_name' harus berupa string.")
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip()).strip("-._")[:120]
    return name or "tts-output"


def validate_job_input(raw: Any) -> dict[str, Any]:
    """Validasi & normalisasi ``job["input"]``. Raise InputError dengan pesan yang jelas.

    Return ``{"action", "output_name", "voices_inline", "options"}`` + ``"script"`` atau ``"segments"``
    (khusus action tts). Default opsi dibaca dari env saat dipanggil.
    """
    if raw is None:
        raise InputError("Field 'input' wajib diisi (objek JSON).")
    if not isinstance(raw, dict):
        raise InputError("'input' harus berupa objek JSON.")
    unknown = sorted(set(raw) - set(_TOP_LEVEL_KEYS))
    if unknown:
        raise InputError(f"Field input tidak dikenal: {', '.join(map(str, unknown))}. Field yang didukung: {', '.join(_TOP_LEVEL_KEYS)}.")
    action = raw.get("action", "tts")
    if not isinstance(action, str) or action.strip().lower() not in ACTIONS:
        raise InputError(f"'action' harus salah satu dari: {', '.join(ACTIONS)}.")
    request: dict[str, Any] = {"action": action.strip().lower()}
    if request["action"] == "tts":
        script = raw.get("script")
        if raw.get("text") is not None:
            if script is not None:
                raise InputError("Gunakan salah satu saja: 'script' atau 'text'.")
            script = raw.get("text")
        segments = raw.get("segments")
        if (script is None) == (segments is None):
            raise InputError("Isi tepat satu: 'script' (naskah bertag) atau 'segments' (list segmen).")
        if script is not None:
            if not isinstance(script, str) or not script.strip():
                raise InputError("'script' harus berupa teks yang tidak kosong.")
            request["script"] = script
        else:
            if not isinstance(segments, list) or not segments:
                raise InputError("'segments' harus berupa list yang tidak kosong.")
            request["segments"] = segments
    request["output_name"] = _sanitize_output_name(raw.get("output_name"))
    voices_inline = raw.get("voices_inline")
    if voices_inline is not None and not isinstance(voices_inline, dict):
        raise InputError("'voices_inline' harus berupa objek {nama: {audio_base64, text}}.")
    request["voices_inline"] = voices_inline or {}
    request["options"] = _validate_options(raw.get("options"))
    return request


# ---------------------------------------------------------------------------
# Utilitas output
# ---------------------------------------------------------------------------


def _json_safe(value: Any) -> Any:
    """Pastikan output bisa di-serialize (json.dumps allow_nan=False)."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item") and callable(value.item) and not isinstance(value, (str, bytes)):
        try:
            value = value.item()
        except (TypeError, ValueError):
            return str(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def _dedupe(messages: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for message in messages:
        if message and message not in seen:
            seen.add(message)
            out.append(message)
    if len(out) > _MAX_WARNINGS:
        extra = len(out) - _MAX_WARNINGS
        out = out[:_MAX_WARNINGS] + [f"... dan {extra} peringatan lain."]
    return out


def _kbps(bitrate: str) -> int:
    return int(bitrate.rstrip("k"))


def _bitrate_ladder(requested: str) -> list[str]:
    """Bitrate yang dicoba berurutan: yang diminta lalu semua bitrate lebih rendah (min. 48k)."""
    return [b for b in sorted(BITRATES, key=_kbps, reverse=True) if _kbps(b) <= _kbps(requested)]


def _b64_len(size: int) -> int:
    return 4 * ((int(size) + 2) // 3)


def _error(message: str, error_type: str) -> dict[str, Any]:
    return {"error": message, "error_type": error_type}


def _make_job_tmp_dir() -> str:
    base = tts_engine.STORAGE.tmp_dir
    try:
        base.mkdir(parents=True, exist_ok=True)
        return tempfile.mkdtemp(prefix="tts-job-", dir=str(base))
    except OSError:
        return tempfile.mkdtemp(prefix="tts-job-")


# ---------------------------------------------------------------------------
# Parse naskah & batas panjang (dipakai saat job diproses dan oleh precheck_job)
# ---------------------------------------------------------------------------


def _load_lexicon(opts: dict[str, Any], warnings: list[str]) -> dict[str, str]:
    """Leksikon DATA_DIR (``LEXICON_PATH``) ditimpa leksikon dari opsi job."""
    lexicon: dict[str, str] = {}
    lexicon_path = tts_engine.STORAGE.lexicon_path
    try:
        lexicon.update(script_parser.load_lexicon_file(lexicon_path))
    except script_parser.ScriptParseError as exc:
        warnings.append(f"Leksikon {lexicon_path} diabaikan: {exc}")
    lexicon.update(opts["lexicon"])
    return lexicon


def _parse_request(request: dict[str, Any], known: set[str], lexicon: dict[str, str]) -> script_parser.ParseResult:
    """Parse ``script`` / ``segments`` dengan opsi job. ScriptParseError bila naskah tidak valid."""
    opts = request["options"]
    config = script_parser.ParserConfig(
        default_emotion=opts["default_emotion"],
        known_emotions=known,
        normalize=opts["normalize_text"],
        lexicon=lexicon or None,
        max_chars_per_chunk=opts["max_chars_per_chunk"],
        sentence_pause=opts["sentence_pause"],
        clause_pause=opts["clause_pause"],
        paragraph_pause=opts["paragraph_pause"],
        max_pause=float(_env_number("MAX_PAUSE_SEC", 10.0, 0.0, 60.0)),
    )
    if "script" in request:
        return script_parser.parse_tagged_script(request["script"], config)
    return script_parser.parse_segments(request["segments"], config)


def _check_limits(parsed: script_parser.ParseResult, opts: dict[str, Any]) -> None:
    """MAX_SCRIPT_CHARS & perkiraan ukuran output (sebelum sintesis). InputError bila terlewati."""
    max_chars = int(_env_number("MAX_SCRIPT_CHARS", 20000, 100, 1_000_000, int))
    if parsed.total_chars > max_chars:
        raise InputError(
            f"Naskah terlalu panjang: {parsed.total_chars} karakter (maksimal {max_chars}). "
            "Pecah menjadi beberapa job."
        )
    # MB desimal (1 MB = 1.000.000 byte), dihitung atas ukuran base64 seperti versi GPU.
    max_output_bytes = int(opts["max_output_mb"] * 1_000_000)
    estimated_sec = parsed.total_chars / 13.0 + parsed.total_pause
    if estimated_sec * 6000.0 * 4.0 / 3.0 > max_output_bytes * 1.25:
        raise InputError(
            f"Naskah terlalu panjang untuk batas output {opts['max_output_mb']:g} MB (perkiraan audio sekitar "
            f"{estimated_sec / 60:.1f} menit). Pecah naskah menjadi beberapa job atau naikkan max_output_mb "
            f"(env MAX_OUTPUT_MB, maks. {MAX_OUTPUT_MB_MAX:g})."
        )


class _InlineVoice:
    """Penanda suara dari ``voices_inline`` untuk cek suara di ``precheck_job`` (audionya tidak di-decode).

    ``name`` dibutuhkan ``resolve_voice`` saat emosi segmen jatuh ke suara cadangan (mis. [santai] -> 'default').
    """

    def __init__(self, name: str) -> None:
        self.name = name


def precheck_job(request: dict[str, Any], *, check_voices: bool = False) -> dict[str, Any]:
    """Cek murah job tts (milidetik, tanpa model) sebelum job masuk antrean atau sebelum model dimuat.

    ``request`` = hasil ``validate_job_input``. Naskah di-parse dengan opsi job (leksikon DATA_DIR + opsi, suara
    yang ada sekarang), lalu dicek ``MAX_SCRIPT_CHARS`` dan perkiraan ukuran output, sama seperti saat job
    diproses. Dengan ``check_voices=True`` juga dipastikan setiap segmen punya suara referensi (folder suara
    atau ``voices_inline``), dengan aturan fallback yang sama dengan ``BaseTTSEngine.resolve_voice``; tts_cli.py
    memakainya karena folder suara tidak berubah selama CLI berjalan (server memindai ulang folder suara saat
    job diproses, jadi suara tidak dicek saat job dikirim).

    Raise ``InputError`` (input tidak valid) atau ``tts_engine.VoiceNotFoundError``. Aksi selain tts: no-op.
    Return ringkasan ``{"characters", "segments", "chunks"}``.
    """
    if request.get("action", "tts") != "tts":
        return {}
    opts = request["options"]
    registry = _voice_registry()
    voices = registry.scan()
    inline = {script_parser.canonical_emotion(str(name)) for name in (request.get("voices_inline") or {})}
    known = set(voices) | inline | set(script_parser.DEFAULT_EMOTIONS)
    try:
        parsed = _parse_request(request, known, _load_lexicon(opts, []))
    except script_parser.ScriptParseError as exc:
        raise InputError(str(exc)) from exc
    _check_limits(parsed, opts)
    if check_voices:
        probe = tts_engine.BaseTTSEngine(registry)
        overrides: dict[str, Any] = {name: _InlineVoice(name) for name in inline}
        for segment in parsed.segments:
            if segment.text and segment.chunks:
                probe.resolve_voice(segment.emotion, overrides, opts["default_emotion"], voices=voices)
    return {"characters": parsed.total_chars, "segments": len(parsed.segments), "chunks": parsed.chunk_count}


# ---------------------------------------------------------------------------
# Aksi
# ---------------------------------------------------------------------------


@dataclass
class JobOutcome:
    """Hasil ``run_job``: ``output`` JSON-safe (tanpa audio_base64) + byte MP3 (khusus tts sukses)."""

    output: dict[str, Any]
    mp3: bytes | None = None

    @property
    def ok(self) -> bool:
        return "error" not in self.output


def _run_tts(
    job_id: str,
    request: dict[str, Any],
    started: float,
    should_cancel: Callable[[], bool] | None,
    progress: ProgressCallback | None,
    cancel_before_encode: Callable[[], bool] | None = None,
) -> tuple[dict[str, Any], bytes]:
    """``should_cancel`` dicek sebelum mulai & sebelum setiap chunk (juga sebelum ulang chunk);
    ``cancel_before_encode`` dicek setelah semua chunk selesai, tepat sebelum encode MP3."""
    global JOBS_HANDLED
    opts = request["options"]
    warnings: list[str] = []
    if should_cancel is not None and should_cancel():
        raise tts_engine.JobCancelledError("Job dibatalkan sebelum diproses.")
    t_engine = time.perf_counter()
    engine = get_engine()
    engine_wait_sec = time.perf_counter() - t_engine
    with _STATE_LOCK:
        cold_start = JOBS_HANDLED == 0
        JOBS_HANDLED += 1
        jobs_handled = JOBS_HANDLED
    tmp_dir = _make_job_tmp_dir()
    try:
        overrides = tts_engine.decode_inline_voices(request["voices_inline"], tmp_dir)
        for profile in overrides.values():
            warnings.extend(profile.warnings)

        lexicon = _load_lexicon(opts, warnings)
        default_emotion = opts["default_emotion"]
        known = set(engine.available_voice_names()) | set(overrides) | set(script_parser.DEFAULT_EMOTIONS)
        t_parse = time.perf_counter()
        parsed = _parse_request(request, known, lexicon)
        parse_sec = time.perf_counter() - t_parse
        warnings.extend(parsed.warnings)

        _check_limits(parsed, opts)
        # MB desimal (1 MB = 1.000.000 byte), dihitung atas ukuran base64 seperti versi GPU.
        max_output_bytes = int(opts["max_output_mb"] * 1_000_000)
        logger.info(
            "Job %s: %d karakter, %d segmen, %d chunk.",
            job_id, parsed.total_chars, len(parsed.segments), parsed.chunk_count,
        )

        engine.reset_peak_memory()
        t_tts = time.perf_counter()
        result = engine.synthesize(
            parsed.segments,
            tts_engine.SynthesisOptions(
                cfg_value=opts["cfg_value"],
                inference_timesteps=opts["inference_timesteps"],
                crossfade_ms=opts["crossfade_ms"],
                trim_silence=opts["trim_silence"],
                seed=opts["seed"],
                clone_mode=opts["clone_mode"],
                quality_retries=opts["quality_retries"],
            ),
            voice_overrides=overrides,
            default_emotion=default_emotion,
            progress=progress,
            should_cancel=should_cancel,
        )
        tts_sec = time.perf_counter() - t_tts
        warnings.extend(result.warnings)
        if cancel_before_encode is not None and cancel_before_encode():
            raise tts_engine.JobCancelledError("Job dibatalkan sebelum encode MP3.")

        t_post = time.perf_counter()
        pcm, sr_out, loudness = audio_utils.normalize_loudness(
            result.audio,
            result.sample_rate,
            target_lufs=opts["target_lufs"],
            true_peak_db=opts["true_peak_db"],
            out_sr=opts["output_sample_rate"],
        )
        if loudness.get("mode") == "peak_fallback" and loudness.get("reason"):
            warnings.append(str(loudness["reason"]))

        info = engine.info()
        response: dict[str, Any] = {
            "status": "success",
            "output_name": request["output_name"],
            "audio_format": "mp3",
            "mime_type": "audio/mpeg",
            "bitrate": opts["mp3_bitrate"],
            "sample_rate": int(sr_out),
            "channels": 1,
            "duration_sec": round(audio_utils.duration_sec(pcm, sr_out), 3),
            "size_bytes": 0,
        }
        if opts["return_timeline"]:
            response["segments"] = result.timeline
        response.update(
            {
                "stats": result.stats,
                "loudness": loudness,
                "warnings": [],
                "timings": {},
                "engine": {
                    key: info.get(key)
                    for key in ("engine", "model_id", "revision", "dtype", "device", "threads", "sample_rate",
                                "load_sec", "low_memory", "low_memory_scope", "max_length")
                },
                "worker": {"hostname": _hostname(), "cold_start": cold_start, "jobs_handled": jobs_handled},
            }
        )
        response["engine"]["peak_ram_mb"] = engine.peak_memory_mb()

        requested_bitrate = opts["mp3_bitrate"]
        mp3: bytes | None = None
        for bitrate in _bitrate_ladder(requested_bitrate):
            candidate = audio_utils.encode_mp3(pcm, sr_out, bitrate=bitrate)
            response["bitrate"] = bitrate
            response["size_bytes"] = len(candidate)
            response["warnings"] = _dedupe(warnings)
            meta_bytes = len(json.dumps(_json_safe(response), allow_nan=False))
            if _b64_len(len(candidate)) + meta_bytes + _JSON_HEADROOM <= max_output_bytes:
                mp3 = candidate
                if bitrate != requested_bitrate:
                    warnings.append(
                        f"Bitrate MP3 diturunkan dari {requested_bitrate} ke {bitrate} agar output muat di batas "
                        f"{opts['max_output_mb']:g} MB."
                    )
                break
        if mp3 is None:
            raise InputError(
                f"Audio hasil ({response['duration_sec'] / 60:.1f} menit) terlalu besar untuk batas output "
                f"{opts['max_output_mb']:g} MB bahkan pada 48 kbps. Pecah naskah menjadi beberapa job atau naikkan "
                "max_output_mb."
            )
        postprocess_sec = time.perf_counter() - t_post
        response["warnings"] = _dedupe(warnings)
        response["timings"] = {
            "engine_wait_sec": round(engine_wait_sec, 3),
            "parse_sec": round(parse_sec, 3),
            "tts_sec": round(tts_sec, 3),
            "postprocess_sec": round(postprocess_sec, 3),
            "total_sec": round(time.perf_counter() - started, 3),
        }
        safe = _json_safe(response)
        json.dumps(safe, allow_nan=False)
        logger.info(
            "TTS selesai: %s | %.1f s audio | %s | %d byte | %d chunk | tts %.1f s | RTF %s | puncak RAM %s MB",
            request["output_name"], response["duration_sec"], response["bitrate"], response["size_bytes"],
            result.stats.get("chunks", 0), tts_sec, result.stats.get("rtf"), response["engine"]["peak_ram_mb"],
        )
        return safe, mp3
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _info_action(action: str) -> dict[str, Any]:
    """warmup (memuat / menunggu model), health & list_voices (tidak memuat dan tidak menunggu model)."""
    if action == "list_voices":
        registry = _voice_registry()
        voices = registry.scan()
        return _json_safe(
            {
                "status": "ok",
                "voices_dir": str(registry.voices_dir),
                "voices": [profile.to_dict() for profile in voices.values()],
                "warnings": registry.scan_warnings,
            }
        )
    engine = get_engine() if action == "warmup" else ENGINE
    if engine is None:  # health saat model belum siap
        state = engine_state()
        if state["state"] == "error":
            raise tts_engine.TTSEngineError(f"Model gagal dimuat: {state['error']}")
        registry = _voice_registry()
        voices = registry.scan()
        if state["state"] == "loading":
            message = "Model sedang dimuat (di CPU bisa beberapa menit)."
        else:
            message = "Model belum dimuat."
        if "default" not in voices:
            message += " PERHATIAN: suara 'default' belum ada di folder suara."
        return _json_safe(
            {
                "status": state["state"],
                "message": message,
                "engine": None,
                "engine_load_sec": None,
                "voices": sorted(voices),
                "voice_warnings": registry.scan_warnings,
                "storage": tts_engine.STORAGE.to_dict(),
                "memory": tts_engine.memory_snapshot(),
                "jobs_handled": JOBS_HANDLED,
                "worker": {"hostname": _hostname()},
            }
        )
    voices = engine.registry.scan()
    message = "Model sudah dimuat dan siap dipakai." if action == "warmup" else "Sehat: model sudah dimuat."
    if "default" not in voices:
        message += " PERHATIAN: suara 'default' belum ada di folder suara."
    return _json_safe(
        {
            "status": "warm" if action == "warmup" else "ok",
            "message": message,
            "engine": engine.info(),
            "engine_load_sec": round(ENGINE_LOAD_SEC, 2) if ENGINE_LOAD_SEC is not None else None,
            "voices": sorted(voices),
            "voice_warnings": engine.registry.scan_warnings,
            "storage": tts_engine.STORAGE.to_dict(),
            "memory": tts_engine.memory_snapshot(),
            "jobs_handled": JOBS_HANDLED,
            "worker": {"hostname": _hostname()},
        }
    )


def run_job(
    job: dict,
    *,
    cancel_event: threading.Event | None = None,
    progress: ProgressCallback | None = None,
    stop_event: threading.Event | None = None,
) -> JobOutcome:
    """Proses satu job secara sinkron di thread pemanggil. Tidak pernah raise (kecuali KeyboardInterrupt).

    ``cancel_event.set()`` dari thread lain menghentikan sintesis di batas chunk berikutnya (error_type
    'cancelled'); bila datang saat semua chunk sudah selesai, encode MP3 juga dibatalkan. ``stop_event``
    (server berhenti) hanya dicek sebelum setiap chunk: bila semua chunk sudah selesai, hasilnya tetap
    di-encode dan dikembalikan. ``progress(done, total)`` diteruskan apa adanya ke ``engine.synthesize`` (tanpa
    throttle): sekali ``(0, total)`` sebelum chunk pertama, lalu setiap chunk selesai. Hanya satu job tts
    berjalan pada satu waktu (job lain menunggu).
    """
    started = time.perf_counter()
    job = job if isinstance(job, dict) else {}
    job_id = str(job.get("id") or "?")
    cancel_requested = cancel_event.is_set if cancel_event is not None else None
    should_cancel: Callable[[], bool] | None = cancel_requested
    if stop_event is not None:

        def stop_or_cancel() -> bool:
            return stop_event.is_set() or (cancel_requested is not None and cancel_requested())

        should_cancel = stop_or_cancel
    ran_tts = False
    try:
        request = validate_job_input(job.get("input"))
        if request["action"] != "tts":
            return JobOutcome(output=_info_action(request["action"]))
        ran_tts = True
        with _SYNTH_LOCK:
            output, mp3 = _run_tts(job_id, request, started, should_cancel, progress, cancel_requested)
        return JobOutcome(output=output, mp3=mp3)
    except (InputError, script_parser.ScriptParseError, tts_engine.InvalidVoiceError) as exc:
        return JobOutcome(output=_error(str(exc), "invalid_input"))
    except tts_engine.VoiceNotFoundError as exc:
        return JobOutcome(output=_error(str(exc), "voice_not_found"))
    except tts_engine.JobCancelledError as exc:
        logger.warning("Job %s dihentikan: %s", job_id, exc)
        return JobOutcome(output=_error(str(exc), "cancelled"))
    except tts_engine.TTSEngineError as exc:
        return JobOutcome(output=_error(str(exc), "tts_engine_error"))
    except audio_utils.AudioProcessingError as exc:
        return JobOutcome(output=_error(str(exc), "audio_processing_error"))
    except Exception as exc:  # noqa: BLE001
        logger.exception("Kesalahan internal pada job %s", job_id)
        message = f"Kesalahan internal: {type(exc).__name__}: {exc}"
        if tts_engine.is_memory_error(exc):
            message += f" RAM tidak cukup. {tts_engine.MEMORY_HINT}"
        return JobOutcome(output=_error(message, "internal_error"))
    finally:
        if ran_tts:
            engine = ENGINE
            if engine is not None:
                try:
                    engine.release_memory()
                except Exception:  # noqa: BLE001
                    logger.debug("release_memory gagal", exc_info=True)
        logger.info("Job %s selesai dalam %.2f s", job_id, time.perf_counter() - started)


def handle_job(
    job: dict,
    cancel_event: threading.Event | None = None,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Seperti handler versi GPU: dict sukses DENGAN ``audio_base64`` atau dict error. Tidak raise."""
    outcome = run_job(job, cancel_event=cancel_event, progress=progress)
    output = dict(outcome.output)
    if outcome.mp3 is not None:
        output["audio_base64"] = base64.b64encode(outcome.mp3).decode("ascii")
    return output
