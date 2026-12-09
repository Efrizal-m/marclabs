"""Entrypoint RunPod Serverless: naskah Bahasa Indonesia -> VoxCPM2 (voice cloning) -> MP3 mono base64.

Alur satu job (satu video = satu panggilan API = satu cold start):
    validasi input -> parse tag emosi/jeda + normalisasi teks -> sintesis per chunk (model sudah
    hangat di VRAM) -> trim + jeda + crossfade -> normalisasi loudness (EBU R128, 2-pass) ->
    MP3 mono via ffmpeg (bitrate turun otomatis bila payload melebihi batas RunPod) -> base64.

Model dimuat SEKALI di ``main()`` sebelum worker menerima job (warm loading, di luar handler):
semua chunk/segmen dalam satu job dan job-job berikutnya di worker yang sama memakai bobot yang
sudah ada di GPU. Tidak dimuat saat import supaya aman untuk proses anak (heartbeat RunPod) dan
pengujian.

Threading: SDK RunPod menjalankan handler di event loop asyncio. Handler di sini ``async`` dan
menyerahkan seluruh pekerjaan GPU ke SATU thread khusus (thread yang sama yang memuat & meng-compile
model — CUDA graph torch.compile tidak boleh dipakai lintas thread). Event loop tetap bebas sehingga
``/cancel`` dan execution timeout benar-benar menghentikan sintesis di batas chunk berikutnya.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import json
import logging
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

import audio_utils
import script_parser
import tts_engine  # mengatur env cache (HF_HOME, dll.) ke /runpod-volume sebelum torch di-import


def _normalize_runpod_log_level() -> None:
    """SDK RunPod hanya menerima NOTSET/TRACE/DEBUG/INFO/WARN/ERROR (bukan 'WARNING')."""
    raw = os.environ.get("RUNPOD_LOG_LEVEL")
    if raw is None:
        return
    value = raw.strip().upper()
    value = {"WARNING": "WARN", "CRITICAL": "ERROR", "FATAL": "ERROR"}.get(value, value)
    if value not in ("NOTSET", "TRACE", "DEBUG", "INFO", "WARN", "ERROR"):
        value = "INFO"
    os.environ["RUNPOD_LOG_LEVEL"] = value


_normalize_runpod_log_level()

try:
    import runpod
except ImportError:  # pragma: no cover - hanya terjadi di lingkungan uji tanpa SDK
    runpod = None

_LOG_LEVEL = getattr(logging, os.environ.get("LOG_LEVEL", "INFO").strip().upper(), logging.INFO)
logging.basicConfig(
    level=_LOG_LEVEL if isinstance(_LOG_LEVEL, int) else logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("tts.handler")

ENGINE: tts_engine.BaseTTSEngine | None = None
ENGINE_ERROR: str | None = None
ENGINE_LOAD_SEC: float | None = None
JOBS_HANDLED: int = 0
_ENGINE_ATTEMPTED = False
# Satu thread untuk SEMUA pekerjaan GPU (muat model, compile, sintesis) — dibuat lazy saat submit.
_GPU_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts-gpu")

ACTIONS = ("tts", "warmup", "list_voices", "health")
BITRATES = ("48k", "64k", "96k", "128k", "160k", "192k")
OUTPUT_SAMPLE_RATES = (24000, 44100, 48000)
_TOP_LEVEL_KEYS = ("action", "script", "text", "segments", "output_name", "voices_inline", "options", "voice_id")
_MAX_WARNINGS = 100
_JSON_HEADROOM = 4096


class InputError(ValueError):
    """Input job tidak valid (pesan berbahasa Indonesia)."""


# ---------------------------------------------------------------------------
# Engine (warm loading)
# ---------------------------------------------------------------------------


def init_engine() -> None:
    """Muat engine TTS sekali per worker; kegagalan dicatat di ENGINE_ERROR."""
    global ENGINE, ENGINE_ERROR, ENGINE_LOAD_SEC, _ENGINE_ATTEMPTED
    _ENGINE_ATTEMPTED = True
    started = time.perf_counter()
    try:
        ENGINE = tts_engine.create_engine_from_env()
        ENGINE_ERROR = None
        ENGINE_LOAD_SEC = time.perf_counter() - started
        logger.info("Engine '%s' siap dalam %.1f s.", ENGINE.engine_name, ENGINE_LOAD_SEC)
        try:
            ENGINE.registry.scan()
        except Exception:  # noqa: BLE001 - registri suara tidak boleh menggagalkan startup
            logger.exception("Gagal memindai folder suara.")
        try:
            ENGINE.catalog.load()
        except tts_engine.VoiceCatalogError:
            pass  # sudah dicatat di log; job TTS akan menjawab voice_catalog_error sampai file diperbaiki
        except Exception:  # noqa: BLE001
            logger.exception("Gagal memuat katalog suara.")
    except Exception as exc:  # noqa: BLE001
        ENGINE = None
        ENGINE_ERROR = f"{type(exc).__name__}: {exc}"
        logger.exception("Gagal memuat engine TTS: %s", ENGINE_ERROR)


def get_engine() -> tts_engine.BaseTTSEngine:
    """Engine yang sudah dimuat (lazy init bila belum pernah dicoba)."""
    if ENGINE is None and not _ENGINE_ATTEMPTED:
        init_engine()
    if ENGINE is None:
        raise tts_engine.TTSEngineError(f"Model gagal dimuat: {ENGINE_ERROR}", refresh_worker=True)
    return ENGINE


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
    except (TypeError, ValueError):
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


def _option_specs() -> dict[str, tuple[str, Any, Any, Any]]:
    """Spesifikasi opsi: key -> (jenis, batas bawah / pilihan, batas atas, default)."""
    return {
        "default_emotion": ("emotion", None, None, _env_str("TTS_DEFAULT_EMOTION", "default")),
        "normalize_text": ("bool", None, None, True),
        "lexicon": ("lexicon", None, None, {}),
        "max_chars_per_chunk": ("int", 60, 600, _env_number("MAX_CHARS_PER_CHUNK", 200, 60, 600, int)),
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
        "max_output_mb": ("number", 1.0, 19.5, _env_number("MAX_OUTPUT_MB", 9.5, 1.0, 19.5)),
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


def _normalize_voice_id(value: Any) -> str | None:
    """``voice_id`` (id atau nama pembicara) -> teks tanpa spasi di tepi, kapitalisasi dipertahankan (pencocokan
    ke katalog tidak peduli kapitalisasi); kosong/None -> None (pembicara default katalog)."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise InputError("'voice_id' harus berupa id atau nama pembicara (mis. \"kPqRzXaB\" atau \"efrizal1\").")
    key = script_parser.canonical_speaker(value)
    if not tts_engine.SPEAKER_KEY_RE.fullmatch(key):
        raise InputError(f"'voice_id' tidak valid ({value!r}); pakai huruf, angka, '-' atau '_' (maks. 64).")
    return key


def validate_job_input(raw: Any) -> dict[str, Any]:
    """Validasi & normalisasi ``job["input"]``. Raise InputError dengan pesan yang jelas."""
    if raw is None:
        raise InputError("Field 'input' wajib diisi (objek JSON).")
    if not isinstance(raw, dict):
        raise InputError("'input' harus berupa objek JSON.")
    unknown = sorted(set(raw) - set(_TOP_LEVEL_KEYS))
    if unknown:
        raise InputError(f"Field input tidak dikenal: {', '.join(unknown)}. Field yang didukung: {', '.join(_TOP_LEVEL_KEYS)}.")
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
    request["voice_id"] = _normalize_voice_id(raw.get("voice_id"))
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
    """Pastikan output bisa di-serialize RunPod (json.dumps allow_nan=False)."""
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


def _error(message: str, error_type: str, refresh: bool = False) -> dict[str, Any]:
    result: dict[str, Any] = {"error": message, "error_type": error_type}
    if refresh:
        result["refresh_worker"] = True
    return result


def _make_progress(job: dict) -> Callable[[int, int], None] | None:
    """Callback progres (maks. 1 update per 5 detik) — hanya aktif di RunPod sungguhan."""
    if runpod is None or not os.environ.get("RUNPOD_WEBHOOK_GET_JOB"):
        return None
    state = {"last": 0.0}

    def report(done: int, total: int) -> None:
        now = time.monotonic()
        if done < total and now - state["last"] < 5.0:
            return
        state["last"] = now
        try:
            runpod.serverless.progress_update(job, {"stage": "tts", "done": done, "total": total})
        except Exception:  # noqa: BLE001 - progres tidak boleh menggagalkan job
            logger.debug("progress_update gagal", exc_info=True)

    return report


# ---------------------------------------------------------------------------
# Aksi
# ---------------------------------------------------------------------------


def _handle_tts(
    job: dict,
    request: dict[str, Any],
    started: float,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    global JOBS_HANDLED
    opts = request["options"]
    warnings: list[str] = []
    engine = get_engine()
    cold_start = JOBS_HANDLED == 0
    JOBS_HANDLED += 1
    catalog = engine.catalog
    job_speaker = catalog.resolve(request["voice_id"])
    tmp_dir = tempfile.mkdtemp(prefix="tts-job-")
    try:
        overrides = tts_engine.decode_inline_voices(request["voices_inline"], tmp_dir)
        for profile in overrides.values():
            warnings.extend(profile.warnings)

        lexicon: dict[str, str] = {}
        try:
            lexicon.update(script_parser.load_lexicon_file(tts_engine.STORAGE.lexicon_path))
        except script_parser.ScriptParseError as exc:
            warnings.append(f"Leksikon di volume diabaikan: {exc}")
        lexicon.update(opts["lexicon"])

        default_emotion = opts["default_emotion"]
        known = set(overrides) | set(script_parser.DEFAULT_EMOTIONS)
        for speaker in catalog.speakers():
            known |= speaker.registry.names()
        config = script_parser.ParserConfig(
            default_emotion=default_emotion,
            known_emotions=known,
            normalize=opts["normalize_text"],
            lexicon=lexicon or None,
            max_chars_per_chunk=opts["max_chars_per_chunk"],
            sentence_pause=opts["sentence_pause"],
            clause_pause=opts["clause_pause"],
            paragraph_pause=opts["paragraph_pause"],
            max_pause=float(_env_number("MAX_PAUSE_SEC", 10.0, 0.0, 60.0)),
        )
        t_parse = time.perf_counter()
        if "script" in request:
            parsed = script_parser.parse_tagged_script(request["script"], config)
        else:
            parsed = script_parser.parse_segments(request["segments"], config)
        parse_sec = time.perf_counter() - t_parse
        warnings.extend(parsed.warnings)
        # Semua pembicara dari tag [suara: ...] harus ada di katalog SEBELUM GPU dipakai.
        speakers: dict[str | None, tts_engine.SpeakerVoice] = {None: job_speaker}
        for tag_speaker in parsed.speakers:
            speakers[tag_speaker] = catalog.resolve(tag_speaker)

        max_chars = int(_env_number("MAX_SCRIPT_CHARS", 20000, 100, 1_000_000, int))
        if parsed.total_chars > max_chars:
            raise InputError(
                f"Naskah terlalu panjang: {parsed.total_chars} karakter (maksimal {max_chars}). "
                "Pecah menjadi beberapa job."
            )
        # MB desimal (1 MB = 1.000.000 byte) agar selalu di bawah batas RunPod 10/20 MB.
        max_output_bytes = int(opts["max_output_mb"] * 1_000_000)
        estimated_sec = parsed.total_chars / 13.0 + parsed.total_pause
        if estimated_sec * 6000.0 * 4.0 / 3.0 > max_output_bytes * 1.25:
            raise InputError(
                f"Naskah terlalu panjang untuk satu payload RunPod (perkiraan audio ±{estimated_sec / 60:.1f} menit, "
                f"batas output {opts['max_output_mb']:g} MB). Pecah naskah menjadi beberapa job, atau pakai mode "
                "runsync (batas 20 MB)."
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
            progress=_make_progress(job),
            should_cancel=should_cancel,
            speakers=speakers,
        )
        tts_sec = time.perf_counter() - t_tts
        warnings.extend(result.warnings)
        if should_cancel is not None and should_cancel():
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
            "voice_id": job_speaker.id,
            "voice_name": job_speaker.name,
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
                    for key in ("engine", "model_id", "revision", "dtype", "optimize", "device", "gpu_name",
                                "sample_rate", "load_sec")
                },
                "worker": {"cold_start": cold_start, "jobs_handled": JOBS_HANDLED},
            }
        )
        response["engine"]["peak_vram_mb"] = engine.peak_memory_mb()

        requested_bitrate = opts["mp3_bitrate"]
        encoded: str | None = None
        for bitrate in _bitrate_ladder(requested_bitrate):
            mp3 = audio_utils.encode_mp3(pcm, sr_out, bitrate=bitrate)
            candidate = base64.b64encode(mp3).decode("ascii")
            response["bitrate"] = bitrate
            response["size_bytes"] = len(mp3)
            response["warnings"] = _dedupe(warnings)
            meta_bytes = len(json.dumps(_json_safe(response), allow_nan=False))
            if len(candidate) + meta_bytes + _JSON_HEADROOM <= max_output_bytes:
                encoded = candidate
                if bitrate != requested_bitrate:
                    warnings.append(
                        f"Bitrate MP3 diturunkan dari {requested_bitrate} ke {bitrate} agar output muat di batas "
                        f"{opts['max_output_mb']:g} MB."
                    )
                break
        if encoded is None:
            raise InputError(
                f"Audio hasil ({response['duration_sec'] / 60:.1f} menit) terlalu besar untuk batas output "
                f"{opts['max_output_mb']:g} MB bahkan pada 48 kbps. Pecah naskah menjadi beberapa job atau pakai "
                "mode runsync (batas 20 MB)."
            )
        postprocess_sec = time.perf_counter() - t_post
        response["audio_base64"] = encoded
        response["warnings"] = _dedupe(warnings)
        response["timings"] = {
            "parse_sec": round(parse_sec, 3),
            "tts_sec": round(tts_sec, 3),
            "postprocess_sec": round(postprocess_sec, 3),
            "total_sec": round(time.perf_counter() - started, 3),
        }
        safe = _json_safe(response)
        json.dumps(safe, allow_nan=False)
        logger.info(
            "TTS selesai: %s | %.1f s audio | %s | %d byte | %d chunk | tts %.1f s",
            request["output_name"], response["duration_sec"], response["bitrate"], response["size_bytes"],
            result.stats.get("chunks", 0), tts_sec,
        )
        return safe
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _catalog_summary(engine: tts_engine.BaseTTSEngine) -> tuple[dict[str, Any], tts_engine.SpeakerVoice | None]:
    """Ringkasan katalog pembicara untuk list_voices/health (tidak pernah raise karena katalog rusak)."""
    catalog = engine.catalog
    error = catalog.error
    if error is not None:
        return {
            "mode": "error",
            "path": str(catalog.path),
            "default_voice_id": None,
            "speakers": [],
            "warnings": [],
            "error": error,
        }, None
    default = catalog.default_speaker()
    return {
        "mode": "legacy" if catalog.is_legacy() else "catalog",
        "path": str(catalog.path),
        "default_voice_id": default.id,
        "speakers": [speaker.to_dict() for speaker in catalog.speakers()],
        "warnings": catalog.warnings,
        "error": None,
    }, default


def _handle_info_action(action: str, voice_id: str | None = None) -> dict[str, Any]:
    engine = get_engine()
    summary, default = _catalog_summary(engine)
    if action == "list_voices":
        selected = engine.catalog.resolve(voice_id) if voice_id is not None else default
        registry = selected.registry if selected is not None else None
        voices = registry.scan() if registry is not None else {}
        return _json_safe(
            {
                "status": "ok",
                "voice_id": selected.id if selected is not None else None,
                "voice_name": selected.name if selected is not None else None,
                "voices_dir": str(registry.voices_dir if registry is not None else engine.registry.voices_dir),
                "voices": [profile.to_dict() for profile in voices.values()],
                "warnings": registry.scan_warnings if registry is not None else [],
                "default_voice_id": summary["default_voice_id"],
                "catalog_mode": summary["mode"],
                "catalog": summary["speakers"],
                "catalog_warnings": summary["warnings"],
                "catalog_error": summary["error"],
            }
        )
    registry = default.registry if default is not None else engine.registry
    voices = registry.scan()
    message = "Model sudah dimuat dan siap dipakai." if action == "warmup" else "Worker sehat."
    if summary["error"]:
        message += " PERHATIAN: katalog suara (catalog.json) tidak valid; job TTS ditolak sampai diperbaiki."
    elif "default" not in voices:
        message += " PERHATIAN: suara 'default' belum ada di folder suara."
    return _json_safe(
        {
            "status": "warm" if action == "warmup" else "ok",
            "message": message,
            "engine": engine.info(),
            "engine_load_sec": round(ENGINE_LOAD_SEC, 2) if ENGINE_LOAD_SEC is not None else None,
            "voices": sorted(voices),
            "voice_warnings": registry.scan_warnings,
            "catalog": {
                "mode": summary["mode"],
                "default_voice_id": summary["default_voice_id"],
                "speakers": [
                    {"id": sp["id"], "name": sp["name"], "styles": sp["styles"]} for sp in summary["speakers"]
                ],
                "warnings": summary["warnings"],
                "error": summary["error"],
            },
            "storage": tts_engine.STORAGE.to_dict(),
            "jobs_handled": JOBS_HANDLED,
        }
    )


def handle_job(job: dict, cancel_event: threading.Event | None = None) -> dict[str, Any]:
    """Proses satu job secara sinkron. Selalu mengembalikan dict (error -> {"error": ...}), tidak raise.

    Di produksi dijalankan di thread GPU oleh ``handler``; unit test memanggilnya langsung.
    """
    started = time.perf_counter()
    job = job if isinstance(job, dict) else {}
    job_id = job.get("id", "?")
    should_cancel = cancel_event.is_set if cancel_event is not None else None
    try:
        request = validate_job_input(job.get("input"))
        if request["action"] == "tts":
            return _handle_tts(job, request, started, should_cancel)
        return _handle_info_action(request["action"], request.get("voice_id"))
    except (InputError, script_parser.ScriptParseError, tts_engine.InvalidVoiceError) as exc:
        return _error(str(exc), "invalid_input")
    except tts_engine.VoiceCatalogError as exc:
        return _error(str(exc), "voice_catalog_error")
    except tts_engine.VoiceNotFoundError as exc:
        return _error(str(exc), "voice_not_found")
    except tts_engine.JobCancelledError as exc:
        logger.warning("Job %s dihentikan: %s", job_id, exc)
        return _error(str(exc), "cancelled")
    except tts_engine.TTSEngineError as exc:
        return _error(str(exc), "tts_engine_error", refresh=exc.refresh_worker)
    except audio_utils.AudioProcessingError as exc:
        return _error(str(exc), "audio_processing_error")
    except Exception as exc:  # noqa: BLE001
        logger.exception("Kesalahan internal pada job %s", job_id)
        fatal = (
            "OutOfMemoryError" in type(exc).__name__
            or "out of memory" in str(exc).lower()
            or tts_engine.is_fatal_cuda_error(exc)
        )
        return _error(f"Kesalahan internal: {type(exc).__name__}: {exc}", "internal_error", refresh=fatal)
    finally:
        if ENGINE is not None:
            try:
                ENGINE.release_memory()
            except Exception:  # noqa: BLE001
                logger.debug("release_memory gagal", exc_info=True)
        logger.info("Job %s selesai dalam %.2f s", job_id, time.perf_counter() - started)


async def handler(job: dict) -> dict[str, Any]:
    """Handler RunPod (async). Pekerjaan GPU berjalan di thread khusus; event loop SDK tetap bebas.

    Bila job dibatalkan (/cancel, execution timeout), SDK membatalkan task ini -> ``cancel_event``
    diset -> sintesis berhenti sebelum chunk berikutnya sehingga GPU tidak terus ditagih.
    """
    cancel_event = threading.Event()
    loop = asyncio.get_running_loop()
    future = loop.run_in_executor(_GPU_EXECUTOR, handle_job, job, cancel_event)
    try:
        return await future
    except asyncio.CancelledError:
        cancel_event.set()
        job_id = job.get("id", "?") if isinstance(job, dict) else "?"
        logger.warning("Job %s dibatalkan; sintesis berhenti di batas chunk berikutnya.", job_id)
        raise


def main() -> None:
    if runpod is None:
        raise SystemExit("Paket 'runpod' belum terpasang (pip install runpod).")
    # Warm loading di thread GPU yang sama dengan sintesis (wajib untuk CUDA graph torch.compile).
    _GPU_EXECUTOR.submit(init_engine).result()
    runpod.serverless.start({"handler": handler})


if __name__ == "__main__":
    main()
