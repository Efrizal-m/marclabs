"""Engine TTS versi CPU: VoxCPM2 (openbmb/VoxCPM2, Apache-2.0) + registry suara referensi + perakitan audio.

Target: VPS Linux tanpa GPU (mis. 4 vCPU, RAM 8 GB + swap) dan WSL2 di laptop. Isi modul:
- Saat import, SEBELUM numpy/torch di-import: ``OMP_NUM_THREADS`` dan ``MKL_NUM_THREADS`` diisi dari
  ``TORCH_NUM_THREADS`` (default: semua CPU yang boleh dipakai proses ini) bila belum diset pengguna.
- ``configure_storage()``: semua data di ``DATA_DIR`` (default ``<folder modul ini>/data``): ``voices/``,
  ``lexicon.json``, ``hf-cache/`` (cache Hugging Face), ``jobs/`` (server), ``tmp/``, ``engine.lock``.
- ``VoiceRegistry``: membaca pasangan ``<nama>.wav`` + ``<nama>.txt``; aman dipanggil dari thread HTTP
  saat worker sedang sintesis.
- ``VoxCPMEngine``: memuat model SEKALI di CPU (bfloat16, tanpa torch.compile). Sebelum mengunduh/memuat:
  kunci ``DATA_DIR/engine.lock`` supaya model tidak dimuat dua kali (mis. server.py dan tts_cli.py
  bersamaan) dan cek RAM + swap dari ``/proc/meminfo``. Prompt cache per suara + ``torch.inference_mode()``.
- Mode hemat RAM (``LOW_MEMORY=1``, untuk VPS RAM 6 GB): setelah model dimuat, bobot ``nn.Linear`` di
  ``base_lm`` + ``residual_lm`` (``LOW_MEMORY_SCOPE=all``: juga ``feat_encoder`` + ``feat_decoder``) diubah ke
  int8 (modul ``int8_quant``), cache KV dikecilkan (``VOXCPM_MAX_LENGTH``, default 2048), dan potongan teks
  default 120 karakter (pipeline). Puncak RAM saat memuat tidak berubah, jadi swap tetap wajib.
- ``FakeEngine``: audio sintetis deterministik untuk menguji pipeline tanpa model.
- ``BaseTTSEngine.synthesize``: sintesis per chunk, trim hening, sisip jeda, crossfade, timeline.

torch, huggingface_hub, dan voxcpm hanya di-import secara lazy di dalam ``VoxCPMEngine``.
"""

from __future__ import annotations

import base64
import binascii
import ctypes
import functools
import gc
import hashlib
import json
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows (kunci engine jadi no-op)
    fcntl = None  # type: ignore[assignment]

logger = logging.getLogger("tts.engine")

# ---------------------------------------------------------------------------
# Thread CPU (harus diatur sebelum numpy / torch di-import)
# ---------------------------------------------------------------------------

_AUTO_ENV: dict[str, set[str]] = {}


def _set_env_default(name: str, value: str) -> None:
    """Seperti ``os.environ.setdefault``, tetapi nilai yang pernah diisi modul ini sendiri boleh diperbarui.

    Nilai yang diset pengguna (env asli / .env) tidak pernah ditimpa; nilai kosong dianggap belum diset.
    """
    current = os.environ.get(name)
    ours = _AUTO_ENV.setdefault(name, set())
    if current is None or not current.strip() or current in ours:
        os.environ[name] = value
        ours.add(value)


def usable_cpu_count() -> int:
    """Jumlah CPU yang boleh dipakai proses ini (menghormati taskset / cpuset container)."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def torch_num_threads() -> int:
    """Jumlah thread inferensi dari env ``TORCH_NUM_THREADS`` (default: semua CPU yang bisa dipakai)."""
    default = usable_cpu_count()
    raw = os.environ.get("TORCH_NUM_THREADS", "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("TORCH_NUM_THREADS=%r bukan bilangan bulat; memakai %d.", raw, default)
        return default
    if value < 1:
        logger.warning("TORCH_NUM_THREADS=%r harus >= 1; memakai %d.", raw, default)
        return default
    return value


def configure_thread_env(threads: int | None = None) -> int:
    """Isi ``OMP_NUM_THREADS`` & ``MKL_NUM_THREADS`` (bila belum diset pengguna). Return jumlah thread.

    Dipanggil saat modul di-import (sebelum torch di-import) dan lagi tepat sebelum model dimuat.
    """
    count = int(threads) if threads else torch_num_threads()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        _set_env_default(name, str(count))
    return count


configure_thread_env()

import numpy as np  # noqa: E402 - sengaja setelah env thread diatur
import soundfile as sf  # noqa: E402

import audio_utils  # noqa: E402
from script_parser import Segment, canonical_emotion, normalize_text_id  # noqa: E402

__all__ = [
    "DEFAULT_MODEL_ID",
    "DEFAULT_MODEL_REVISION",
    "DEFAULT_DATA_DIR",
    "StoragePaths",
    "STORAGE",
    "configure_storage",
    "reload_storage",
    "env_flag",
    "usable_cpu_count",
    "torch_num_threads",
    "configure_thread_env",
    "TTSEngineError",
    "VoiceNotFoundError",
    "InvalidVoiceError",
    "JobCancelledError",
    "EngineLockedError",
    "MEMORY_HINT",
    "LOW_MEMORY_SCOPES",
    "LOW_MEMORY_MAX_LENGTH",
    "LOW_MEMORY_MAX_CHARS",
    "MAX_LENGTH_RANGE",
    "low_memory_enabled",
    "low_memory_scope",
    "fast_matmul_enabled",
    "kv_max_length",
    "int8_kernel_child_check",
    "is_memory_error",
    "read_meminfo",
    "memory_snapshot",
    "required_memory_gb",
    "check_memory",
    "cpu_info",
    "peak_rss_mb",
    "reset_peak_rss",
    "release_process_memory",
    "EngineLock",
    "acquire_engine_lock",
    "release_engine_lock",
    "VOICE_NAME_RE",
    "AUDIO_EXTS",
    "CLONE_MODES",
    "VoiceProfile",
    "format_prompt_text",
    "load_voice_profile",
    "VoiceRegistry",
    "decode_inline_voices",
    "SynthesisOptions",
    "SynthesisResult",
    "ProgressCallback",
    "CHARS_PER_SEC",
    "resolve_cpu_dtype",
    "is_complete_model_dir",
    "resolve_model_dir",
    "prepare_model_dir",
    "BaseTTSEngine",
    "VoxCPMEngine",
    "FakeEngine",
    "create_engine_from_env",
]

DEFAULT_MODEL_ID = "openbmb/VoxCPM2"
DEFAULT_MODEL_REVISION = "7936080b41163874f38610f46f438e2c0757f9fd"
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"

# ---------------------------------------------------------------------------
# Konfigurasi penyimpanan (harus jalan sebelum huggingface_hub di-import)
# ---------------------------------------------------------------------------


def env_flag(name: str, default: bool) -> bool:
    """Baca env boolean: 1/true/yes/on vs 0/false/no/off (selain itu default)."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in ("1", "true", "yes", "on", "y"):
        return True
    if value in ("0", "false", "no", "off", "n"):
        return False
    logger.warning("Nilai env %s=%r tidak dikenal; memakai default %s.", name, raw, default)
    return default


def _env_float(name: str, default: float, low: float, high: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Env %s=%r bukan angka; memakai default %s.", name, raw, default)
        return default
    if not math.isfinite(value) or not low <= value <= high:
        logger.warning("Env %s=%r di luar rentang %s-%s; memakai default %s.", name, raw, low, high, default)
        return default
    return value


def _abs_path(raw: str) -> Path:
    return Path(os.path.abspath(os.path.expanduser(raw)))


@dataclass(frozen=True)
class StoragePaths:
    """Lokasi data versi CPU (semuanya di DATA_DIR, kecuali VOICES_DIR / LEXICON_PATH / HF_HOME diset)."""

    root: Path
    hf_home: Path
    voices_dir: Path
    lexicon_path: Path
    jobs_dir: Path
    tmp_dir: Path
    lock_path: Path

    @property
    def data_dir(self) -> Path:
        return self.root

    def ensure_dirs(self) -> None:
        """Buat folder DATA_DIR, voices/, dan tmp/ bila belum ada (gagal -> hanya dicatat di log).

        Cache HF dibuat sendiri oleh huggingface_hub saat model diunduh; jobs/ dibuat oleh server.
        """
        for directory in (self.root, self.voices_dir, self.tmp_dir):
            try:
                directory.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                logger.warning("Tidak bisa membuat folder %s: %s", directory, exc)

    def to_dict(self) -> dict:
        return {
            "data_dir": str(self.root),
            "hf_home": str(self.hf_home),
            "voices_dir": str(self.voices_dir),
            "lexicon_path": str(self.lexicon_path),
            "jobs_dir": str(self.jobs_dir),
            "tmp_dir": str(self.tmp_dir),
            "lock_path": str(self.lock_path),
        }


def configure_storage() -> StoragePaths:
    """Tentukan lokasi data dari env ``DATA_DIR`` / ``VOICES_DIR`` / ``LEXICON_PATH`` & set env cache HF.

    ``HF_HOME``, ``HF_HUB_CACHE``, dan ``HF_XET_CACHE`` hanya diisi bila belum diset pengguna. Fungsi ini
    tidak membuat folder (lihat ``StoragePaths.ensure_dirs``), jadi aman dipanggil saat import.
    """
    raw = os.environ.get("DATA_DIR", "").strip()
    root = _abs_path(raw) if raw else DEFAULT_DATA_DIR
    _set_env_default("HF_HOME", str(root / "hf-cache"))
    hf_home = _abs_path(os.environ["HF_HOME"])
    _set_env_default("HF_HUB_CACHE", str(hf_home / "hub"))
    _set_env_default("HF_XET_CACHE", str(hf_home / "xet"))
    voices_raw = os.environ.get("VOICES_DIR", "").strip()
    lexicon_raw = os.environ.get("LEXICON_PATH", "").strip()
    return StoragePaths(
        root=root,
        hf_home=hf_home,
        voices_dir=_abs_path(voices_raw) if voices_raw else root / "voices",
        lexicon_path=_abs_path(lexicon_raw) if lexicon_raw else root / "lexicon.json",
        jobs_dir=root / "jobs",
        tmp_dir=root / "tmp",
        lock_path=root / "engine.lock",
    )


STORAGE: StoragePaths = configure_storage()


def reload_storage() -> StoragePaths:
    """Baca ulang env (mis. setelah file .env dimuat setelah import) dan perbarui ``STORAGE``."""
    global STORAGE
    STORAGE = configure_storage()
    return STORAGE


# ---------------------------------------------------------------------------
# Error
# ---------------------------------------------------------------------------


class TTSEngineError(RuntimeError):
    """Kegagalan engine TTS.

    ``refresh_worker`` dipertahankan agar API sama dengan versi GPU; di versi CPU tidak dipakai.
    """

    def __init__(self, message: str, *, refresh_worker: bool = False) -> None:
        super().__init__(message)
        self.refresh_worker = bool(refresh_worker)


class VoiceNotFoundError(TTSEngineError):
    """Suara referensi (termasuk fallback 'default') tidak ditemukan."""


class InvalidVoiceError(TTSEngineError):
    """File/payload suara referensi tidak valid."""


class JobCancelledError(TTSEngineError):
    """Job dibatalkan (cancel di server atau Ctrl+C di CLI); sintesis dihentikan di batas chunk."""


class EngineLockedError(TTSEngineError):
    """Model sudah dimuat oleh proses lain yang memakai DATA_DIR yang sama."""


# ---------------------------------------------------------------------------
# Memori (RAM + swap) & CPU
# ---------------------------------------------------------------------------

GIB = 1024**3
LOW_RAM_GB = 7.0
# Ambang peringatan RAM fisik bila mode hemat RAM aktif (VPS 6 GB: MemTotal sekitar 5,8 GiB tidak diperingatkan).
LOW_MEMORY_RAM_GB = 5.0
DEFAULT_REQUIRED_GB = {"bfloat16": 11.5, "float32": 15.0}
MEMINFO_PATH = "/proc/meminfo"
MEMORY_HINT = (
    "Saran: tambah swap (mis. 8 GB, lihat README), tutup aplikasi lain, pakai VOXCPM_DTYPE=bfloat16, "
    "aktifkan mode hemat RAM (LOW_MEMORY=1), atau kecilkan max_chars_per_chunk."
)

# Mode hemat RAM (LOW_MEMORY=1)
LOW_MEMORY_SCOPES = ("lm", "all")
LOW_MEMORY_MAX_LENGTH = 2048  # default VOXCPM_MAX_LENGTH (cache KV) di mode hemat RAM; bawaan model 8192
LOW_MEMORY_MAX_CHARS = 120  # default max_chars_per_chunk di mode hemat RAM (normal 200)
# Rentang VOXCPM_MAX_LENGTH. Minimum 1024: posisi yang dibutuhkan ~= 2 x (detik referensi x 6,25) + 4 + token
# transkrip + token potongan + patch yang dihasilkan (6,25 per detik suara); 1024 cukup untuk referensi <= 30 detik
# dengan potongan 200 karakter. 32768 = max_position_embeddings VoxCPM2.
MAX_LENGTH_RANGE = (1024, 32768)
# Batas waktu uji kernel int8 di proses terpisah (mode hemat RAM, sebelum model dimuat).
INT8_SELFTEST_TIMEOUT_SEC = 120.0
# Awalan baris hasil ``int8_quant.py --selftest`` (= int8_quant.SELFTEST_MARKER; int8_quant butuh torch).
_SELFTEST_MARKER = "INT8_SELFTEST"


def low_memory_enabled() -> bool:
    """Env ``LOW_MEMORY`` (default 0): mode hemat RAM untuk VPS RAM 6 GB."""
    return env_flag("LOW_MEMORY", False)


def low_memory_scope() -> str:
    """Env ``LOW_MEMORY_SCOPE``: ``lm`` (default, base_lm + residual_lm) atau ``all`` (+ feat_encoder/decoder)."""
    raw = os.environ.get("LOW_MEMORY_SCOPE", "").strip().lower()
    if not raw:
        return "lm"
    if raw not in LOW_MEMORY_SCOPES:
        logger.warning("LOW_MEMORY_SCOPE=%r tidak dikenal (pakai lm atau all); memakai lm.", raw)
        return "lm"
    return raw


def fast_matmul_enabled() -> bool:
    """Env ``LOW_MEMORY_FAST_MATMUL`` (default 1). 0 = selalu dequantisasi on-the-fly (lebih lambat).

    Jalan keluar bila kernel int8 torch bermasalah di CPU tertentu (kernel hanya diuji di CPU AVX2). Dengan 1,
    kernel diuji dulu di proses terpisah sebelum model dimuat (``int8_kernel_child_check``).
    """
    return env_flag("LOW_MEMORY_FAST_MATMUL", True)


def kv_max_length(low_memory: bool | None = None) -> int | None:
    """Panjang cache KV model dari env ``VOXCPM_MAX_LENGTH`` (``MAX_LENGTH_RANGE``, 1024-32768).

    Kosong/tidak valid/di luar rentang -> 2048 bila mode hemat RAM aktif, selain itu None (bawaan model, 8192).
    ``low_memory=None`` membaca env ``LOW_MEMORY``.
    """
    if low_memory is None:
        low_memory = low_memory_enabled()
    default = LOW_MEMORY_MAX_LENGTH if low_memory else None
    raw = os.environ.get("VOXCPM_MAX_LENGTH", "").strip()
    if not raw:
        return default
    low, high = MAX_LENGTH_RANGE
    try:
        value = int(raw)
    except ValueError:
        logger.warning("VOXCPM_MAX_LENGTH=%r bukan bilangan bulat; memakai %s.", raw, default or "bawaan model")
        return default
    if not low <= value <= high:
        logger.warning(
            "VOXCPM_MAX_LENGTH=%r di luar rentang %d-%d; memakai %s.", raw, low, high, default or "bawaan model"
        )
        return default
    return value


def _signal_name(number: int) -> str:
    try:
        return signal.Signals(number).name
    except ValueError:
        return str(number)


def _selftest_result(stdout: str) -> dict | None:
    """Baris ``INT8_SELFTEST {json}`` terakhir dari keluaran ``int8_quant.py --selftest``; None bila tidak ada."""
    for line in reversed(stdout.splitlines()):
        marker, _, payload = line.strip().partition(" ")
        if marker != _SELFTEST_MARKER:
            continue
        try:
            result = json.loads(payload)
        except ValueError:
            return None
        return result if isinstance(result, dict) else None
    return None


def int8_kernel_child_check(timeout: float = INT8_SELFTEST_TIMEOUT_SEC) -> tuple[bool, str]:
    """Uji kernel int8 torch di PROSES TERPISAH (``python int8_quant.py --selftest``, bentuk produksi).

    Dipanggil sebelum model dimuat bila ``LOW_MEMORY=1`` dan ``LOW_MEMORY_FAST_MATMUL=1``. Crash kernel (segfault /
    SIGILL, mis. varian AVX512 yang belum pernah diuji) hanya mematikan proses uji, bukan server: return
    ``(False, alasan)`` untuk sinyal, timeout, exit selain 0, atau keluaran yang tidak dikenali; ``(True, ringkasan)``
    bila lulus (atau bila jalur cepat memang tidak dipakai di CPU ini).
    """
    script = Path(__file__).resolve().parent / "int8_quant.py"
    try:
        proc = subprocess.run(
            [sys.executable, str(script), "--selftest"], stdin=subprocess.DEVNULL, capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False, f"tidak selesai dalam {timeout:g} detik"
    except OSError as exc:
        return False, f"proses uji gagal dijalankan ({exc})"
    if proc.returncode < 0:
        return False, f"proses uji mati karena sinyal {_signal_name(-proc.returncode)}"
    result = _selftest_result(proc.stdout or "")
    if proc.returncode != 0:
        problems = [str(item) for item in (result or {}).get("problems") or []]
        lines = (proc.stderr or "").strip().splitlines()
        detail = "; ".join(problems[:3]) or (lines[-1][:300] if lines else "")
        return False, f"exit {proc.returncode}" + (f": {detail}" if detail else "")
    if result is None or result.get("ok") is not True:
        return False, "keluaran proses uji tidak dikenali"
    if not result.get("fast"):
        return True, str(result.get("reason") or "jalur cepat tidak dipakai di CPU ini")
    return True, (
        f"{result.get('calls')} panggilan kernel cocok dengan referensi "
        f"(kapabilitas {result.get('capability') or '?'}, {result.get('seconds')} s)"
    )


_MEMORY_ERROR_MARKERS = (
    "out of memory", "outofmemory", "cannot allocate memory", "can't allocate memory", "bad_alloc",
    "not enough memory",
)


def is_memory_error(exc: BaseException) -> bool:
    """MemoryError atau error lain yang jelas karena RAM habis (mis. DefaultCPUAllocator torch)."""
    if isinstance(exc, MemoryError):
        return True
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in _MEMORY_ERROR_MARKERS)


def read_meminfo(text: str | None = None) -> dict[str, int] | None:
    """Parse ``/proc/meminfo`` menjadi ``{kunci: byte}``. None bila tidak tersedia (bukan Linux).

    ``text`` dipakai untuk pengujian (isi meminfo palsu); bila None, file ``MEMINFO_PATH`` dibaca.
    """
    if text is None:
        if not sys.platform.startswith("linux"):
            return None
        try:
            with open(MEMINFO_PATH, encoding="ascii", errors="replace") as fh:
                text = fh.read()
        except OSError:
            return None
    values: dict[str, int] = {}
    for line in text.splitlines():
        key, sep, rest = line.partition(":")
        parts = rest.split()
        if not sep or not parts:
            continue
        try:
            number = int(parts[0])
        except ValueError:
            continue
        unit = parts[1].lower() if len(parts) > 1 else ""
        values[key.strip()] = number * 1024 if unit == "kb" else number
    return values or None


def memory_snapshot(meminfo_text: str | None = None) -> dict | None:
    """RAM & swap saat ini dalam GB (GiB, sama dengan ``free -h``). None bila tidak diketahui."""
    info = read_meminfo(meminfo_text)
    if not info:
        return None

    def gb(value: int | None) -> float | None:
        return round(value / GIB, 2) if value is not None else None

    available = info.get("MemAvailable")
    if available is None and "MemFree" in info:
        available = sum(info.get(key, 0) for key in ("MemFree", "Buffers", "Cached"))
    return {
        "ram_total_gb": gb(info.get("MemTotal")),
        "ram_available_gb": gb(available),
        "swap_total_gb": gb(info.get("SwapTotal")),
        "swap_free_gb": gb(info.get("SwapFree")),
    }


def required_memory_gb(dtype: str = "bfloat16") -> float:
    """RAM + swap minimum untuk memuat model: env ``MEMORY_REQUIRED_GB`` atau 11.5 (bf16) / 15 (float32)."""
    default = DEFAULT_REQUIRED_GB["float32"] if dtype == "float32" else DEFAULT_REQUIRED_GB["bfloat16"]
    return _env_float("MEMORY_REQUIRED_GB", default, 0.5, 1024.0)


def _memory_error_message(
    dtype: str, required: float, snapshot: dict, extra: list[str], low_memory: bool = False
) -> str:
    ram_available = snapshot.get("ram_available_gb") or 0.0
    swap_free = snapshot.get("swap_free_gb") or 0.0
    swap_total = snapshot.get("swap_total_gb") or 0.0
    shortfall = required - (ram_available + swap_free)
    swap_gb = max(8, int(math.ceil(swap_total + shortfall + 1.0)))
    wslconfig = "%UserProfile%" + chr(92) + ".wslconfig"
    lines = [
        f"RAM + swap tidak cukup untuk memuat VoxCPM2 ({dtype}): tersedia {ram_available + swap_free:.1f} GB "
        f"(RAM bebas {ram_available:.1f} GB + swap bebas {swap_free:.1f} GB), dibutuhkan sekitar {required:.1f} GB "
        "(puncak saat model dimuat).",
        "Solusi:",
        f"1) VPS/Linux: tambah swap {swap_gb} GB, lalu jalankan ulang:",
        f"   sudo fallocate -l {swap_gb}G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile "
        "&& sudo swapon /swapfile",
        "   echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab",
        "   (bila /swapfile sudah dipakai, gunakan nama lain, mis. /swapfile2)",
        f"2) WSL2: di Windows buka {wslconfig}, tulis swap={swap_gb}GB di bawah bagian [wsl2], lalu jalankan "
        "'wsl --shutdown' di PowerShell dan buka WSL lagi.",
        "3) Tutup aplikasi lain yang memakai banyak RAM"
        + (", atau pakai VOXCPM_DTYPE=bfloat16 (float32 butuh RAM jauh lebih besar)." if dtype == "float32" else "."),
        "Untuk melewati pengecekan ini (risiko proses dihentikan OOM killer): set MEMORY_CHECK=0.",
    ]
    if low_memory:
        lines.append(
            "Catatan: mode hemat RAM (LOW_MEMORY=1) hanya mengecilkan RAM saat sintesis; puncak saat model dimuat "
            "tetap sama, jadi swap tetap wajib."
        )
    lines.extend(extra)
    return "\n".join(lines)


def check_memory(
    dtype: str = "bfloat16",
    *,
    enabled: bool | None = None,
    required_gb: float | None = None,
    meminfo_text: str | None = None,
    low_memory: bool | None = None,
) -> list[str]:
    """Pastikan RAM bebas + swap bebas cukup SEBELUM model diunduh/dimuat.

    Raise ``TTSEngineError`` (pesan berisi langkah menambah swap) bila kurang. Return daftar peringatan
    (RAM fisik < 7 GB, atau < 5 GB di mode hemat RAM). ``enabled=None`` membaca env ``MEMORY_CHECK``
    (default 1); ``low_memory=None`` membaca env ``LOW_MEMORY``. Kebutuhan RAM + swap untuk memuat sama di
    kedua mode (kuantisasi int8 baru dijalankan setelah model dimuat). Di luar Linux (tanpa /proc/meminfo)
    pengecekan dilewati.
    """
    if enabled is None:
        enabled = env_flag("MEMORY_CHECK", True)
    if not enabled:
        logger.info("Cek RAM dilewati (MEMORY_CHECK=0).")
        return []
    if low_memory is None:
        low_memory = low_memory_enabled()
    snapshot = memory_snapshot(meminfo_text)
    if snapshot is None or snapshot.get("ram_available_gb") is None:
        logger.info("Cek RAM dilewati: /proc/meminfo tidak tersedia (bukan Linux).")
        return []
    required = float(required_gb) if required_gb is not None else required_memory_gb(dtype)
    ram_total = snapshot.get("ram_total_gb") or 0.0
    ram_available = snapshot["ram_available_gb"] or 0.0
    swap_free = snapshot.get("swap_free_gb") or 0.0
    available = ram_available + swap_free
    warnings: list[str] = []
    if low_memory and 0.0 < ram_total < LOW_MEMORY_RAM_GB:
        warnings.append(
            f"RAM fisik hanya {ram_total:.1f} GB (< {LOW_MEMORY_RAM_GB:g} GB) walau mode hemat RAM (LOW_MEMORY=1) "
            "aktif: sebagian model tetap berada di swap, sehingga sintesis sangat lambat."
        )
    elif not low_memory and 0.0 < ram_total < LOW_RAM_GB:
        warnings.append(
            f"RAM fisik hanya {ram_total:.1f} GB (< {LOW_RAM_GB:g} GB): sebagian model akan berada di swap, "
            "sehingga sintesis sangat lambat. Aktifkan mode hemat RAM: LOW_MEMORY=1 (lihat README)."
        )
    logger.info(
        "Cek RAM: tersedia %.1f GB (RAM bebas %.1f + swap bebas %.1f), dibutuhkan %.1f GB untuk %s%s.",
        available, ram_available, swap_free, required, dtype, " (mode hemat RAM)" if low_memory else "",
    )
    if available < required:
        raise TTSEngineError(_memory_error_message(dtype, required, snapshot, warnings, low_memory))
    for message in warnings:
        logger.warning("%s", message)
    return warnings


@functools.lru_cache(maxsize=1)
def _cpu_info_cached() -> tuple[str | None, bool | None]:
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return None, None
    model: str | None = None
    flags: set[str] = set()
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if not sep:
            continue
        key = key.strip().lower()
        if key == "model name" and model is None:
            model = value.strip() or None
        elif key == "flags" and not flags:
            flags = set(value.split())
    return model, (bool(flags & {"avx512_bf16", "amx_bf16"}) if flags else None)


def cpu_info() -> dict:
    """Model CPU & dukungan bf16 native (avx512_bf16 / amx_bf16) dari /proc/cpuinfo; None bila tidak tahu."""
    model, bf16 = _cpu_info_cached()
    return {"cpu_model": model, "cpu_bf16_native": bf16}


def _proc_status_kb(field_name: str) -> int | None:
    try:
        with open("/proc/self/status", encoding="ascii", errors="replace") as fh:
            for line in fh:
                if line.startswith(field_name + ":"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def peak_rss_mb() -> float | None:
    """Puncak RSS proses ini (VmHWM, MiB) sejak start atau sejak ``reset_peak_rss``. None di luar Linux."""
    kb = _proc_status_kb("VmHWM")
    return round(kb / 1024.0, 1) if kb is not None else None


def reset_peak_rss() -> bool:
    """Reset VmHWM ke RSS saat ini (tulis "5" ke /proc/self/clear_refs). False bila tidak didukung."""
    try:
        with open("/proc/self/clear_refs", "w", encoding="ascii") as fh:
            fh.write("5")
        return True
    except OSError:
        return False


_LIBC: Any = None
_LIBC_LOADED = False


def _libc() -> Any:
    global _LIBC, _LIBC_LOADED
    if not _LIBC_LOADED:
        _LIBC_LOADED = True
        if sys.platform.startswith("linux"):
            for name in ("libc.so.6", None):
                try:
                    lib = ctypes.CDLL(name)
                    lib.malloc_trim  # noqa: B018 - AttributeError bila bukan glibc (mis. musl)
                except (OSError, AttributeError):
                    continue
                _LIBC = lib
                break
    return _LIBC


def release_process_memory() -> None:
    """gc.collect() + ``malloc_trim(0)`` glibc agar RAM bekas dikembalikan ke OS (kegagalan diabaikan)."""
    gc.collect()
    libc = _libc()
    if libc is None:
        return
    try:
        libc.malloc_trim(0)
    except Exception:  # noqa: BLE001
        logger.debug("malloc_trim gagal", exc_info=True)


# ---------------------------------------------------------------------------
# Kunci engine (satu proses pemuat model per DATA_DIR)
# ---------------------------------------------------------------------------


def _read_lock_pid(fh: Any) -> int | None:
    try:
        fh.seek(0)
        text = fh.read(32).strip()
    except (OSError, ValueError):
        return None
    return int(text) if text.isdigit() else None


def _locked_message(path: Path, pid: int | None) -> str:
    who = f" (PID {pid})" if pid else ""
    return (
        f"Model sudah dimuat oleh proses lain (mis. server.py){who}: kunci {path} sedang dipakai. "
        "Hentikan proses itu dulu (mis. sudo systemctl stop marclabs-tts) atau kirim naskah lewat server "
        "dengan client_local.py. Dua salinan model tidak muat di RAM."
    )


class EngineLock:
    """Kunci eksklusif antar-proses (``fcntl.flock`` LOCK_EX|LOCK_NB) pada file ``DATA_DIR/engine.lock``.

    Berisi PID pemegang. Kunci lepas otomatis saat proses berakhir (termasuk bila di-kill). Di sistem tanpa
    fcntl (Windows) kunci ini no-op.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fh: Any = None

    @property
    def held(self) -> bool:
        return self._fh is not None

    def acquire(self, retry_sec: float = 0.3) -> bool:
        """Ambil kunci. True = terkunci oleh objek ini; False = penguncian tidak didukung (dilewati).

        Raise ``EngineLockedError`` bila kunci dipegang proses lain (dicoba ulang sebentar, ``retry_sec``).
        """
        if self._fh is not None:
            return True
        if fcntl is None:
            logger.info("fcntl tidak tersedia; kunci engine %s dilewati.", self.path)
            return False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fh = open(self.path, "a+", encoding="utf-8")
        except OSError as exc:
            logger.warning("Kunci engine %s tidak bisa dibuat (%s); dilanjutkan tanpa kunci.", self.path, exc)
            return False
        deadline = time.monotonic() + max(0.0, float(retry_sec))
        while True:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() < deadline:
                    time.sleep(0.05)
                    continue
                pid = _read_lock_pid(fh)
                fh.close()
                raise EngineLockedError(_locked_message(self.path, pid)) from None
            except OSError as exc:
                fh.close()
                logger.warning("flock %s gagal (%s); dilanjutkan tanpa kunci.", self.path, exc)
                return False
        try:
            fh.seek(0)
            fh.truncate()
            fh.write(f"{os.getpid()}\n")
            fh.flush()
        except OSError:
            logger.debug("PID tidak bisa ditulis ke %s", self.path, exc_info=True)
        self._fh = fh
        return True

    def release(self) -> None:
        fh, self._fh = self._fh, None
        if fh is None:
            return
        try:
            fh.seek(0)
            fh.truncate()
            fh.flush()
        except OSError:
            pass
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            fh.close()
        except OSError:
            pass


_PROCESS_LOCK: EngineLock | None = None
_PROCESS_LOCK_GUARD = threading.Lock()


def acquire_engine_lock(path: str | Path | None = None) -> bool:
    """Kunci model untuk proses ini (dipegang sampai proses selesai atau ``release_engine_lock()``).

    ``path`` default ``STORAGE.lock_path``. Return True bila kunci baru diambil oleh panggilan ini; False
    bila proses ini sudah memegangnya atau penguncian tidak didukung. Raise ``EngineLockedError`` bila
    kunci dipegang proses lain.
    """
    global _PROCESS_LOCK
    target = Path(path) if path else STORAGE.lock_path
    with _PROCESS_LOCK_GUARD:
        current = _PROCESS_LOCK
        if current is not None and current.held and current.path == target:
            return False
        lock = EngineLock(target)
        if not lock.acquire():
            return False
        if current is not None:
            current.release()
        _PROCESS_LOCK = lock
        return True


def release_engine_lock() -> None:
    """Lepas kunci model milik proses ini (bila ada)."""
    global _PROCESS_LOCK
    with _PROCESS_LOCK_GUARD:
        lock, _PROCESS_LOCK = _PROCESS_LOCK, None
    if lock is not None:
        lock.release()


# ---------------------------------------------------------------------------
# Suara referensi
# ---------------------------------------------------------------------------

VOICE_NAME_RE = re.compile(r"^[a-z0-9_-]{1,40}$")
AUDIO_EXTS: tuple[str, ...] = (".wav", ".flac", ".ogg", ".mp3")
CLONE_MODES: tuple[str, ...] = ("ref_continuation", "continuation", "reference")
_RECOMMENDED_MIN_SEC = 5.0
_RECOMMENDED_MAX_SEC = 15.0
_MAX_INLINE_VOICES = 8
_MAX_INLINE_BYTES = 5 * 1024 * 1024
_SENTENCE_END = ".!?" + chr(0x2026)


@dataclass
class VoiceProfile:
    """Satu suara referensi (audio + transkrip)."""

    name: str
    audio_path: str
    transcript: str | None
    duration_sec: float
    sample_rate: int
    channels: int
    source: str
    warnings: list[str] = field(default_factory=list)

    @property
    def cache_key(self) -> str:
        try:
            stat = os.stat(self.audio_path)
            mtime, size = stat.st_mtime_ns, stat.st_size
        except OSError:
            mtime, size = 0, 0
        digest = hashlib.sha1((self.transcript or "").encode("utf-8")).hexdigest()[:12]
        return f"{self.name}|{self.audio_path}|{mtime}|{size}|{digest}"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "audio_path": self.audio_path,
            "transcript": self.transcript,
            "has_transcript": bool(self.transcript),
            "duration_sec": round(self.duration_sec, 2),
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "source": self.source,
            "warnings": list(self.warnings),
        }


def format_prompt_text(transcript: str) -> str:
    """Rapikan transkrip referensi untuk prompt VoxCPM2.

    Dinormalisasi dengan normalizer Bahasa Indonesia yang sama dengan teks target (angka/simbol
    jadi kata, kurung dibuang supaya tidak memicu mode voice-design), lalu dipastikan diakhiri
    tanda baca kalimat karena VoxCPM2 menyambung ``prompt_text + target_text`` tanpa pemisah.
    """
    text = normalize_text_id(re.sub(r"\s+", " ", transcript or "").strip())
    if not text:
        return ""
    if text[-1] not in _SENTENCE_END:
        text += "."
    return text


def load_voice_profile(name: str, audio_path: str | Path, transcript: str | None, source: str) -> VoiceProfile:
    """Validasi file suara dan buat ``VoiceProfile`` (raise InvalidVoiceError bila tidak layak)."""
    path = Path(audio_path)
    try:
        info = sf.info(str(path))
    except Exception as exc:  # noqa: BLE001 - libsndfile bisa melempar berbagai error
        raise InvalidVoiceError(f"File suara '{path.name}' tidak bisa dibaca: {exc}") from exc
    rate = int(info.samplerate or 0)
    duration = float(info.frames) / rate if rate > 0 else 0.0
    if not math.isfinite(duration) or duration < 1.0:
        raise InvalidVoiceError(
            f"Suara '{name}' terlalu pendek ({duration:.1f} s). Minimal 1 detik, disarankan 5-15 detik."
        )
    if duration > 60.0:
        raise InvalidVoiceError(
            f"Suara '{name}' terlalu panjang ({duration:.1f} s). Maksimal 60 detik, disarankan 5-15 detik."
        )
    warnings: list[str] = []
    if duration < _RECOMMENDED_MIN_SEC or duration > _RECOMMENDED_MAX_SEC:
        warnings.append(f"Suara '{name}' berdurasi {duration:.1f} s; disarankan 5-15 detik.")
    if info.channels > 1:
        warnings.append(f"Suara '{name}' memiliki {info.channels} kanal; otomatis dijadikan mono (rekaman mono lebih disarankan).")
    if rate < 16000:
        warnings.append(f"Sample rate suara '{name}' rendah ({rate} Hz); disarankan 24 kHz atau 48 kHz.")
    text = re.sub(r"\s+", " ", transcript or "").strip()
    if not text:
        warnings.append(
            f"Transkrip suara '{name}' tidak ada/kosong; cloning memakai mode 'reference' (kemiripan sedikit lebih rendah)."
        )
    return VoiceProfile(
        name=name,
        audio_path=str(path),
        transcript=text or None,
        duration_sec=duration,
        sample_rate=rate,
        channels=int(info.channels),
        source=source,
        warnings=warnings,
    )


class VoiceRegistry:
    """Katalog suara di folder ``<voices_dir>/<nama>.wav`` + ``<nama>.txt`` (rescan otomatis bila berubah).

    Thread-safe: ``scan()`` boleh dipanggil dari thread HTTP saat worker sedang sintesis.
    """

    def __init__(self, voices_dir: str | Path) -> None:
        self._dir = Path(voices_dir)
        self._voices: dict[str, VoiceProfile] = {}
        self._signature: tuple | None = None
        self._warnings: list[str] = []
        self._lock = threading.RLock()

    @property
    def voices_dir(self) -> Path:
        return self._dir

    @property
    def scan_warnings(self) -> list[str]:
        with self._lock:
            return list(self._warnings)

    def _current_signature(self) -> tuple:
        try:
            entries = []
            with os.scandir(self._dir) as it:
                for entry in it:
                    if entry.is_file():
                        stat = entry.stat()
                        entries.append((entry.name, stat.st_mtime_ns, stat.st_size))
            return tuple(sorted(entries))
        except FileNotFoundError:
            return ("__missing__",)
        except OSError as exc:
            return ("__error__", str(exc))

    def scan(self, force: bool = False) -> dict[str, VoiceProfile]:
        with self._lock:
            return self._scan_locked(force)

    def _scan_locked(self, force: bool) -> dict[str, VoiceProfile]:
        signature = self._current_signature()
        if not force and signature == self._signature:
            return dict(self._voices)
        voices: dict[str, VoiceProfile] = {}
        warnings: list[str] = []

        def warn(message: str) -> None:
            if message not in warnings:
                warnings.append(message)

        files: list[Path] | None = None
        if not (signature and signature[0] in ("__missing__", "__error__")):
            try:
                files = [p for p in self._dir.iterdir() if p.is_file()]
            except OSError:
                files = None
        if files is None:
            warn(f"Folder suara tidak ditemukan/terbaca: {self._dir}. Simpan default.wav + default.txt di folder ini.")
        else:
            texts = {p.stem.lower(): p for p in files if p.suffix.lower() == ".txt"}
            by_name: dict[str, Path] = {}
            for path in sorted(files):
                ext = path.suffix.lower()
                if ext not in AUDIO_EXTS:
                    continue
                key = path.stem.lower()
                current = by_name.get(key)
                if current is None or AUDIO_EXTS.index(ext) < AUDIO_EXTS.index(current.suffix.lower()):
                    by_name[key] = path
            for name, audio in sorted(by_name.items()):
                if not VOICE_NAME_RE.match(name):
                    warn(f"Nama file suara '{audio.name}' tidak valid (pakai huruf kecil, angka, '-' atau '_'); dilewati.")
                    continue
                transcript = None
                text_path = texts.get(name)
                if text_path is not None:
                    try:
                        transcript = text_path.read_text(encoding="utf-8-sig")
                    except (OSError, UnicodeDecodeError) as exc:
                        warn(f"Transkrip '{text_path.name}' tidak bisa dibaca ({exc}); dianggap tidak ada.")
                try:
                    profile = load_voice_profile(name, audio, transcript, "folder")
                except InvalidVoiceError as exc:
                    warn(str(exc))
                    continue
                voices[name] = profile
                for message in profile.warnings:
                    warn(message)
        self._voices, self._signature, self._warnings = voices, signature, warnings
        logger.info("Suara tersedia di %s: %s", self._dir, ", ".join(sorted(voices)) or "(tidak ada)")
        for message in warnings:
            logger.warning("Suara: %s", message)
        return dict(voices)

    def names(self) -> set[str]:
        return set(self.scan())

    def get(self, name: str) -> VoiceProfile | None:
        return self.scan().get(canonical_emotion(name))


def _guess_audio_ext(data: bytes) -> str:
    if data[:4] == b"RIFF":
        return ".wav"
    if data[:4] == b"fLaC":
        return ".flac"
    if data[:4] == b"OggS":
        return ".ogg"
    if data[:3] == b"ID3" or (len(data) > 1 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return ".mp3"
    return ".wav"


def decode_inline_voices(voices_inline: dict, dest_dir: str | Path) -> dict[str, VoiceProfile]:
    """Decode ``{nama: {"audio_base64": ..., "text": ...}}`` menjadi file sementara + profil (source 'inline')."""
    if not voices_inline:
        return {}
    if not isinstance(voices_inline, dict):
        raise InvalidVoiceError("'voices_inline' harus berupa objek {nama: {audio_base64, text}}.")
    if len(voices_inline) > _MAX_INLINE_VOICES:
        raise InvalidVoiceError(f"'voices_inline' maksimal {_MAX_INLINE_VOICES} suara per job.")
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    profiles: dict[str, VoiceProfile] = {}
    for raw_name, spec in voices_inline.items():
        name = canonical_emotion(str(raw_name))
        if not VOICE_NAME_RE.match(name):
            raise InvalidVoiceError(
                f"Nama suara inline '{raw_name}' tidak valid (huruf kecil, angka, '-' atau '_', maks. 40 karakter)."
            )
        if not isinstance(spec, dict):
            raise InvalidVoiceError(f"Suara inline '{name}' harus berupa objek {{audio_base64, text}}.")
        encoded = spec.get("audio_base64")
        if not isinstance(encoded, str) or not encoded.strip():
            raise InvalidVoiceError(f"Suara inline '{name}': 'audio_base64' wajib diisi (string base64).")
        encoded = encoded.strip()
        if encoded.startswith("data:"):
            encoded = encoded.split(",", 1)[1] if "," in encoded else ""
        encoded = re.sub(r"\s+", "", encoded)
        if len(encoded) > (_MAX_INLINE_BYTES * 4) // 3 + 16:
            raise InvalidVoiceError(f"Suara inline '{name}' terlalu besar (maksimal 5 MB setelah decode).")
        try:
            data = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise InvalidVoiceError(f"Suara inline '{name}': base64 tidak valid.") from exc
        if not data:
            raise InvalidVoiceError(f"Suara inline '{name}': audio kosong.")
        if len(data) > _MAX_INLINE_BYTES:
            raise InvalidVoiceError(f"Suara inline '{name}' terlalu besar (maksimal 5 MB).")
        text = spec.get("text")
        if text is not None and not isinstance(text, str):
            raise InvalidVoiceError(f"Suara inline '{name}': 'text' harus berupa string transkrip.")
        path = dest / f"{name}{_guess_audio_ext(data)}"
        path.write_bytes(data)
        profiles[name] = load_voice_profile(name, path, text, "inline")
    return profiles


# ---------------------------------------------------------------------------
# Opsi & hasil sintesis
# ---------------------------------------------------------------------------

CHARS_PER_SEC = 14.0
ProgressCallback = Callable[[int, int], None]


@dataclass
class SynthesisOptions:
    cfg_value: float = 2.0
    inference_timesteps: int = 10
    crossfade_ms: float = 30.0
    trim_silence: bool = True
    seed: int | None = None
    clone_mode: str = "ref_continuation"
    quality_retries: int = 1


@dataclass
class SynthesisResult:
    audio: np.ndarray
    sample_rate: int
    timeline: list[dict]
    warnings: list[str]
    stats: dict


def _report_progress(progress: ProgressCallback | None, done: int, total: int) -> None:
    if progress is None:
        return
    try:
        progress(done, total)
    except Exception:  # noqa: BLE001 - progres tidak boleh menggagalkan job
        logger.debug("progress callback gagal", exc_info=True)


# ---------------------------------------------------------------------------
# Lokasi model & dtype
# ---------------------------------------------------------------------------

_DTYPE_ALIASES = {
    "bf16": "bfloat16", "bfloat16": "bfloat16",
    "fp16": "float16", "float16": "float16", "half": "float16",
    "fp32": "float32", "float32": "float32", "float": "float32",
}
FLOAT32_WARNING = (
    "VOXCPM_DTYPE=float32 di CPU butuh RAM jauh lebih besar (sekitar 10-11 GB saat sintesis, puncak sekitar "
    "14 GB saat memuat). Di mesin RAM 8 GB pakai bfloat16 (default)."
)


def _normalize_dtype(dtype: Any) -> str:
    key = str(dtype or "").strip().lower()
    if key in ("", "auto"):
        return "auto"
    if key not in _DTYPE_ALIASES:
        raise ValueError(f"dtype tidak dikenal: {dtype!r} (pakai auto, bfloat16, atau float32).")
    return _DTYPE_ALIASES[key]


def resolve_cpu_dtype(dtype: Any) -> tuple[str, str | None]:
    """dtype efektif di CPU + peringatan (atau None).

    auto/bf16 -> bfloat16; float32 diizinkan (peringatan RAM); float16 -> bfloat16 (fp16 tidak cocok di
    CPU). Nilai lain -> ``TTSEngineError``.
    """
    try:
        name = _normalize_dtype(dtype)
    except ValueError as exc:
        raise TTSEngineError(f"VOXCPM_DTYPE tidak valid: {dtype!r} (pakai auto, bfloat16, atau float32).") from exc
    if name in ("auto", "bfloat16"):
        return "bfloat16", None
    if name == "float16":
        return "bfloat16", "VOXCPM_DTYPE=float16 tidak didukung di CPU; memakai bfloat16."
    return "float32", FLOAT32_WARNING


def is_complete_model_dir(path: str | Path) -> bool:
    """Folder model VoxCPM2 lengkap (config, bobot LM, AudioVAE, tokenizer)."""
    base = Path(path)
    if not base.is_dir():
        return False

    def has(name: str) -> bool:
        return (base / name).is_file()

    return (
        has("config.json")
        and (has("model.safetensors") or has("pytorch_model.bin"))
        and (has("audiovae.pth") or has("audiovae.safetensors"))
        and has("tokenizer.json")
    )


def _dir_size_gb(path: Path) -> float:
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
        except OSError:
            continue
    return total / 1e9


def resolve_model_dir(model_id: str, revision: str | None) -> tuple[Path, str]:
    """Temukan/unduh folder model. Return ``(path, sumber)``.

    Urutan: env ``MODEL_DIR`` -> cache Hugging Face di DATA_DIR/hf-cache (offline) -> unduh dari HF (~5 GB).
    """
    explicit = os.environ.get("MODEL_DIR", "").strip()
    if explicit:
        path = _abs_path(explicit)
        if not is_complete_model_dir(path):
            raise TTSEngineError(
                f"MODEL_DIR '{path}' tidak lengkap (butuh config.json, model.safetensors, audiovae.pth, tokenizer.json)."
            )
        return path, "MODEL_DIR"
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise TTSEngineError(
            "Paket huggingface_hub belum terpasang. Jalankan: pip install -r requirements.txt"
        ) from exc
    rev = revision or None
    try:
        local = Path(snapshot_download(repo_id=model_id, revision=rev, local_files_only=True))
        if is_complete_model_dir(local):
            logger.info("Model ditemukan di cache: %s", local)
            return local, "hf-cache"
    except Exception as exc:  # noqa: BLE001 - LocalEntryNotFoundError dkk.
        logger.info("Model belum ada di cache (%s); mengunduh sekali.", type(exc).__name__)
    start = time.perf_counter()
    logger.info("Mengunduh %s@%s ke %s (sekali saja, ~5 GB)...", model_id, rev or "main", os.environ.get("HF_HUB_CACHE"))
    try:
        local = Path(snapshot_download(repo_id=model_id, revision=rev))
    except Exception as exc:  # noqa: BLE001
        raise TTSEngineError(f"Gagal mengunduh model {model_id}: {type(exc).__name__}: {exc}") from exc
    if not is_complete_model_dir(local):
        raise TTSEngineError(f"Unduhan model {model_id} tidak lengkap di {local}.")
    logger.info("Model terunduh dalam %.1f s: %s (%.2f GB)", time.perf_counter() - start, local, _dir_size_gb(local))
    return local, "hf-download"


def prepare_model_dir(
    model_dir: str | Path,
    dtype: str,
    work_root: str | Path | None = None,
    *,
    max_length: int | None = None,
) -> Path:
    """Siapkan folder model dengan dtype dan/atau panjang cache KV tertentu.

    VoxCPM2 membaca dtype dan ``max_length`` (ukuran cache KV statis base_lm & residual_lm, bawaan 8192) hanya
    dari ``config.json``. Bila nilai yang diminta berbeda, dibuat folder berisi symlink ke semua file asli +
    ``config.json`` hasil patch (tanpa menyalin bobot), default di ``DATA_DIR/tmp/voxcpm-model``.
    ``dtype="auto"`` = dtype tidak diubah; ``max_length=None`` = cache KV tidak diubah.
    """
    target = _normalize_dtype(dtype)
    source = Path(model_dir)
    if target == "auto" and max_length is None:
        return source
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    current = _DTYPE_ALIASES.get(str(config.get("dtype", "bfloat16")).strip().lower(), str(config.get("dtype")))
    patch: dict[str, Any] = {}
    if target != "auto" and current != target:
        patch["dtype"] = target
    if max_length is not None and config.get("max_length") != int(max_length):
        patch["max_length"] = int(max_length)
    if not patch:
        return source
    root = Path(work_root) if work_root is not None else STORAGE.tmp_dir / "voxcpm-model"
    digest = hashlib.sha1(str(source.resolve()).encode("utf-8")).hexdigest()[:10]
    label = patch.get("dtype") or (target if target != "auto" else current)
    name = re.sub(r"[^A-Za-z0-9_.-]+", "", str(label)) or "model"
    if "max_length" in patch:
        name += f"-len{patch['max_length']}"
    out = root / f"{name}-{digest}"
    out.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        if item.name == "config.json":
            continue
        real = item.resolve()
        link = out / item.name
        if link.is_symlink():
            if Path(os.readlink(link)) == real:
                continue
            link.unlink()
        elif link.is_dir():
            shutil.rmtree(link)
        elif link.exists():
            link.unlink()
        os.symlink(real, link, target_is_directory=real.is_dir())
    patched = dict(config)
    patched.update(patch)
    tmp = out / "config.json.tmp"
    tmp.write_text(json.dumps(patched, indent=2), encoding="utf-8")
    os.replace(tmp, out / "config.json")
    logger.info(
        "Folder model (%s) disiapkan: %s", ", ".join(f"{key}={value}" for key, value in patch.items()), out
    )
    return out


# ---------------------------------------------------------------------------
# Engine dasar
# ---------------------------------------------------------------------------


class BaseTTSEngine:
    """Logika sintesis bersama: resolusi suara, chunk, trim, jeda, crossfade, timeline."""

    engine_name = "base"

    def __init__(self, registry: VoiceRegistry) -> None:
        self._registry = registry
        self._load_warnings: list[str] = []
        # Diisi selama generate_chunk dipanggil dari synthesize: raise JobCancelledError bila job dibatalkan,
        # agar generasi ulang (cek kualitas / RAM habis) tidak dijalankan untuk job yang sudah dibatalkan.
        self._cancel_check: Callable[[], None] | None = None

    @property
    def registry(self) -> VoiceRegistry:
        return self._registry

    @property
    def sample_rate(self) -> int:
        raise NotImplementedError

    def generate_chunk(
        self, text: str, voice: VoiceProfile, options: SynthesisOptions, seed: int | None, clone_mode: str
    ) -> np.ndarray:
        raise NotImplementedError

    def available_voice_names(self) -> set[str]:
        return self._registry.names()

    def resolve_voice(
        self,
        emotion: str,
        overrides: dict[str, VoiceProfile] | None = None,
        default_emotion: str = "default",
        *,
        voices: dict[str, VoiceProfile] | None = None,
    ) -> tuple[VoiceProfile, str | None]:
        """Pilih suara untuk emosi; fallback ke ``default_emotion`` lalu 'default'."""
        catalog = voices if voices is not None else self._registry.scan()

        def lookup(name: str) -> VoiceProfile | None:
            if overrides and name in overrides:
                return overrides[name]
            return catalog.get(name)

        name = canonical_emotion(emotion) or "default"
        voice = lookup(name)
        if voice is not None:
            return voice, None
        fallbacks = [canonical_emotion(default_emotion) or "default", "default"]
        for fallback in fallbacks:
            voice = lookup(fallback)
            if voice is not None:
                return voice, f"Suara '{name}' tidak ditemukan, memakai '{voice.name}'."
        raise VoiceNotFoundError(
            f"Suara referensi '{fallbacks[0]}' tidak ditemukan di {self._registry.voices_dir}. "
            f"Simpan {fallbacks[0]}.wav + {fallbacks[0]}.txt (rekaman 5-15 detik + transkrip persis) "
            "di folder tersebut, atau kirim lewat 'voices_inline'."
        )

    def effective_clone_mode(self, voice: VoiceProfile, requested: str) -> tuple[str, str | None]:
        mode = requested if requested in CLONE_MODES else "ref_continuation"
        if mode in ("continuation", "ref_continuation") and not voice.transcript:
            return "reference", f"Suara '{voice.name}' tidak punya transkrip; memakai mode cloning 'reference'."
        return mode, None

    def _generate_checked(
        self,
        text: str,
        voice: VoiceProfile,
        options: SynthesisOptions,
        seed: int | None,
        clone_mode: str,
        chunk_no: int,
        warn: Callable[[str], None],
        check_cancel: Callable[[], None] | None = None,
    ) -> np.ndarray:
        """Generate 1 chunk + cek durasi wajar; ulangi bila terlalu pendek/panjang.

        ``check_cancel`` (raise JobCancelledError bila job dibatalkan) dicek sebelum setiap pengulangan, jadi
        pembatalan tidak menunggu sampai 1 + quality_retries generasi (di CPU masing-masing bisa beberapa menit).
        """
        sr = int(self.sample_rate)
        expected = max(0.6, len(text) / CHARS_PER_SEC)
        upper = 4.0 if len(text) < 20 else 3.0
        attempts = 1 + max(0, int(options.quality_retries))
        best: np.ndarray | None = None
        best_score = math.inf
        for attempt in range(attempts):
            if attempt > 0 and check_cancel is not None:
                check_cancel()
            attempt_seed = None if seed is None else int(seed) + attempt * 100003
            self._cancel_check = check_cancel
            try:
                raw = self.generate_chunk(text, voice, options, attempt_seed, clone_mode)
            finally:
                self._cancel_check = None
            audio = audio_utils.ensure_mono_float32(raw)
            if options.trim_silence:
                audio = audio_utils.trim_silence(audio, sr)
            duration = audio.shape[0] / sr
            ratio = duration / expected
            score = abs(math.log(ratio)) if ratio > 0 else math.inf
            if best is None or score < best_score:
                best, best_score = audio, score
            if 0.35 <= ratio <= upper:
                break
            if attempt + 1 < attempts:
                warn(
                    f"Chunk #{chunk_no + 1}: durasi {duration:.1f} s tidak wajar untuk {len(text)} karakter; "
                    f"diulang (percobaan {attempt + 2}/{attempts})."
                )
            else:
                warn(
                    f"Chunk #{chunk_no + 1}: durasi tetap tidak wajar ({duration:.1f} s untuk {len(text)} karakter) "
                    f"setelah {attempts} percobaan; hasil terbaik dipakai."
                )
        if best is None or best.size == 0:
            warn(f"Chunk #{chunk_no + 1} menghasilkan audio kosong; diganti hening 0,2 detik.")
            return audio_utils.make_silence(0.2, sr)
        return best

    def synthesize(
        self,
        segments: list[Segment],
        options: SynthesisOptions,
        *,
        voice_overrides: dict[str, VoiceProfile] | None = None,
        default_emotion: str = "default",
        progress: ProgressCallback | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> SynthesisResult:
        """Sintesis seluruh naskah menjadi satu waveform mono float32.

        ``progress(done, total)`` dipanggil sekali dengan ``done=0`` sebelum chunk pertama (bila ada chunk),
        lalu setelah setiap chunk selesai. ``should_cancel`` dicek sebelum setiap chunk dan sebelum setiap
        generasi ulang chunk (cek kualitas / RAM habis); bila True -> ``JobCancelledError`` (CPU berhenti di
        batas generasi berikutnya).
        """
        sr = int(self.sample_rate)
        crossfade_sec = max(0.0, float(options.crossfade_ms)) / 1000.0
        catalog = self._registry.scan()
        warnings: list[str] = []

        def warn(message: str | None) -> None:
            if message and message not in warnings:
                warnings.append(message)

        total_chunks = sum(len(seg.chunks) for seg in segments if seg.text)
        pieces: list[np.ndarray] = []
        piece_kind: list[str] = []
        piece_seg: list[int] = []
        seg_voice: list[str | None] = []
        seg_gen: list[float] = []
        modes: dict[str, tuple[str, str | None]] = {}
        done = 0

        def check_cancel() -> None:
            if should_cancel is not None and should_cancel():
                raise JobCancelledError(f"Job dibatalkan setelah {done}/{total_chunks} chunk.")

        if total_chunks > 0:
            _report_progress(progress, 0, total_chunks)

        def add_silence(seconds: float, position: int) -> None:
            # Kompensasi overlap crossfade: +cf untuk sisi kiri (bila ada potongan sebelumnya) dan
            # +cf untuk sisi kanan (dipotong lagi di akhir bila ternyata ini potongan terakhir).
            extra = crossfade_sec * ((1.0 if pieces else 0.0) + 1.0)
            pieces.append(audio_utils.make_silence(seconds + extra, sr))
            piece_kind.append("silence")
            piece_seg.append(position)

        for position, seg in enumerate(segments):
            voice_name: str | None = None
            gen_sec = 0.0
            if seg.text and seg.chunks:
                voice, message = self.resolve_voice(seg.emotion, voice_overrides, default_emotion, voices=catalog)
                warn(message)
                if voice.source == "inline":
                    for voice_warning in voice.warnings:
                        warn(voice_warning)
                if voice.cache_key not in modes:
                    modes[voice.cache_key] = self.effective_clone_mode(voice, options.clone_mode)
                mode, mode_message = modes[voice.cache_key]
                warn(mode_message)
                voice_name = voice.name
                last = len(seg.chunks) - 1
                for chunk_index, chunk in enumerate(seg.chunks):
                    check_cancel()
                    seed = None if options.seed is None else int(options.seed) + done
                    started = time.perf_counter()
                    audio = self._generate_checked(
                        chunk.text, voice, options, seed, mode, done, warn,
                        check_cancel if should_cancel is not None else None,
                    )
                    elapsed = time.perf_counter() - started
                    gen_sec += elapsed
                    pieces.append(audio)
                    piece_kind.append("speech")
                    piece_seg.append(position)
                    done += 1
                    logger.debug(
                        "Chunk %d/%d: %.2f s audio dalam %.2f s.", done, total_chunks, audio.shape[0] / sr, elapsed
                    )
                    _report_progress(progress, done, total_chunks)
                    if chunk_index < last and chunk.pause_after > 0:
                        add_silence(chunk.pause_after, position)
            if seg.pause_after > 0:
                add_silence(seg.pause_after, position)
            seg_voice.append(voice_name)
            seg_gen.append(gen_sec)

        if not pieces:
            raise TTSEngineError("Tidak ada audio yang dihasilkan (naskah kosong).")
        if piece_kind[-1] == "silence":
            tail_extra = int(round(crossfade_sec * sr))
            if 0 < tail_extra < pieces[-1].shape[0]:
                pieces[-1] = pieces[-1][: pieces[-1].shape[0] - tail_extra]
        audio, starts = audio_utils.concat_with_crossfade(pieces, sr, options.crossfade_ms)

        by_segment: dict[int, list[int]] = {}
        for idx, position in enumerate(piece_seg):
            by_segment.setdefault(position, []).append(idx)
        timeline: list[dict] = []
        cursor = 0
        for position, seg in enumerate(segments):
            indexes = by_segment.get(position, [])
            speech = [i for i in indexes if piece_kind[i] == "speech"]
            if speech:
                start = starts[speech[0]]
                end = starts[speech[-1]] + int(pieces[speech[-1]].shape[0])
            elif indexes:
                start = end = starts[indexes[0]]
            else:
                start = end = cursor
            if indexes:
                last_piece = indexes[-1]
                cursor = starts[last_piece] + int(pieces[last_piece].shape[0])
            timeline.append(
                {
                    "index": seg.index,
                    "emotion": seg.emotion,
                    "voice": seg_voice[position],
                    "text": seg.text,
                    "start_sec": round(start / sr, 3),
                    "end_sec": round(end / sr, 3),
                    "pause_after": round(float(seg.pause_after), 3),
                    "chunks": len(seg.chunks),
                    "gen_sec": round(seg_gen[position], 3),
                }
            )

        speech_sec = sum(int(p.shape[0]) for p, k in zip(pieces, piece_kind) if k == "speech") / sr
        silence_sec = sum(int(p.shape[0]) for p, k in zip(pieces, piece_kind) if k == "silence") / sr
        gen_total = sum(seg_gen)
        stats = {
            "segments": len(segments),
            "chunks": done,
            "characters": sum(len(seg.text) for seg in segments),
            "speech_sec": round(speech_sec, 3),
            "silence_sec": round(silence_sec, 3),
            "audio_sec": round(audio.shape[0] / sr, 3),
            "gen_sec": round(gen_total, 3),
            "rtf": round(gen_total / speech_sec, 4) if speech_sec > 0 else None,
            "voices_used": sorted({name for name in seg_voice if name}),
        }
        return SynthesisResult(audio=audio, sample_rate=sr, timeline=timeline, warnings=warnings, stats=stats)

    def info(self) -> dict:
        return {"engine": self.engine_name, "sample_rate": self.sample_rate, "warnings": list(self._load_warnings)}

    def release_memory(self) -> None:
        """gc + malloc_trim (tingkat proses)."""
        release_process_memory()

    def reset_peak_memory(self) -> None:
        """Reset puncak RSS proses (VmHWM)."""
        reset_peak_rss()

    def peak_memory_mb(self) -> float | None:
        """Puncak RSS proses (MiB) sejak ``reset_peak_memory``; None di luar Linux."""
        return peak_rss_mb()


# ---------------------------------------------------------------------------
# VoxCPM2 (CPU)
# ---------------------------------------------------------------------------


def _package_version(name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:  # noqa: BLE001
        return None


class VoxCPMEngine(BaseTTSEngine):
    """Wrapper VoxCPM2 (voxcpm==2.0.3) khusus CPU dengan warm loading & prompt cache per suara.

    Urutan saat dibuat: kunci ``engine.lock`` -> cek RAM + swap -> set thread torch -> cari/unduh model ->
    ``VoxCPM.from_pretrained(..., device="cpu", optimize=False, load_denoiser=False)`` -> (mode hemat RAM)
    kuantisasi int8. Bila gagal, kunci dilepas lagi.

    ``low_memory=True``: bobot ``nn.Linear`` di submodul ``low_memory_scope`` (``lm`` / ``all``) diubah ke int8
    setelah model dimuat. ``max_length``: ukuran cache KV (None = bawaan model). ``fast_matmul=False``: kernel
    int8 torch tidak dipakai (dequantisasi on-the-fly).
    """

    engine_name = "voxcpm"
    _MAX_PROMPT_CACHES = 16

    def __init__(
        self,
        registry: VoiceRegistry,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        revision: str | None = DEFAULT_MODEL_REVISION,
        dtype: str = "auto",
        threads: int | None = None,
        memory_check: bool | None = None,
        lock_path: str | Path | None = None,
        low_memory: bool = False,
        low_memory_scope: str = "lm",
        max_length: int | None = None,
        fast_matmul: bool = True,
    ) -> None:
        super().__init__(registry)
        started = time.perf_counter()
        self.model_id = model_id
        self.revision = (revision or "").strip() or None
        self.device = "cpu"
        self.optimize = False
        self.dtype, dtype_warning = resolve_cpu_dtype(dtype)
        if dtype_warning:
            logger.warning("%s", dtype_warning)
            self._load_warnings.append(dtype_warning)
        self.threads = max(1, int(threads)) if threads else torch_num_threads()
        self.low_memory = bool(low_memory)
        scope = str(low_memory_scope or "lm").strip().lower()
        if scope not in LOW_MEMORY_SCOPES:
            raise TTSEngineError(f"LOW_MEMORY_SCOPE tidak valid: {low_memory_scope!r} (pakai lm atau all).")
        self.low_memory_scope = scope
        self.fast_matmul = bool(fast_matmul)
        self.requested_max_length = int(max_length) if max_length is not None else None
        self.max_length: int | None = self.requested_max_length  # diperbarui dari cache KV model setelah dimuat
        self.quant_stats: dict | None = None
        self.model: Any = None
        self.tts: Any = None
        self.model_dir: Path | None = None
        self.model_source: str | None = None
        self.load_sec = 0.0
        self._sr = 48000
        self._torch: Any = None
        self._prompt_caches: OrderedDict[tuple[str, str], Any] = OrderedDict()
        owns_lock = acquire_engine_lock(lock_path)
        try:
            self._load(memory_check)
        except BaseException:
            self.model = None
            self.tts = None
            if owns_lock:
                release_engine_lock()
            release_process_memory()
            raise
        self.load_sec = time.perf_counter() - started
        logger.info(
            "VoxCPM2 siap dalam %.1f s | device=cpu dtype=%s threads=%d sr=%d sumber=%s | hemat RAM %s | "
            "cache KV %s",
            self.load_sec, self.dtype, self.threads, self._sr, self.model_source,
            f"aktif ({self.low_memory_scope})" if self.low_memory else "mati", self.max_length or "bawaan",
        )

    def _load(self, memory_check: bool | None) -> None:
        for message in check_memory(self.dtype, enabled=memory_check, low_memory=self.low_memory):
            if message not in self._load_warnings:
                self._load_warnings.append(message)
        configure_thread_env(self.threads)
        try:
            import torch  # lazy: hanya engine sungguhan yang butuh torch
        except ImportError as exc:
            raise TTSEngineError(
                "PyTorch belum terpasang. Pasang versi CPU: "
                "pip install torch --index-url https://download.pytorch.org/whl/cpu"
            ) from exc
        self._torch = torch
        try:
            torch.set_num_threads(self.threads)
        except Exception:  # noqa: BLE001
            logger.warning("torch.set_num_threads(%d) gagal.", self.threads, exc_info=True)

        snapshot, source = resolve_model_dir(self.model_id, self.revision)
        try:
            self.model_dir = prepare_model_dir(snapshot, self.dtype, max_length=self.requested_max_length)
        except (OSError, ValueError) as exc:
            raise TTSEngineError(f"Gagal menyiapkan folder model {self.dtype}: {exc}") from exc
        self.model_source = source

        try:
            from voxcpm import VoxCPM  # lazy import (butuh torch)
        except ImportError as exc:
            raise TTSEngineError(
                f"Paket voxcpm belum terpasang atau gagal di-import ({exc}). Jalankan: pip install -r requirements.txt"
            ) from exc
        if self.low_memory and self.fast_matmul:
            self._check_int8_kernel()  # sebelum model dimuat: proses masih kecil
        try:
            self.model = VoxCPM.from_pretrained(
                str(self.model_dir), load_denoiser=False, optimize=False, device="cpu"
            )
        except Exception as exc:  # noqa: BLE001
            message = f"Gagal memuat VoxCPM2: {type(exc).__name__}: {exc}"
            if is_memory_error(exc):
                message += f" RAM tidak cukup. {MEMORY_HINT}"
            raise TTSEngineError(message) from exc
        self.tts = self.model.tts_model
        self._sr = int(getattr(self.tts, "sample_rate", 48000) or 48000)
        config_dtype = getattr(getattr(self.tts, "config", None), "dtype", None)
        if isinstance(config_dtype, str) and config_dtype.strip():
            try:
                actual = _normalize_dtype(config_dtype)
            except ValueError:
                actual = "auto"
            if actual not in ("auto", self.dtype):
                note = f"Model berjalan dengan dtype {actual} (diminta {self.dtype})."
                logger.warning("%s", note)
                self._load_warnings.append(note)
                self.dtype = actual
        if self.low_memory:
            self._quantize()
        caches = self._kv_caches()
        if caches:
            try:
                self.max_length = int(caches[0].max_length)
            except (TypeError, ValueError, AttributeError):
                pass
        # Model dibangun dalam fp32 lalu di-cast; kembalikan RAM bekas ke OS sebelum job pertama.
        release_process_memory()

    def _check_int8_kernel(self) -> None:
        """Mode hemat RAM + kernel int8: uji kernel di proses terpisah (``int8_kernel_child_check``).

        Gagal, crash, atau timeout -> jalur cepat dimatikan (dequantisasi, lebih lambat) dengan peringatan; model
        tetap dimuat. Uji di dalam proses (``int8_quant.fast_kernel_available``) tetap berjalan sebagai gerbang kedua.
        """
        logger.info("Mode hemat RAM: menguji kernel int8 di proses terpisah...")
        ok, detail = int8_kernel_child_check()
        if ok:
            logger.info("Uji kernel int8: %s.", detail)
            return
        note = (
            f"Uji kernel int8 di proses terpisah gagal ({detail}); perkalian int8 memakai dequantisasi (lebih "
            "lambat). Untuk melewati uji ini dan langsung memakai dequantisasi: LOW_MEMORY_FAST_MATMUL=0."
        )
        logger.warning("%s", note)
        self._load_warnings.append(note)
        self.fast_matmul = False

    def _quantize(self) -> None:
        """Mode hemat RAM: bobot nn.Linear di scope ``low_memory_scope`` -> int8 (modul int8_quant, butuh torch)."""
        try:
            import int8_quant  # lazy: butuh torch
        except ImportError as exc:
            raise TTSEngineError(
                f"Mode hemat RAM (LOW_MEMORY=1) tidak bisa dipakai: modul int8_quant gagal di-import ({exc}). "
                "Matikan dengan LOW_MEMORY=0, atau pasang ulang dependensi (README)."
            ) from exc
        logger.info("Mode hemat RAM: mengubah bobot %s ke int8...", self.low_memory_scope)
        try:
            stats = int8_quant.quantize_model(
                self.tts, self.low_memory_scope, fast=None if self.fast_matmul else False,
                release=release_process_memory,
            )
        except Exception as exc:  # noqa: BLE001
            message = f"Kuantisasi int8 (LOW_MEMORY=1) gagal: {type(exc).__name__}: {exc}."
            if is_memory_error(exc):
                message += f" RAM tidak cukup. {MEMORY_HINT}"
            message += " Untuk memuat model tanpa kuantisasi: LOW_MEMORY=0."
            raise TTSEngineError(message) from exc
        self.quant_stats = stats.to_dict()
        if stats.missing:
            note = f"Mode hemat RAM: submodul {', '.join(stats.missing)} tidak ada di model; dilewati."
            logger.warning("%s", note)
            self._load_warnings.append(note)
        if not stats.layers:
            note = (
                "Mode hemat RAM aktif, tetapi tidak ada layer nn.Linear yang bisa dikuantisasi (RAM tidak berkurang)."
            )
            logger.warning("%s", note)
            self._load_warnings.append(note)
        # GB di log & info() = GiB, sama dengan free -h dan ram_total_gb.
        logger.info(
            "Kuantisasi int8 (%s): %d layer, bobot %.2f GB -> %.2f GB (hemat %.2f GB) dalam %.1f s; matmul %s.",
            self.low_memory_scope, stats.layers, stats.bytes_before / GIB, stats.bytes_after / GIB,
            stats.bytes_saved / GIB, stats.seconds, stats.matmul,
        )

    def _kv_caches(self) -> list[Any]:
        """Cache KV statis base_lm & residual_lm (StaticKVCache voxcpm) yang ada di model."""
        caches = []
        for name in ("base_lm", "residual_lm"):
            cache = getattr(getattr(self.tts, name, None), "kv_cache", None)
            if cache is not None and hasattr(cache, "max_length"):
                caches.append(cache)
        return caches

    def _stale_kv_caches(self) -> list[Any]:
        """Cache KV dengan ``current_length`` > ``max_length``: sisa ``fill_caches`` yang gagal (prompt > cache)."""
        stale = []
        for cache in self._kv_caches():
            try:
                if int(cache.current_length) > int(cache.max_length):
                    stale.append(cache)
            except (TypeError, ValueError, AttributeError):
                continue
        return stale

    def _reset_stale_kv_caches(self) -> None:
        """Nolkan penghitung cache KV yang tertinggal > ``max_length``.

        voxcpm 2.0.3 ``StaticKVCache.fill_caches`` menyetel ``current_length`` SEBELUM menyalin tensor; bila prompt
        lebih panjang dari cache, salinannya gagal dan nilainya tertinggal sampai prefill berikutnya berhasil. Aman:
        ``fill_caches`` selalu menimpanya sebelum cache dipakai (prefill tidak membaca cache statis).
        """
        for cache in self._stale_kv_caches():
            try:
                cache.current_length = 0
            except (TypeError, ValueError, AttributeError):
                continue

    def _kv_cache_overflowed(self, exc: BaseException) -> bool:
        """True bila error terjadi karena cache KV penuh.

        voxcpm 2.0.3: ``StaticKVCache.step()`` -> ``ValueError("KV cache is full")`` saat generasi, dan bila prompt
        (referensi + teks) sudah lebih panjang dari cache, ``fill_caches`` menyetel ``current_length`` > ``max_length``
        lalu gagal menyalin tensor (RuntimeError ukuran tidak cocok). Kondisi kedua hanya dihitung untuk RuntimeError;
        ``generate_chunk`` menolkan penghitung yang tertinggal sebelum setiap percobaan, jadi nilainya pasti berasal
        dari percobaan ini.
        """
        if isinstance(exc, ValueError) and "kv cache is full" in str(exc).lower():
            return True
        return isinstance(exc, RuntimeError) and bool(self._stale_kv_caches())

    def _kv_full_message(self, text: str) -> str:
        if self.max_length:
            size = f"VOXCPM_MAX_LENGTH={self.max_length}"
        else:
            size = "ukuran bawaan model"
        return (
            f"Cache KV model penuh ({size}) saat membuat potongan {len(text)} karakter: rekaman referensi + "
            "transkripnya + teks potongan + audio yang dihasilkan melebihi kapasitas cache. Solusi: perkecil "
            "max_chars_per_chunk (mis. --option max_chars_per_chunk=100), pakai rekaman referensi yang lebih pendek "
            "(5-10 detik), atau naikkan VOXCPM_MAX_LENGTH (mis. 4096; sedikit lebih banyak RAM) lalu restart."
        )

    @property
    def sample_rate(self) -> int:
        return self._sr

    def _mode_kwargs(self, voice: VoiceProfile, clone_mode: str) -> dict:
        prompt_text = format_prompt_text(voice.transcript or "")
        if clone_mode == "reference" or not prompt_text:
            return {"reference_wav_path": voice.audio_path}
        if clone_mode == "continuation":
            return {"prompt_wav_path": voice.audio_path, "prompt_text": prompt_text}
        return {
            "prompt_wav_path": voice.audio_path,
            "prompt_text": prompt_text,
            "reference_wav_path": voice.audio_path,
        }

    def _prompt_cache(self, voice: VoiceProfile, clone_mode: str) -> Any:
        key = (voice.cache_key, clone_mode)
        cache = self._prompt_caches.get(key)
        if cache is not None:
            self._prompt_caches.move_to_end(key)
            return cache
        with self._torch.inference_mode():
            cache = self.tts.build_prompt_cache(**self._mode_kwargs(voice, clone_mode))
        self._prompt_caches[key] = cache
        while len(self._prompt_caches) > self._MAX_PROMPT_CACHES:
            self._prompt_caches.popitem(last=False)
        return cache

    def _generate_once(self, text: str, voice: VoiceProfile, options: SynthesisOptions, clone_mode: str) -> np.ndarray:
        torch = self._torch
        if hasattr(self.tts, "build_prompt_cache") and hasattr(self.tts, "generate_with_prompt_cache"):
            cache = self._prompt_cache(voice, clone_mode)
            with torch.inference_mode():
                result = self.tts.generate_with_prompt_cache(
                    target_text=text,
                    prompt_cache=cache,
                    min_len=2,
                    max_len=2000,
                    inference_timesteps=int(options.inference_timesteps),
                    cfg_value=float(options.cfg_value),
                    retry_badcase=True,
                    retry_badcase_max_times=3,
                    retry_badcase_ratio_threshold=6.0,
                )
            wav = result[0]
        else:
            with torch.inference_mode():
                wav = self.model.generate(
                    text=text,
                    cfg_value=float(options.cfg_value),
                    inference_timesteps=int(options.inference_timesteps),
                    normalize=False,
                    denoise=False,
                    retry_badcase=True,
                    retry_badcase_max_times=3,
                    retry_badcase_ratio_threshold=6.0,
                    **self._mode_kwargs(voice, clone_mode),
                )
        return audio_utils.ensure_mono_float32(wav)

    def generate_chunk(
        self, text: str, voice: VoiceProfile, options: SynthesisOptions, seed: int | None, clone_mode: str
    ) -> np.ndarray:
        torch = self._torch
        for attempt in range(2):
            if seed is not None:
                torch.manual_seed(int(seed))
            # Sisa overflow job/percobaan sebelumnya tidak boleh membuat error lain terbaca sebagai "cache KV penuh".
            self._reset_stale_kv_caches()
            try:
                return self._generate_once(text, voice, options, clone_mode)
            except TTSEngineError:
                raise
            except Exception as exc:  # noqa: BLE001
                memory_error = is_memory_error(exc)  # dicek dulu: RAM habis tetap diulang sekali
                if not memory_error and self._kv_cache_overflowed(exc):
                    logger.warning("Cache KV penuh (%s: %s).", type(exc).__name__, str(exc)[:300])
                    self._reset_stale_kv_caches()
                    raise TTSEngineError(self._kv_full_message(text)) from exc
                if attempt > 0 or not memory_error:
                    raise
            # Di luar blok except: tensor percobaan yang gagal sudah dilepas, jadi malloc_trim benar-benar
            # bisa mengembalikan RAM sebelum mencoba lagi.
            check_cancel = self._cancel_check
            if check_cancel is not None:
                check_cancel()  # job sudah dibatalkan / server berhenti: jangan ulang generasi (bisa beberapa menit)
            logger.warning("RAM habis saat sintesis; membersihkan memori lalu mencoba sekali lagi.")
            self.release_memory()
        raise TTSEngineError("Gagal menghasilkan audio.")  # pragma: no cover

    def info(self) -> dict:
        memory = memory_snapshot() or {}
        cpu = cpu_info()
        threads = self.threads
        try:
            threads = int(self._torch.get_num_threads())
        except Exception:  # noqa: BLE001
            pass
        return {
            "engine": self.engine_name,
            "model_id": self.model_id,
            "revision": self.revision or "main",
            "model_dir": str(self.model_dir) if self.model_dir is not None else None,
            "model_source": self.model_source,
            "device": "cpu",
            "dtype": self.dtype,
            "optimize": False,
            "threads": threads,
            "cpu_model": cpu["cpu_model"],
            "cpu_bf16_native": cpu["cpu_bf16_native"],
            "ram_total_gb": memory.get("ram_total_gb"),
            "swap_total_gb": memory.get("swap_total_gb"),
            "sample_rate": self._sr,
            "load_sec": round(self.load_sec, 2),
            "default_clone_mode": os.environ.get("VOXCPM_CLONE_MODE", "ref_continuation"),
            "voxcpm_version": _package_version("voxcpm"),
            "torch_version": getattr(self._torch, "__version__", None),
            **self._low_memory_info(),
            "warnings": list(self._load_warnings),
        }

    def _low_memory_info(self) -> dict:
        """Status mode hemat RAM untuk info()/health: scope, cache KV, jumlah layer int8, byte yang dihemat."""
        stats = self.quant_stats or {}
        saved = int(stats.get("bytes_saved") or 0)
        return {
            "low_memory": self.low_memory,
            "low_memory_scope": self.low_memory_scope if self.low_memory else None,
            "max_length": self.max_length,
            "quantized_layers": int(stats.get("layers") or 0),
            "quantized_saved_bytes": saved,
            "quantized_saved_gb": round(saved / GIB, 2),  # GiB seperti ram_total_gb / free -h
            "int8_matmul": stats.get("matmul") if self.low_memory else None,
        }


# ---------------------------------------------------------------------------
# Engine palsu (uji tanpa model)
# ---------------------------------------------------------------------------


class FakeEngine(BaseTTSEngine):
    """Audio sintetis deterministik (nada harmonik + modulasi) untuk menguji pipeline tanpa model.

    ``chunk_delay`` (env ``FAKE_CHUNK_DELAY``) = detik tidur per chunk, agar status IN_PROGRESS / cancel
    bisa diamati di pengujian server & client.
    """

    engine_name = "fake"

    def __init__(
        self,
        registry: VoiceRegistry,
        *,
        sample_rate: int = 48000,
        fail_on: str | None = None,
        chunk_delay: float = 0.0,
    ) -> None:
        super().__init__(registry)
        self._sr = int(sample_rate)
        self._fail_on = fail_on or None
        self._chunk_delay = max(0.0, float(chunk_delay or 0.0))

    @property
    def sample_rate(self) -> int:
        return self._sr

    @property
    def chunk_delay(self) -> float:
        return self._chunk_delay

    def generate_chunk(
        self, text: str, voice: VoiceProfile, options: SynthesisOptions, seed: int | None, clone_mode: str
    ) -> np.ndarray:
        if self._chunk_delay > 0:
            time.sleep(self._chunk_delay)
        if self._fail_on and self._fail_on in text:
            raise RuntimeError("fake failure")
        sr = self._sr
        duration = max(0.4, len(text) / CHARS_PER_SEC)
        n = int(round(duration * sr))
        pad = int(round(0.12 * sr))
        t = np.arange(n, dtype=np.float64) / sr
        f0 = 110.0 + float(zlib.crc32(voice.name.encode("utf-8")) % 120)
        tone = sum((0.6 / (h + 1)) * np.sin(2.0 * np.pi * f0 * (h + 1) * t) for h in range(3))
        envelope = 0.6 + 0.4 * np.sin(2.0 * np.pi * 4.0 * t) ** 2
        signal = tone * envelope
        signal = 0.3 * signal / max(1e-9, float(np.max(np.abs(signal))))
        rng = np.random.default_rng(seed if seed is not None else zlib.crc32(text.encode("utf-8")))
        signal = signal + rng.normal(0.0, 0.003, n)
        return np.concatenate([np.zeros(pad), signal, np.zeros(pad)]).astype(np.float32)

    def info(self) -> dict:
        memory = memory_snapshot() or {}
        return {
            "engine": self.engine_name,
            "model_id": None,
            "model_source": "fake",
            "device": "cpu",
            "dtype": "float32",
            "optimize": False,
            "threads": torch_num_threads(),
            "ram_total_gb": memory.get("ram_total_gb"),
            "swap_total_gb": memory.get("swap_total_gb"),
            "sample_rate": self._sr,
            "load_sec": 0.0,
            "chunk_delay": self._chunk_delay,
            # Engine palsu tidak punya bobot: LOW_MEMORY hanya mengubah default potongan teks (pipeline).
            "low_memory": low_memory_enabled(),
            "warnings": list(self._load_warnings),
        }


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_engine_from_env() -> BaseTTSEngine:
    """Buat engine dari environment (``TTS_ENGINE=voxcpm|fake``). Folder data dibuat bila belum ada.

    voxcpm membaca MODEL_ID, MODEL_REVISION, MODEL_DIR, VOXCPM_DTYPE, TORCH_NUM_THREADS, MEMORY_CHECK,
    MEMORY_REQUIRED_GB, LOW_MEMORY, LOW_MEMORY_SCOPE, LOW_MEMORY_FAST_MATMUL, VOXCPM_MAX_LENGTH; fake membaca
    FAKE_SAMPLE_RATE, FAKE_FAIL_ON, FAKE_CHUNK_DELAY.
    """
    kind = os.environ.get("TTS_ENGINE", "voxcpm").strip().lower() or "voxcpm"
    if kind not in ("voxcpm", "fake"):
        raise TTSEngineError(f"TTS_ENGINE '{kind}' tidak dikenal (pakai 'voxcpm' atau 'fake').")
    storage = STORAGE
    storage.ensure_dirs()
    registry = VoiceRegistry(storage.voices_dir)
    if kind == "fake":
        logger.warning("TTS_ENGINE=fake: memakai audio sintetis (khusus pengujian).")
        return FakeEngine(
            registry,
            sample_rate=int(os.environ.get("FAKE_SAMPLE_RATE", "48000") or 48000),
            fail_on=os.environ.get("FAKE_FAIL_ON") or None,
            chunk_delay=_env_float("FAKE_CHUNK_DELAY", 0.0, 0.0, 3600.0),
        )
    for name in ("VOXCPM_DEVICE", "VOXCPM_OPTIMIZE"):
        if os.environ.get(name, "").strip():
            logger.warning("%s diabaikan di versi CPU (selalu device=cpu tanpa torch.compile).", name)
    low_memory = low_memory_enabled()
    return VoxCPMEngine(
        registry,
        model_id=os.environ.get("MODEL_ID", "").strip() or DEFAULT_MODEL_ID,
        revision=os.environ.get("MODEL_REVISION", "").strip() or DEFAULT_MODEL_REVISION,
        dtype=os.environ.get("VOXCPM_DTYPE", "").strip() or "auto",
        threads=torch_num_threads(),
        memory_check=env_flag("MEMORY_CHECK", True),
        lock_path=storage.lock_path,
        low_memory=low_memory,
        low_memory_scope=low_memory_scope(),
        max_length=kv_max_length(low_memory),
        fast_matmul=fast_matmul_enabled(),
    )
