"""Engine TTS: VoxCPM2 (openbmb/VoxCPM2, Apache-2.0) + registry suara referensi + perakitan audio.

Isi modul:
- ``configure_storage()`` (dipanggil saat import, SEBELUM torch/huggingface di-import): mengarahkan
  cache Hugging Face, cache torch.compile, folder suara, dan leksikon ke Network Volume
  ``/runpod-volume`` (fallback otomatis ke ``/tmp/runpod-volume`` saat uji lokal).
- ``VoiceRegistry``: membaca pasangan ``<nama>.wav`` + ``<nama>.txt`` di folder suara.
- ``VoiceCatalog``: katalog pembicara dari ``<folder suara>/catalog.json`` (satu subfolder per pembicara,
  dipilih dengan ``voice_id``). Tanpa ``catalog.json`` -> mode lama: satu pembicara di folder datar.
- ``VoxCPMEngine``: memuat model SEKALI (warm loading), memakai prompt cache per suara agar audio
  referensi tidak di-encode ulang untuk setiap chunk, bf16, ``torch.inference_mode()``, torch.compile
  opsional dengan fallback otomatis ke mode eager.
- ``FakeEngine``: audio sintetis deterministik untuk menguji seluruh pipeline tanpa GPU/model.
- ``BaseTTSEngine.synthesize``: sintesis per chunk, trim hening, sisip jeda, crossfade, timeline.

torch, huggingface_hub, dan voxcpm hanya di-import secara lazy di dalam ``VoxCPMEngine``.
"""

from __future__ import annotations

import base64
import binascii
import gc
import hashlib
import json
import logging
import math
import os
import re
import shutil
import sys
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf

import audio_utils
import voice_catalog
from script_parser import Segment, canonical_emotion, canonical_speaker, normalize_text_id

logger = logging.getLogger("tts.engine")

__all__ = [
    "DEFAULT_MODEL_ID",
    "DEFAULT_MODEL_REVISION",
    "RUNPOD_VOLUME",
    "RUNPOD_CACHED_MODELS_HUB",
    "StoragePaths",
    "STORAGE",
    "configure_storage",
    "env_flag",
    "TTSEngineError",
    "VoiceNotFoundError",
    "InvalidVoiceError",
    "VoiceCatalogError",
    "JobCancelledError",
    "is_fatal_cuda_error",
    "VOICE_NAME_RE",
    "AUDIO_EXTS",
    "CLONE_MODES",
    "VoiceProfile",
    "format_prompt_text",
    "load_voice_profile",
    "VoiceRegistry",
    "VoiceCatalog",
    "SpeakerVoice",
    "CATALOG_FILENAME",
    "decode_inline_voices",
    "SynthesisOptions",
    "SynthesisResult",
    "ProgressCallback",
    "CHARS_PER_SEC",
    "runpod_cached_model_dir",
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
RUNPOD_VOLUME = "/runpod-volume"
RUNPOD_CACHED_MODELS_HUB = "/runpod-volume/huggingface-cache/hub"
LOCAL_FALLBACK_ROOT = "/tmp/runpod-volume"

# ---------------------------------------------------------------------------
# Konfigurasi penyimpanan (harus jalan sebelum torch / huggingface_hub di-import)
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


@dataclass(frozen=True)
class StoragePaths:
    """Lokasi penyimpanan persisten worker."""

    root: Path
    is_network_volume: bool
    hf_home: Path
    voices_dir: Path
    lexicon_path: Path
    cache_dir: Path

    def to_dict(self) -> dict:
        return {
            "root": str(self.root),
            "is_network_volume": self.is_network_volume,
            "hf_home": str(self.hf_home),
            "voices_dir": str(self.voices_dir),
            "lexicon_path": str(self.lexicon_path),
            "cache_dir": str(self.cache_dir),
        }


def _is_writable_dir(path: Path) -> bool:
    return path.is_dir() and os.access(path, os.W_OK)


def configure_storage() -> StoragePaths:
    """Tentukan root penyimpanan & set env cache (os.environ.setdefault, idempoten).

    Urutan root: env ``VOLUME_ROOT`` -> ``/runpod-volume`` (bila ada & bisa ditulis) ->
    fallback ``/tmp/runpod-volume`` (uji lokal tanpa Network Volume).
    """
    root: Path | None = None
    is_volume = False
    explicit = os.environ.get("VOLUME_ROOT", "").strip()
    if explicit:
        candidate = Path(explicit)
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            root, is_volume = candidate, True
        except OSError as exc:
            logger.error("VOLUME_ROOT=%s tidak bisa dipakai (%s); memakai fallback lokal.", explicit, exc)
    if root is None and _is_writable_dir(Path(RUNPOD_VOLUME)):
        root, is_volume = Path(RUNPOD_VOLUME), True
    if root is None:
        root = Path(LOCAL_FALLBACK_ROOT)
        root.mkdir(parents=True, exist_ok=True)
        logger.warning(
            "Network volume %s tidak ditemukan; memakai %s (model akan diunduh ulang setiap cold start).",
            RUNPOD_VOLUME,
            root,
        )

    hf_home = root / "huggingface"
    voices_dir = Path(os.environ.get("VOICES_DIR", "").strip() or root / "voices")
    lexicon_path = Path(os.environ.get("LEXICON_PATH", "").strip() or root / "lexicon.json")
    cache_dir = root / "cache"

    os.environ.setdefault("HF_HOME", str(hf_home))
    os.environ.setdefault("HF_HUB_CACHE", str(hf_home / "hub"))
    os.environ.setdefault("HF_XET_CACHE", str(hf_home / "xet"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir / "xdg"))
    if env_flag("COMPILE_CACHE_ON_VOLUME", True):
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(cache_dir / "torchinductor"))
        os.environ.setdefault("TRITON_CACHE_DIR", str(cache_dir / "triton"))

    for directory in (hf_home, voices_dir, cache_dir):
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError:
            logger.debug("Tidak bisa membuat folder %s (read-only?)", directory)

    return StoragePaths(
        root=root,
        is_network_volume=is_volume,
        hf_home=hf_home,
        voices_dir=voices_dir,
        lexicon_path=lexicon_path,
        cache_dir=cache_dir,
    )


STORAGE: StoragePaths = configure_storage()

# ---------------------------------------------------------------------------
# Error
# ---------------------------------------------------------------------------


class TTSEngineError(RuntimeError):
    """Kegagalan engine TTS; ``refresh_worker`` = minta RunPod me-restart worker."""

    def __init__(self, message: str, *, refresh_worker: bool = False) -> None:
        super().__init__(message)
        self.refresh_worker = bool(refresh_worker)


class VoiceNotFoundError(TTSEngineError):
    """Suara referensi (termasuk fallback 'default') tidak ditemukan."""


class InvalidVoiceError(TTSEngineError):
    """File/payload suara referensi tidak valid."""


class VoiceCatalogError(TTSEngineError):
    """``catalog.json`` ada tetapi tidak valid; TTS ditolak sampai file diperbaiki."""


class JobCancelledError(TTSEngineError):
    """Job dibatalkan (RunPod /cancel atau timeout) — sintesis dihentikan di batas chunk."""


_FATAL_CUDA_MARKERS = (
    "cuda error", "device-side assert", "illegal memory access", "cublas_status", "cudnn_status",
    "misaligned address", "unspecified launch failure", "an illegal instruction",
)


def is_fatal_cuda_error(exc: BaseException) -> bool:
    """Error CUDA yang merusak konteks GPU proses ini (worker harus di-restart)."""
    text = f"{type(exc).__name__}: {exc}".lower()
    return type(exc).__name__ == "AcceleratorError" or any(marker in text for marker in _FATAL_CUDA_MARKERS)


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
    if text[-1] not in ".!?…":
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
    """Katalog suara di folder ``<voices_dir>/<nama>.wav`` + ``<nama>.txt`` (rescan otomatis bila berubah)."""

    def __init__(self, voices_dir: str | Path) -> None:
        self._dir = Path(voices_dir)
        self._voices: dict[str, VoiceProfile] = {}
        self._signature: tuple | None = None
        self._warnings: list[str] = []

    @property
    def voices_dir(self) -> Path:
        return self._dir

    @property
    def scan_warnings(self) -> list[str]:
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
        signature = self._current_signature()
        if not force and signature == self._signature:
            return dict(self._voices)
        voices: dict[str, VoiceProfile] = {}
        warnings: list[str] = []

        def warn(message: str) -> None:
            if message not in warnings:
                warnings.append(message)

        if signature and signature[0] in ("__missing__", "__error__"):
            warn(f"Folder suara tidak ditemukan/terbaca: {self._dir}. Upload default.wav + default.txt ke folder ini.")
        else:
            files = [p for p in self._dir.iterdir() if p.is_file()]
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
                    profile = load_voice_profile(name, audio, transcript, "volume")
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


# ---------------------------------------------------------------------------
# Katalog pembicara (voice_id)
# ---------------------------------------------------------------------------

CATALOG_FILENAME = voice_catalog.CATALOG_FILENAME
SPEAKER_KEY_RE = voice_catalog.SPEAKER_ID_RE  # id pembicara yang diterima (kapitalisasi dipertahankan)
_MAX_CATALOG_BYTES = voice_catalog.MAX_CATALOG_BYTES
LEGACY_SPEAKER_ID = "default"


@dataclass
class SpeakerVoice:
    """Satu pembicara di katalog: id (mis. "kPqRzXaB"), nama (mis. "efrizal1"), dan registry gaya suaranya."""

    id: str
    name: str
    label: str | None
    is_default: bool
    registry: VoiceRegistry
    legacy: bool = False

    def to_dict(self, *, include_styles: bool = True) -> dict:
        data: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "label": self.label,
            "default": self.is_default,
            "folder": str(self.registry.voices_dir),
        }
        if include_styles:
            data["styles"] = sorted(self.registry.scan())
            data["warnings"] = self.registry.scan_warnings
        return data


class VoiceCatalog:
    """Katalog pembicara dari ``<folder suara>/catalog.json``.

    Format (voice_id dibuat dengan ``python voice_catalog.py add ...``: 8 huruf acak besar+kecil)::

        {"default": "kPqRzXaB",
         "voices": [{"id": "kPqRzXaB", "name": "efrizal1", "label": "Efrizal"},
                    {"id": "TmWzLcQe", "name": "fandi2", "folder": "fandi2"}]}

    id disimpan dengan kapitalisasi aslinya; pencocokan id dan nama tidak peduli kapitalisasi.

    ``folder`` (opsional, default = ``name``) adalah subfolder berisi ``default.wav`` + ``default.txt``,
    ``santai.*``, dst. File dibaca ulang otomatis bila berubah (tanda mtime + ukuran). Tanpa file ini katalog
    berada di mode lama: satu pembicara ``default`` yang memakai folder suara datar seperti sebelumnya.
    Entri yang rusak dilewati dengan peringatan; file yang tidak bisa dibaca, bukan JSON, tanpa entri valid,
    atau ``default`` yang tidak cocok membuat katalog error (``VoiceCatalogError``) agar suara orang yang salah
    tidak dipakai diam-diam.
    """

    def __init__(self, base_registry: VoiceRegistry) -> None:
        self._base = base_registry
        self._path = base_registry.voices_dir / CATALOG_FILENAME
        self._signature: tuple | None = None
        self._speakers: list[SpeakerVoice] = []
        self._by_key: dict[str, SpeakerVoice] = {}
        self._default: SpeakerVoice | None = None
        self._warnings: list[str] = []
        self._error: str | None = None
        self._registries: dict[str, VoiceRegistry] = {}

    @property
    def path(self) -> Path:
        return self._path

    def _current_signature(self) -> tuple:
        try:
            stat = self._path.stat()
        except FileNotFoundError:
            return ("__missing__",)
        except OSError as exc:
            return ("__error__", str(exc))
        return (stat.st_mtime_ns, stat.st_size)

    def load(self, force: bool = False) -> None:
        """Muat ulang bila file berubah. Raise ``VoiceCatalogError`` bila katalog tidak valid."""
        signature = self._current_signature()
        if force or signature != self._signature:
            self._reload(signature)
        if self._error is not None:
            raise VoiceCatalogError(self._error)

    def _registry_for(self, folder: str) -> VoiceRegistry:
        registry = self._registries.get(folder)
        if registry is None:
            registry = VoiceRegistry(self._base.voices_dir / folder)
            self._registries[folder] = registry
        return registry

    def _reload(self, signature: tuple) -> None:
        self._signature = signature
        self._error = None
        self._warnings = []
        if signature == ("__missing__",):
            legacy = SpeakerVoice(
                id=LEGACY_SPEAKER_ID, name=LEGACY_SPEAKER_ID, label=None, is_default=True,
                registry=self._base, legacy=True,
            )
            self._speakers, self._by_key, self._default = [legacy], {LEGACY_SPEAKER_ID: legacy}, legacy
            return
        try:
            if signature[0] == "__error__":
                raise OSError(signature[1])
            raw = self._path.read_bytes()
            if len(raw) > _MAX_CATALOG_BYTES:
                raise ValueError(f"ukuran file melebihi {_MAX_CATALOG_BYTES // 1024} KB")
            data = json.loads(raw.decode("utf-8-sig"))
            speakers, by_key, default, warnings = self._parse(data)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            self._speakers, self._by_key, self._default = [], {}, None
            self._error = (
                f"Katalog suara {self._path} tidak valid: {exc}. Perbaiki file ini "
                "(cek dengan: python voice_catalog.py check catalog.json)."
            )
            logger.error("%s", self._error)
            return
        self._speakers, self._by_key, self._default, self._warnings = speakers, by_key, default, warnings
        logger.info(
            "Katalog suara: %s (default %s)",
            ", ".join(f"{sp.id}={sp.name}" for sp in speakers), default.id,
        )
        for message in warnings:
            logger.warning("Katalog suara: %s", message)

    def _parse(self, data: Any) -> tuple[list[SpeakerVoice], dict[str, SpeakerVoice], SpeakerVoice, list[str]]:
        """Validasi lewat ``voice_catalog.parse_catalog`` (aturan yang sama dengan CLI), lalu pasang registry."""
        entries, default_entry, warnings = voice_catalog.parse_catalog(data)
        speakers: list[SpeakerVoice] = []
        by_key: dict[str, SpeakerVoice] = {}
        default: SpeakerVoice | None = None
        for entry in entries:
            speaker = SpeakerVoice(
                id=entry.id, name=entry.name, label=entry.label, is_default=entry.is_default,
                registry=self._registry_for(entry.folder),
            )
            speakers.append(speaker)
            by_key[entry.id.lower()] = speaker
            by_key[entry.name] = speaker
            if entry is default_entry:
                default = speaker
        assert default is not None
        return speakers, by_key, default, warnings

    @property
    def error(self) -> str | None:
        """Pesan error katalog terkini (tanpa raise); None bila valid atau mode lama."""
        try:
            self.load()
        except VoiceCatalogError as exc:
            return str(exc)
        return None

    @property
    def warnings(self) -> list[str]:
        return list(self._warnings)

    def is_legacy(self) -> bool:
        self.load()
        return bool(self._speakers) and self._speakers[0].legacy

    def speakers(self) -> list[SpeakerVoice]:
        self.load()
        return list(self._speakers)

    def default_speaker(self) -> SpeakerVoice:
        self.load()
        assert self._default is not None
        return self._default

    def available(self) -> str:
        return ", ".join(f"{sp.id} ({sp.name})" for sp in self._speakers) or "(kosong)"

    def resolve(self, value: Any) -> SpeakerVoice:
        """id atau nama pembicara (teks/angka, tanpa peduli kapitalisasi) -> ``SpeakerVoice``; None -> default."""
        self.load()
        if value is None or (isinstance(value, str) and not value.strip()):
            return self.default_speaker()
        key = canonical_speaker(value)
        found = self._by_key.get(key.lower())
        if found is not None:
            return found
        if self.is_legacy():
            raise VoiceNotFoundError(
                f"Pembicara '{key}' tidak dikenal: katalog suara ({self._path}) belum ada, jadi hanya suara "
                "bawaan yang tersedia. Hapus 'voice_id'/tag [suara: ...] atau buat catalog.json."
            )
        raise VoiceNotFoundError(f"Pembicara '{key}' tidak ada di katalog suara. Tersedia: {self.available()}.")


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


# ---------------------------------------------------------------------------
# Lokasi model
# ---------------------------------------------------------------------------

_DTYPE_ALIASES = {
    "bf16": "bfloat16", "bfloat16": "bfloat16",
    "fp16": "float16", "float16": "float16", "half": "float16",
    "fp32": "float32", "float32": "float32", "float": "float32",
}


def _normalize_dtype(dtype: Any) -> str:
    key = str(dtype or "").strip().lower()
    if key in ("", "auto"):
        return "auto"
    if key not in _DTYPE_ALIASES:
        raise ValueError(f"dtype tidak dikenal: {dtype!r} (pakai auto, bfloat16, float16, atau float32).")
    return _DTYPE_ALIASES[key]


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


def runpod_cached_model_dir(
    model_id: str, revision: str | None, hub_dir: str | Path = RUNPOD_CACHED_MODELS_HUB
) -> Path | None:
    """Cari snapshot fitur "cached models" RunPod (layout cache Hugging Face)."""
    if "/" not in model_id:
        return None
    org, name = model_id.split("/", 1)
    base = Path(hub_dir) / f"models--{org}--{name}"
    snapshots = base / "snapshots"
    if not snapshots.is_dir():
        return None
    candidates: list[Path] = []
    if revision:
        candidates.append(snapshots / revision)
    ref_main = base / "refs" / "main"
    if ref_main.is_file():
        try:
            candidates.append(snapshots / ref_main.read_text(encoding="utf-8").strip())
        except OSError:
            pass
    try:
        others = sorted((p for p in snapshots.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        others = []
    candidates.extend(others)
    for candidate in candidates:
        if (candidate / "config.json").is_file():
            return candidate
    return None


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

    Urutan: env ``MODEL_DIR`` -> cached model RunPod -> cache HF di volume (offline) -> unduh dari HF.
    """
    explicit = os.environ.get("MODEL_DIR", "").strip()
    if explicit:
        path = Path(explicit)
        if not is_complete_model_dir(path):
            raise TTSEngineError(
                f"MODEL_DIR '{path}' tidak lengkap (butuh config.json, model.safetensors, audiovae.pth, tokenizer.json)."
            )
        return path, "MODEL_DIR"
    cached = runpod_cached_model_dir(model_id, revision)
    if cached is not None and is_complete_model_dir(cached):
        logger.info("Memakai cached model RunPod: %s", cached)
        return cached, "runpod-cached-model"
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise TTSEngineError("Paket huggingface_hub belum terpasang di image.", refresh_worker=True) from exc
    rev = revision or None
    try:
        local = Path(snapshot_download(repo_id=model_id, revision=rev, local_files_only=True))
        if is_complete_model_dir(local):
            logger.info("Model ditemukan di cache volume: %s", local)
            return local, "hf-cache"
    except Exception as exc:  # noqa: BLE001 - LocalEntryNotFoundError dkk.
        logger.info("Model belum ada di cache (%s); mengunduh sekali ke volume.", type(exc).__name__)
    start = time.perf_counter()
    logger.info("Mengunduh %s@%s ke %s (sekali saja, ~5 GB)...", model_id, rev or "main", os.environ.get("HF_HUB_CACHE"))
    try:
        local = Path(snapshot_download(repo_id=model_id, revision=rev))
    except Exception as exc:  # noqa: BLE001
        raise TTSEngineError(
            f"Gagal mengunduh model {model_id}: {type(exc).__name__}: {exc}", refresh_worker=True
        ) from exc
    if not is_complete_model_dir(local):
        raise TTSEngineError(f"Unduhan model {model_id} tidak lengkap di {local}.", refresh_worker=True)
    logger.info("Model terunduh dalam %.1f s: %s (%.2f GB)", time.perf_counter() - start, local, _dir_size_gb(local))
    return local, "hf-download"


def prepare_model_dir(model_dir: str | Path, dtype: str, work_root: str | Path = Path("/tmp/voxcpm-model")) -> Path:
    """Siapkan folder model dengan dtype tertentu.

    VoxCPM2 hanya membaca dtype dari ``config.json``. Bila dtype yang diminta berbeda, dibuat folder
    berisi symlink ke semua file asli + ``config.json`` hasil patch (tanpa menyalin bobot).
    """
    target = _normalize_dtype(dtype)
    source = Path(model_dir)
    if target == "auto":
        return source
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    current = _DTYPE_ALIASES.get(str(config.get("dtype", "bfloat16")).strip().lower(), str(config.get("dtype")))
    if current == target:
        return source
    digest = hashlib.sha1(str(source.resolve()).encode("utf-8")).hexdigest()[:10]
    out = Path(work_root) / f"{target}-{digest}"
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
    patched["dtype"] = target
    tmp = out / "config.json.tmp"
    tmp.write_text(json.dumps(patched, indent=2), encoding="utf-8")
    os.replace(tmp, out / "config.json")
    logger.info("Folder model dtype %s disiapkan: %s", target, out)
    return out


# ---------------------------------------------------------------------------
# Engine dasar
# ---------------------------------------------------------------------------


class BaseTTSEngine:
    """Logika sintesis bersama: resolusi suara, chunk, trim, jeda, crossfade, timeline."""

    engine_name = "base"

    def __init__(self, registry: VoiceRegistry) -> None:
        self._registry = registry
        self._catalog = VoiceCatalog(registry)
        self._load_warnings: list[str] = []

    @property
    def registry(self) -> VoiceRegistry:
        return self._registry

    @property
    def catalog(self) -> VoiceCatalog:
        return self._catalog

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
        registry: VoiceRegistry | None = None,
    ) -> tuple[VoiceProfile, str | None]:
        """Pilih suara untuk emosi; fallback ke ``default_emotion`` lalu 'default' (di registry yang sama)."""
        registry = registry if registry is not None else self._registry
        catalog = voices if voices is not None else registry.scan()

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
            f"Suara referensi '{fallbacks[0]}' tidak ditemukan di {registry.voices_dir}. "
            f"Upload {fallbacks[0]}.wav + {fallbacks[0]}.txt (rekaman 5-15 detik + transkrip persis) "
            "ke folder tersebut, atau kirim lewat 'voices_inline'."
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
    ) -> np.ndarray:
        """Generate 1 chunk + cek durasi wajar; ulangi bila terlalu pendek/panjang."""
        sr = int(self.sample_rate)
        expected = max(0.6, len(text) / CHARS_PER_SEC)
        upper = 4.0 if len(text) < 20 else 3.0
        attempts = 1 + max(0, int(options.quality_retries))
        best: np.ndarray | None = None
        best_score = math.inf
        for attempt in range(attempts):
            attempt_seed = None if seed is None else int(seed) + attempt * 100003
            audio = audio_utils.ensure_mono_float32(
                self.generate_chunk(text, voice, options, attempt_seed, clone_mode)
            )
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
        speakers: dict[str | None, SpeakerVoice] | None = None,
    ) -> SynthesisResult:
        """Sintesis seluruh naskah menjadi satu waveform mono float32.

        ``should_cancel`` dicek sebelum setiap chunk; bila True -> JobCancelledError (GPU berhenti cepat).
        ``speakers`` memetakan ``Segment.speaker`` (None = pembicara job) ke ``SpeakerVoice``; tanpa itu semua
        segmen memakai registry engine (mode lama). ``voice_overrides`` hanya berlaku untuk pembicara job.
        """
        sr = int(self.sample_rate)
        crossfade_sec = max(0.0, float(options.crossfade_ms)) / 1000.0
        job_speaker = speakers.get(None) if speakers is not None else None
        scans: dict[int, dict[str, VoiceProfile]] = {}
        warnings: list[str] = []

        def warn(message: str | None) -> None:
            if message and message not in warnings:
                warnings.append(message)

        total_chunks = sum(len(seg.chunks) for seg in segments if seg.text)
        pieces: list[np.ndarray] = []
        piece_kind: list[str] = []
        piece_seg: list[int] = []
        seg_voice: list[str | None] = []
        seg_speaker: list[SpeakerVoice | None] = []
        seg_gen: list[float] = []
        modes: dict[str, tuple[str, str | None]] = {}
        done = 0

        def add_silence(seconds: float, position: int) -> None:
            # Kompensasi overlap crossfade: +cf untuk sisi kiri (bila ada potongan sebelumnya) dan
            # +cf untuk sisi kanan (dipotong lagi di akhir bila ternyata ini potongan terakhir).
            extra = crossfade_sec * ((1.0 if pieces else 0.0) + 1.0)
            pieces.append(audio_utils.make_silence(seconds + extra, sr))
            piece_kind.append("silence")
            piece_seg.append(position)

        for position, seg in enumerate(segments):
            voice_name: str | None = None
            speaker: SpeakerVoice | None = None
            gen_sec = 0.0
            if seg.text and seg.chunks:
                if speakers is None:
                    registry, overrides = self._registry, voice_overrides
                else:
                    speaker = speakers.get(seg.speaker)
                    if speaker is None:
                        raise VoiceNotFoundError(f"Pembicara '{seg.speaker}' tidak dikenal.")
                    registry = speaker.registry
                    same = job_speaker is None or speaker.id == job_speaker.id
                    overrides = voice_overrides if same else None
                key = id(registry)
                if key not in scans:
                    scans[key] = registry.scan()
                voice, message = self.resolve_voice(
                    seg.emotion, overrides, default_emotion, voices=scans[key], registry=registry
                )
                if message and speaker is not None and not speaker.legacy:
                    message = f"Pembicara {speaker.name}: {message}"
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
                    if should_cancel is not None and should_cancel():
                        raise JobCancelledError(f"Job dibatalkan setelah {done}/{total_chunks} chunk.")
                    seed = None if options.seed is None else int(options.seed) + done
                    started = time.perf_counter()
                    audio = self._generate_checked(chunk.text, voice, options, seed, mode, done, warn)
                    gen_sec += time.perf_counter() - started
                    pieces.append(audio)
                    piece_kind.append("speech")
                    piece_seg.append(position)
                    done += 1
                    if progress is not None:
                        try:
                            progress(done, total_chunks)
                        except Exception:  # noqa: BLE001 - progress tidak boleh menggagalkan job
                            logger.debug("progress callback gagal", exc_info=True)
                    if chunk_index < last and chunk.pause_after > 0:
                        add_silence(chunk.pause_after, position)
            if seg.pause_after > 0:
                add_silence(seg.pause_after, position)
            seg_voice.append(voice_name)
            seg_speaker.append(speaker)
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
            entry = {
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
            if speakers is not None:
                who = seg_speaker[position]
                entry["speaker"] = who.name if who is not None else None
                entry["voice_id"] = who.id if who is not None else None
            timeline.append(entry)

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
        if speakers is not None:
            stats["speakers_used"] = sorted({sp.name for sp in seg_speaker if sp is not None})
        return SynthesisResult(audio=audio, sample_rate=sr, timeline=timeline, warnings=warnings, stats=stats)

    def info(self) -> dict:
        return {"engine": self.engine_name, "sample_rate": self.sample_rate, "warnings": list(self._load_warnings)}

    def release_memory(self) -> None:
        gc.collect()

    def reset_peak_memory(self) -> None:
        return None

    def peak_memory_mb(self) -> float | None:
        return None


# ---------------------------------------------------------------------------
# VoxCPM2
# ---------------------------------------------------------------------------


def _package_version(name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:  # noqa: BLE001
        return None


class VoxCPMEngine(BaseTTSEngine):
    """Wrapper VoxCPM2 (voxcpm==2.0.3) dengan warm loading & prompt cache per suara."""

    engine_name = "voxcpm"
    _MAX_PROMPT_CACHES = 16

    def __init__(
        self,
        registry: VoiceRegistry,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        revision: str | None = DEFAULT_MODEL_REVISION,
        device: str = "cuda",
        dtype: str = "auto",
        optimize: bool = True,
    ) -> None:
        super().__init__(registry)
        started = time.perf_counter()
        import torch  # lazy: hanya worker GPU yang butuh torch

        self._torch = torch
        self.model_id = model_id
        self.revision = (revision or "").strip() or None
        device_name = (device or "cuda").strip().lower()
        if device_name.startswith("cuda:"):
            logger.warning("VOXCPM_DEVICE=%s: indeks GPU eksplisit mematikan torch.compile VoxCPM; dipakai 'cuda'.", device)
            device_name = "cuda"
        self.device = device_name
        if self.device == "cuda" and not torch.cuda.is_available():
            raise TTSEngineError(
                "GPU/CUDA tidak tersedia di worker ini. Pastikan endpoint memakai GPU dan filter CUDA 12.8+.",
                refresh_worker=True,
            )
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        dtype_name = _normalize_dtype(dtype)
        if dtype_name == "auto":
            if self.device == "cuda":
                dtype_name = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
            else:
                dtype_name = "float32"
        if self.device == "cuda" and dtype_name == "bfloat16" and not torch.cuda.is_bf16_supported():
            self._load_warnings.append("GPU ini tidak mendukung bfloat16 secara native; pertimbangkan VOXCPM_DTYPE=float16.")
        self.dtype = dtype_name

        snapshot, source = resolve_model_dir(model_id, self.revision)
        self.model_dir = prepare_model_dir(snapshot, dtype_name)
        self.model_source = source

        want_optimize = bool(optimize) and self.device == "cuda" and "--rp_serve_api" not in sys.argv
        if optimize and not want_optimize:
            logger.info("torch.compile dinonaktifkan (device=%s / mode --rp_serve_api).", self.device)

        from voxcpm import VoxCPM  # lazy import (butuh torch)

        self.model: Any = None
        compile_error: str | None = None
        try:
            self.model = VoxCPM.from_pretrained(
                str(self.model_dir), load_denoiser=False, optimize=want_optimize, device=self.device
            )
            self.optimize = want_optimize
        except Exception as exc:  # noqa: BLE001
            if not want_optimize:
                raise TTSEngineError(
                    f"Gagal memuat VoxCPM2: {type(exc).__name__}: {exc}", refresh_worker=True
                ) from exc
            compile_error = f"{type(exc).__name__}: {exc}"
        # Fallback dilakukan DI LUAR blok except: traceback exception masih memegang model pertama
        # (bobot di VRAM) selama blok except berjalan, sehingga memori baru bisa dibebaskan di sini.
        if compile_error is not None:
            logger.warning("torch.compile/warm-up gagal (%s); memuat ulang tanpa optimize.", compile_error)
            self._load_warnings.append(
                f"torch.compile gagal ({compile_error.split(':', 1)[0]}); model berjalan tanpa kompilasi (lebih lambat)."
            )
            self.model = None
            self._free_cuda(reset_dynamo=True)
            try:
                self.model = VoxCPM.from_pretrained(
                    str(self.model_dir), load_denoiser=False, optimize=False, device=self.device
                )
            except Exception as exc2:  # noqa: BLE001
                raise TTSEngineError(
                    f"Gagal memuat VoxCPM2: {type(exc2).__name__}: {exc2}", refresh_worker=True
                ) from exc2
            self.optimize = False

        self.tts = self.model.tts_model
        self._sr = int(getattr(self.tts, "sample_rate", 48000))
        self._prompt_caches: OrderedDict[tuple[str, str], Any] = OrderedDict()
        self._gpu_name: str | None = None
        self._gpu_total_mb: float | None = None
        if self.device == "cuda":
            props = torch.cuda.get_device_properties(0)
            self._gpu_name = torch.cuda.get_device_name(0)
            self._gpu_total_mb = round(props.total_memory / 2**20, 1)
        self.load_sec = time.perf_counter() - started
        logger.info(
            "VoxCPM2 siap dalam %.1f s | device=%s (%s) dtype=%s optimize=%s sr=%d sumber=%s",
            self.load_sec, self.device, self._gpu_name, self.dtype, self.optimize, self._sr, self.model_source,
        )

    @property
    def sample_rate(self) -> int:
        return self._sr

    def _free_cuda(self, reset_dynamo: bool = False) -> None:
        # Urutan: reset dynamo (melepas graph/cache kompilasi) -> gc -> kembalikan memori ke driver.
        if reset_dynamo:
            try:
                self._torch._dynamo.reset()
            except Exception:  # noqa: BLE001
                logger.debug("torch._dynamo.reset() gagal", exc_info=True)
        gc.collect()
        if self.device == "cuda":
            self._torch.cuda.empty_cache()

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
                if self.device == "cuda":
                    torch.cuda.manual_seed_all(int(seed))
            out_of_memory = False
            try:
                return self._generate_once(text, voice, options, clone_mode)
            except torch.cuda.OutOfMemoryError:
                out_of_memory = True
            except TTSEngineError:
                raise
            except Exception as exc:  # noqa: BLE001
                message = f"{type(exc).__name__}: {exc}"
                if is_fatal_cuda_error(exc):
                    raise TTSEngineError(
                        f"Error CUDA fatal ({message}); worker akan di-restart.", refresh_worker=True
                    ) from exc
                if self.optimize and re.search(r"inductor|dynamo|triton|cudagraph|compile", message, re.IGNORECASE):
                    raise TTSEngineError(
                        f"Error torch.compile saat sintesis ({message}). Bila berulang, set env VOXCPM_OPTIMIZE=0.",
                        refresh_worker=True,
                    ) from exc
                raise
            # Di luar blok except: frame & tensor percobaan yang gagal sudah dilepas, jadi
            # empty_cache benar-benar bisa mengembalikan VRAM sebelum mencoba lagi.
            if out_of_memory and attempt == 0:
                logger.warning("CUDA out of memory; membersihkan cache lalu mencoba sekali lagi.")
                self._free_cuda()
                continue
            self._free_cuda()
            raise TTSEngineError(
                "VRAM GPU habis (CUDA out of memory). Kecilkan max_chars_per_chunk atau pakai GPU VRAM lebih besar.",
                refresh_worker=True,
            )
        raise TTSEngineError("Gagal menghasilkan audio.", refresh_worker=True)  # pragma: no cover

    def info(self) -> dict:
        return {
            "engine": self.engine_name,
            "model_id": self.model_id,
            "revision": self.revision or "main",
            "model_dir": str(self.model_dir),
            "model_source": self.model_source,
            "device": self.device,
            "gpu_name": self._gpu_name,
            "gpu_total_mb": self._gpu_total_mb,
            "dtype": self.dtype,
            "optimize": self.optimize,
            "sample_rate": self._sr,
            "load_sec": round(self.load_sec, 2),
            "default_clone_mode": os.environ.get("VOXCPM_CLONE_MODE", "ref_continuation"),
            "voxcpm_version": _package_version("voxcpm"),
            "torch_version": getattr(self._torch, "__version__", None),
            "warnings": list(self._load_warnings),
        }

    def release_memory(self) -> None:
        self._free_cuda()

    def reset_peak_memory(self) -> None:
        if self.device == "cuda":
            self._torch.cuda.reset_peak_memory_stats()

    def peak_memory_mb(self) -> float | None:
        if self.device != "cuda":
            return None
        return round(self._torch.cuda.max_memory_allocated() / 2**20, 1)


# ---------------------------------------------------------------------------
# Engine palsu (uji tanpa GPU)
# ---------------------------------------------------------------------------


class FakeEngine(BaseTTSEngine):
    """Audio sintetis deterministik (nada harmonik + modulasi) untuk menguji pipeline tanpa model."""

    engine_name = "fake"

    def __init__(self, registry: VoiceRegistry, *, sample_rate: int = 48000, fail_on: str | None = None) -> None:
        super().__init__(registry)
        self._sr = int(sample_rate)
        self._fail_on = fail_on or None

    @property
    def sample_rate(self) -> int:
        return self._sr

    def generate_chunk(
        self, text: str, voice: VoiceProfile, options: SynthesisOptions, seed: int | None, clone_mode: str
    ) -> np.ndarray:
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
        return {
            "engine": self.engine_name,
            "model_id": None,
            "sample_rate": self._sr,
            "device": "cpu",
            "load_sec": 0.0,
            "dtype": "float32",
            "optimize": False,
            "warnings": list(self._load_warnings),
        }


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_engine_from_env() -> BaseTTSEngine:
    """Buat engine dari environment (TTS_ENGINE=voxcpm|fake)."""
    kind = os.environ.get("TTS_ENGINE", "voxcpm").strip().lower() or "voxcpm"
    registry = VoiceRegistry(STORAGE.voices_dir)
    if kind == "fake":
        logger.warning("TTS_ENGINE=fake: memakai audio sintetis (khusus pengujian).")
        return FakeEngine(
            registry,
            sample_rate=int(os.environ.get("FAKE_SAMPLE_RATE", "48000") or 48000),
            fail_on=os.environ.get("FAKE_FAIL_ON") or None,
        )
    if kind != "voxcpm":
        raise TTSEngineError(f"TTS_ENGINE '{kind}' tidak dikenal (pakai 'voxcpm' atau 'fake').")
    return VoxCPMEngine(
        registry,
        model_id=os.environ.get("MODEL_ID", "").strip() or DEFAULT_MODEL_ID,
        revision=os.environ.get("MODEL_REVISION", "").strip() or DEFAULT_MODEL_REVISION,
        device=os.environ.get("VOXCPM_DEVICE", "").strip() or "cuda",
        dtype=os.environ.get("VOXCPM_DTYPE", "").strip() or "auto",
        optimize=env_flag("VOXCPM_OPTIMIZE", True),
    )
