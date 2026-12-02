"""Utilitas DSP audio untuk pipeline TTS: numpy + ffmpeg (subprocess).

Semua fungsi publik bekerja dengan audio mono float32 (nominal [-1, 1]).
Modul ini sengaja TIDAK meng-import torch; tensor diterima lewat duck-typing
(``.detach().float().cpu().numpy()``). PCM dikirim ke/dari ffmpeg sebagai
little-endian float32 lewat stdin/stdout (tanpa file sementara, tanpa shell).
"""

from __future__ import annotations

import functools
import json
import logging
import math
import os
import re
import shutil
import subprocess
from typing import Any, Iterable

import numpy as np

logger = logging.getLogger("tts.audio_utils")

__all__ = [
    "AudioProcessingError",
    "MP3_SAMPLE_RATES",
    "resolve_ffmpeg",
    "ensure_mono_float32",
    "duration_sec",
    "make_silence",
    "trim_silence",
    "apply_fades",
    "concat_with_crossfade",
    "peak_normalize",
    "resample_ffmpeg",
    "measure_loudness",
    "normalize_loudness",
    "encode_mp3",
]

MP3_SAMPLE_RATES: tuple[int, ...] = (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000)

_PCM_CLIP = 4.0  # batas aman nilai sampel sebelum dikirim ke ffmpeg
_STDERR_TAIL_CHARS = 800  # panjang potongan akhir stderr di pesan error
_PEAK_SAFETY_TOLERANCE = 1.0005  # toleransi di atas plafon true-peak sebelum peak safety dipakai
_SILENCE_PEAK = 1e-6  # di bawah ini audio dianggap hening (tidak di-scale)
_BITRATE_PATTERN = re.compile(r"\d{2,3}k")
_JSON_BLOCK_PATTERN = re.compile(r"\{[^{}]*\}")
_LOUDNORM_KEYS = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
# Rentang parameter yang diterima filter loudnorm ffmpeg.
_LOUDNORM_I_RANGE = (-70.0, -5.0)
_LOUDNORM_TP_RANGE = (-9.0, 0.0)
_LOUDNORM_LRA_RANGE = (1.0, 50.0)
# Rentang nilai measured_* / offset yang diterima loudnorm pass 2 (nilai di luar ini ditolak ffmpeg).
_MEASURED_RANGES = {
    "input_i": (-99.0, 0.0),
    "input_tp": (-99.0, 99.0),
    "input_lra": (0.0, 99.0),
    "input_thresh": (-99.0, 0.0),
    "target_offset": (-99.0, 99.0),
}


class AudioProcessingError(RuntimeError):
    """Kegagalan pemrosesan audio (ffmpeg tidak ada/gagal, audio kosong, data tidak valid)."""


# ---------------------------------------------------------------------------
# Validasi argumen
# ---------------------------------------------------------------------------


def _as_sample_rate(value: Any, name: str = "sr") -> int:
    """Validasi sample rate: bilangan bulat > 0 (float bernilai bulat diterima)."""
    rate: int | None = None
    if not isinstance(value, (bool, np.bool_)):
        if isinstance(value, (int, np.integer)):
            rate = int(value)
        elif isinstance(value, (float, np.floating)) and math.isfinite(float(value)) and float(value).is_integer():
            rate = int(value)
    if rate is None or rate <= 0:
        raise ValueError(f"{name} tidak valid: {value!r} (harus bilangan bulat > 0).")
    return rate


def _as_finite_float(value: Any, name: str) -> float:
    """Konversi ke float berhingga; selain itu ValueError."""
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} harus berupa angka, bukan {value!r}.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} harus angka berhingga, bukan {value!r}.")
    return number


def _as_timeout(timeout: Any) -> float | None:
    """Timeout subprocess dalam detik (> 0) atau None (tanpa batas)."""
    if timeout is None:
        return None
    value = _as_finite_float(timeout, "timeout")
    if value <= 0.0:
        raise ValueError(f"timeout harus > 0 detik, bukan {timeout!r}.")
    return value


def _ms_to_samples(ms: Any, sr: int, name: str) -> int:
    """Milidetik -> jumlah sampel (dibulatkan); nilai <= 0 -> 0."""
    value = _as_finite_float(ms, name)
    if value <= 0.0:
        return 0
    return int(round(value * sr / 1000.0))


def _check_range(value: float, bounds: tuple[float, float], name: str) -> float:
    low, high = bounds
    if not low <= value <= high:
        raise ValueError(f"{name} harus di antara {low:g} dan {high:g}, bukan {value:g}.")
    return value


def _loudnorm_params(target_lufs: Any, true_peak_db: Any, lra: Any) -> tuple[float, float, float]:
    """Validasi target loudnorm terhadap rentang yang diterima ffmpeg."""
    target = _check_range(_as_finite_float(target_lufs, "target_lufs"), _LOUDNORM_I_RANGE, "target_lufs")
    peak = _check_range(_as_finite_float(true_peak_db, "true_peak_db"), _LOUDNORM_TP_RANGE, "true_peak_db")
    lra_value = _check_range(_as_finite_float(lra, "lra"), _LOUDNORM_LRA_RANGE, "lra")
    return target, peak, lra_value


def _fmt(value: float) -> str:
    """Format angka untuk argumen filter ffmpeg."""
    return f"{value:.3f}"


# ---------------------------------------------------------------------------
# ffmpeg
# ---------------------------------------------------------------------------


def _find_executable(candidate: str) -> str | None:
    expanded = os.path.expanduser(candidate)
    if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
        return expanded
    return shutil.which(expanded)


def resolve_ffmpeg(explicit: str | None = None) -> str:
    """Cari binary ffmpeg: argumen ``explicit`` -> env ``FFMPEG_BIN`` -> ``PATH``.

    Path yang diberikan secara eksplisit (argumen atau env) tapi tidak ditemukan
    langsung memicu AudioProcessingError (tidak diam-diam memakai ffmpeg lain).
    """
    sources = (("parameter ffmpeg_bin", explicit), ("env FFMPEG_BIN", os.environ.get("FFMPEG_BIN")))
    for source, candidate in sources:
        if candidate is None:
            continue
        text = os.fspath(candidate).strip()
        if not text:
            continue
        found = _find_executable(text)
        if found is None:
            raise AudioProcessingError(
                f"ffmpeg tidak ditemukan di '{text}' ({source}). Periksa path ffmpeg tersebut."
            )
        return found
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise AudioProcessingError(
        "ffmpeg tidak ditemukan. Install ffmpeg (mis. apt-get install ffmpeg) "
        "atau set env FFMPEG_BIN ke path binary ffmpeg."
    )


def _pcm_bytes(x: np.ndarray) -> bytes:
    """Audio -> bytes f32le untuk stdin ffmpeg (di-clip ke [-4, 4])."""
    return np.clip(x, -_PCM_CLIP, _PCM_CLIP).astype("<f4", copy=False).tobytes()


def _decode_f32le(data: bytes) -> np.ndarray:
    """Bytes f32le dari stdout ffmpeg -> array float32 mono baru (writable)."""
    usable = len(data) - (len(data) % 4)
    if usable != len(data):
        logger.warning("Output ffmpeg tidak kelipatan 4 byte; %d byte sisa diabaikan.", len(data) - usable)
    if usable == 0:
        return np.zeros(0, dtype=np.float32)
    samples = np.frombuffer(data, dtype="<f4", count=usable // 4).astype(np.float32)
    if not np.isfinite(samples).all():
        samples[~np.isfinite(samples)] = 0.0
    return samples


def _stderr_tail(stderr: bytes | None, limit: int = _STDERR_TAIL_CHARS) -> str:
    """Potongan akhir stderr ffmpeg (maks. ``limit`` karakter) untuk pesan error."""
    if not stderr:
        return ""
    text = stderr.decode("utf-8", errors="replace").strip()
    if len(text) > limit:
        text = "..." + text[-limit:]
    return text


def _run_ffmpeg(cmd: list[str], payload: bytes, timeout: float | None, task: str) -> subprocess.CompletedProcess:
    """Jalankan ffmpeg (tanpa shell) dengan PCM di stdin; error proses -> AudioProcessingError."""
    logger.debug("ffmpeg (%s): %s", task, " ".join(cmd))
    try:
        return subprocess.run(cmd, input=payload, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise AudioProcessingError(f"ffmpeg ({task}) melebihi batas waktu {timeout:g} detik.") from exc
    except OSError as exc:
        raise AudioProcessingError(f"Gagal menjalankan ffmpeg ({task}): {exc}") from exc


def _ffmpeg_failure(task: str, proc: subprocess.CompletedProcess) -> AudioProcessingError:
    """Bangun AudioProcessingError berisi exit code + potongan akhir stderr."""
    tail = _stderr_tail(proc.stderr)
    if proc.returncode != 0:
        message = f"ffmpeg gagal saat {task} (exit code {proc.returncode})."
    else:
        message = f"ffmpeg tidak menghasilkan output saat {task}."
    if tail:
        message += f" Detail: {tail}"
    return AudioProcessingError(message)


def _is_timeout(exc: BaseException) -> bool:
    return isinstance(exc.__cause__, subprocess.TimeoutExpired)


# ---------------------------------------------------------------------------
# Konversi & utilitas dasar
# ---------------------------------------------------------------------------


def _channel_axis(shape: tuple[int, ...]) -> int:
    """Sumbu channel untuk array 2-D: sumbu berukuran <= 8 (yang terkecil), selain itu sumbu 0."""
    candidates = [axis for axis in (0, 1) if shape[axis] <= 8]
    if not candidates:
        return 0
    return min(candidates, key=lambda axis: (shape[axis], axis))


def _zero_non_finite(x: np.ndarray) -> np.ndarray:
    """Ganti NaN/Inf dengan 0 (array baru bila ada yang diganti; input tidak diubah)."""
    finite = np.isfinite(x)
    if finite.all():
        return x
    return np.where(finite, x, np.float32(0.0)).astype(np.float32, copy=False)


def ensure_mono_float32(wav: Any) -> np.ndarray:
    """Konversi audio (numpy array, list, atau tensor torch) menjadi array 1-D float32 mono.

    Squeeze dimensi berukuran 1; array 2-D dirata-rata pada sumbu channel (sumbu
    berukuran <= 8, selain itu sumbu 0); NaN/Inf -> 0; hasil C-contiguous.
    Nilai integer TIDAK di-rescale (int16 1000 -> 1000.0). Input tidak pernah diubah;
    bila input sudah float32 1-D contiguous dan berhingga, objek yang sama dikembalikan.
    """
    if hasattr(wav, "detach"):
        wav = wav.detach().float().cpu().numpy()
    try:
        arr = np.asarray(wav)
    except (TypeError, ValueError) as exc:
        raise AudioProcessingError("Data audio tidak valid (harus array angka).") from exc
    if not (np.issubdtype(arr.dtype, np.number) or arr.dtype == np.bool_) or np.iscomplexobj(arr):
        raise AudioProcessingError(f"Tipe data audio tidak didukung: {arr.dtype}.")
    arr = np.squeeze(arr)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim > 2:
        raise AudioProcessingError(f"Bentuk audio tidak didukung: {tuple(arr.shape)} (maksimal 2 dimensi).")
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        out = arr.astype(np.float32, copy=False)
        if out.ndim == 2:
            out = _zero_non_finite(out).mean(axis=_channel_axis(out.shape), dtype=np.float32)
    out = _zero_non_finite(out)
    return np.ascontiguousarray(out, dtype=np.float32)


def duration_sec(wav: np.ndarray, sr: int) -> float:
    """Durasi audio dalam detik."""
    rate = _as_sample_rate(sr)
    if getattr(wav, "ndim", None) == 1:
        count = int(wav.shape[0])
    else:
        count = int(ensure_mono_float32(wav).shape[0])
    return count / float(rate)


def make_silence(seconds: float, sr: int) -> np.ndarray:
    """Array hening float32 sepanjang ``round(seconds * sr)`` sampel (negatif -> kosong)."""
    rate = _as_sample_rate(sr)
    value = _as_finite_float(seconds, "seconds")
    return np.zeros(max(0, int(round(value * rate))), dtype=np.float32)


def trim_silence(
    wav: np.ndarray,
    sr: int,
    top_db: float = 40.0,
    floor_db: float = -60.0,
    pad_ms: float = 40.0,
    frame_ms: float = 20.0,
    hop_ms: float = 10.0,
) -> np.ndarray:
    """Potong hening di awal/akhir berdasarkan RMS per frame (dBFS).

    Frame dianggap bersuara bila ``rms_db > max(max_rms_db - top_db, floor_db)``.
    Dipertahankan dari awal frame bersuara pertama dikurangi pad sampai akhir frame
    bersuara terakhir ditambah pad (di-clamp ke batas audio). Tanpa frame bersuara ->
    array kosong. Hasil selalu array baru (bukan view dari input).
    """
    rate = _as_sample_rate(sr)
    top = _as_finite_float(top_db, "top_db")
    if top <= 0.0:
        raise ValueError(f"top_db harus > 0, bukan {top_db!r}.")
    try:
        floor = float(floor_db)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"floor_db harus berupa angka, bukan {floor_db!r}.") from exc
    if math.isnan(floor):
        raise ValueError("floor_db tidak boleh NaN.")
    if _as_finite_float(frame_ms, "frame_ms") <= 0.0 or _as_finite_float(hop_ms, "hop_ms") <= 0.0:
        raise ValueError("frame_ms dan hop_ms harus > 0.")
    frame_len = max(1, _ms_to_samples(frame_ms, rate, "frame_ms"))
    hop = max(1, _ms_to_samples(hop_ms, rate, "hop_ms"))
    pad = _ms_to_samples(pad_ms, rate, "pad_ms")

    x = ensure_mono_float32(wav)
    n = int(x.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    n_frames = 1 + max(0, -(-(n - frame_len) // hop))
    starts = np.arange(n_frames, dtype=np.int64) * hop
    ends = np.minimum(starts + frame_len, n)
    # Energi per frame via prefix-sum float64 (O(n), frame terakhir boleh parsial).
    csum = np.square(x, dtype=np.float64)
    np.cumsum(csum, out=csum)
    upper = csum[ends - 1]
    lower = np.where(starts > 0, csum[np.maximum(starts - 1, 0)], 0.0)
    mean_sq = np.maximum(upper - lower, 0.0) / (ends - starts)
    with np.errstate(divide="ignore"):
        rms_db = 10.0 * np.log10(mean_sq)
    threshold = max(float(rms_db.max()) - top, floor)
    voiced = np.flatnonzero(rms_db > threshold)
    if voiced.size == 0:
        return np.zeros(0, dtype=np.float32)
    begin = max(0, int(starts[voiced[0]]) - pad)
    finish = min(n, int(ends[voiced[-1]]) + pad)
    return x[begin:finish].copy()


@functools.lru_cache(maxsize=64)
def _fade_in_curve(n: int) -> np.ndarray:
    """Kurva fade-in raised-cosine sepanjang n: mulai 0, naik mulus mendekati 1 (read-only)."""
    k = np.arange(n, dtype=np.float64)
    curve = (0.5 - 0.5 * np.cos(np.pi * k / n)).astype(np.float32)
    curve.setflags(write=False)
    return curve


def apply_fades(wav: np.ndarray, sr: int, fade_in_ms: float = 0.0, fade_out_ms: float = 0.0) -> np.ndarray:
    """Fade-in/fade-out raised-cosine; sampel pertama (fade-in) dan terakhir (fade-out) = 0.

    Panjang fade di-clamp ke panjang audio. Selalu mengembalikan array baru.
    """
    rate = _as_sample_rate(sr)
    n_in = _ms_to_samples(fade_in_ms, rate, "fade_in_ms")
    n_out = _ms_to_samples(fade_out_ms, rate, "fade_out_ms")
    out = ensure_mono_float32(wav).copy()
    n = int(out.shape[0])
    n_in = min(n, n_in)
    n_out = min(n, n_out)
    if n_in > 0:
        out[:n_in] *= _fade_in_curve(n_in)
    if n_out > 0:
        out[n - n_out :] *= _fade_in_curve(n_out)[::-1]
    return out


@functools.lru_cache(maxsize=64)
def _equal_power_curves(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Kurva crossfade equal-power (fade_out = cos, fade_in = sin) sepanjang n (read-only)."""
    theta = (np.arange(n, dtype=np.float64) + 0.5) * (np.pi / (2.0 * n))
    fade_out = np.cos(theta).astype(np.float32)
    fade_in = np.sin(theta).astype(np.float32)
    fade_out.setflags(write=False)
    fade_in.setflags(write=False)
    return fade_out, fade_in


def concat_with_crossfade(pieces: Iterable[Any], sr: int, crossfade_ms: float = 30.0) -> tuple[np.ndarray, list[int]]:
    """Gabungkan potongan audio dengan crossfade equal-power (overlap-add, O(total sampel)).

    Untuk tiap sambungan antara dua potongan tidak kosong yang berurutan (potongan
    kosong dilewati, tidak membuat sambungan): ``n = min(round(crossfade_ms*sr/1000),
    len(prev)//2, len(cur)//2)`` sampel di-overlap. Potongan kosong tidak menambah
    sampel; start-nya = posisi tulis saat itu (akhir output sejauh ini).
    Mengembalikan ``(audio, starts)`` dengan ``starts[i]`` = indeks sampel output tempat
    potongan i mulai. Panjang output = jumlah panjang - jumlah overlap. Input tidak diubah.
    """
    rate = _as_sample_rate(sr)
    xf_ms = _as_finite_float(crossfade_ms, "crossfade_ms")
    max_overlap = int(round(xf_ms * rate / 1000.0)) if xf_ms > 0.0 else 0
    arrays = [ensure_mono_float32(piece) for piece in pieces]

    # Pass 1: hitung posisi & overlap (tanpa menyalin data).
    starts: list[int] = []
    overlaps: list[int] = []
    position = 0
    prev_len = 0
    for arr in arrays:
        length = int(arr.shape[0])
        if length == 0:
            starts.append(position)
            overlaps.append(0)
            continue
        overlap = min(max_overlap, prev_len // 2, length // 2) if prev_len > 0 else 0
        start = position - overlap
        starts.append(start)
        overlaps.append(overlap)
        position = start + length
        prev_len = length

    # Pass 2: tulis ke buffer yang sudah dialokasikan sekali.
    out = np.zeros(position, dtype=np.float32)
    for arr, start, overlap in zip(arrays, starts, overlaps):
        length = int(arr.shape[0])
        if length == 0:
            continue
        if overlap > 0:
            fade_out, fade_in = _equal_power_curves(overlap)
            region = out[start : start + overlap]
            region *= fade_out
            region += arr[:overlap] * fade_in
            out[start + overlap : start + length] = arr[overlap:]
        else:
            out[start : start + length] = arr
    return out, starts


def peak_normalize(wav: np.ndarray, peak_db: float = -1.0) -> np.ndarray:
    """Scale agar max|x| == 10**(peak_db/20); bila max|x| < 1e-6 kembalikan salinan apa adanya."""
    target = 10.0 ** (_as_finite_float(peak_db, "peak_db") / 20.0)
    x = ensure_mono_float32(wav)
    if x.size == 0:
        return x.copy()
    peak = float(np.max(np.abs(x)))
    if peak < _SILENCE_PEAK:
        return x.copy()
    return (x * np.float32(target / peak)).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Operasi berbasis ffmpeg
# ---------------------------------------------------------------------------


def resample_ffmpeg(
    wav: np.ndarray,
    sr: int,
    out_sr: int,
    ffmpeg_bin: str | None = None,
    timeout: float = 300.0,
) -> np.ndarray:
    """Resample audio mono via ffmpeg (aresample). sr == out_sr -> salinan identik."""
    rate = _as_sample_rate(sr)
    target = _as_sample_rate(out_sr, "out_sr")
    limit = _as_timeout(timeout)
    x = ensure_mono_float32(wav)
    if rate == target:
        return x.copy()
    if x.size == 0:
        return np.zeros(0, dtype=np.float32)
    ffmpeg = resolve_ffmpeg(ffmpeg_bin)
    cmd = [
        ffmpeg, "-hide_banner", "-nostats", "-loglevel", "error",
        "-f", "f32le", "-ar", str(rate), "-ac", "1", "-i", "pipe:0",
        "-ar", str(target), "-ac", "1", "-f", "f32le", "pipe:1",
    ]
    task = f"resample {rate} Hz -> {target} Hz"
    proc = _run_ffmpeg(cmd, _pcm_bytes(x), limit, task)
    if proc.returncode != 0:
        raise _ffmpeg_failure(task, proc)
    y = _decode_f32le(proc.stdout)
    if y.size == 0:
        raise _ffmpeg_failure(task, proc)
    return y


def _parse_loudnorm_json(stderr: bytes | None) -> dict | None:
    """Ambil blok JSON TERAKHIR dari stderr loudnorm; nilai non-finite/rusak -> None."""
    if not stderr:
        return None
    text = stderr.decode("utf-8", errors="replace")
    blocks = _JSON_BLOCK_PATTERN.findall(text)
    if not blocks:
        return None
    try:
        data = json.loads(blocks[-1])
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    result: dict[str, float] = {}
    for key in _LOUDNORM_KEYS:
        try:
            value = float(data[key])
        except (KeyError, TypeError, ValueError):
            return None
        if not math.isfinite(value):
            return None
        result[key] = value
    return result


def measure_loudness(
    wav: np.ndarray,
    sr: int,
    *,
    target_lufs: float = -16.0,
    true_peak_db: float = -1.5,
    lra: float = 11.0,
    ffmpeg_bin: str | None = None,
    timeout: float = 300.0,
) -> dict | None:
    """Ukur loudness (loudnorm pass 1, EBU R128).

    Mengembalikan float ``{"input_i", "input_tp", "input_lra", "input_thresh",
    "target_offset"}`` atau None bila audio kosong/terlalu pendek/hening (nilai non-finite)
    atau output tidak bisa di-parse. Kegagalan proses ffmpeg -> AudioProcessingError.
    """
    rate = _as_sample_rate(sr)
    target, peak, lra_value = _loudnorm_params(target_lufs, true_peak_db, lra)
    limit = _as_timeout(timeout)
    x = ensure_mono_float32(wav)
    if x.size == 0:
        return None
    ffmpeg = resolve_ffmpeg(ffmpeg_bin)
    filter_arg = f"loudnorm=I={_fmt(target)}:TP={_fmt(peak)}:LRA={_fmt(lra_value)}:print_format=json"
    cmd = [
        ffmpeg, "-hide_banner", "-nostats",
        "-f", "f32le", "-ar", str(rate), "-ac", "1", "-i", "pipe:0",
        "-af", filter_arg, "-f", "null", "-",
    ]
    task = "pengukuran loudness"
    proc = _run_ffmpeg(cmd, _pcm_bytes(x), limit, task)
    if proc.returncode != 0:
        raise _ffmpeg_failure(task, proc)
    stats = _parse_loudnorm_json(proc.stderr)
    if stats is None:
        logger.info("Loudness tidak terukur (audio %.2f s terlalu pendek/hening).", x.size / rate)
    return stats


def _peak_path(
    x: np.ndarray,
    sr: int,
    out_sr: int,
    peak_db: float,
    ffmpeg_bin: str | None,
    timeout: float | None,
) -> np.ndarray:
    """Normalisasi peak lalu resample bila perlu."""
    y = peak_normalize(x, peak_db)
    if out_sr != sr:
        y = resample_ffmpeg(y, sr, out_sr, ffmpeg_bin=ffmpeg_bin, timeout=timeout)
    return y


def _loudnorm_second_pass(
    x: np.ndarray,
    sr: int,
    out_sr: int,
    stats: dict,
    target: float,
    peak: float,
    lra_value: float,
    ffmpeg_bin: str | None,
    timeout: float | None,
) -> np.ndarray:
    """loudnorm pass 2 (linear=true bila memungkinkan) memakai hasil pengukuran pass 1."""
    measured = {key: min(max(stats[key], low), high) for key, (low, high) in _MEASURED_RANGES.items()}
    filter_arg = (
        f"loudnorm=I={_fmt(target)}:TP={_fmt(peak)}:LRA={_fmt(lra_value)}"
        f":measured_I={_fmt(measured['input_i'])}"
        f":measured_TP={_fmt(measured['input_tp'])}"
        f":measured_LRA={_fmt(measured['input_lra'])}"
        f":measured_thresh={_fmt(measured['input_thresh'])}"
        f":offset={_fmt(measured['target_offset'])}"
        ":linear=true:print_format=summary"
    )
    ffmpeg = resolve_ffmpeg(ffmpeg_bin)
    cmd = [
        ffmpeg, "-hide_banner", "-nostats",
        "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
        "-af", filter_arg, "-ar", str(out_sr), "-ac", "1", "-f", "f32le", "pipe:1",
    ]
    task = "normalisasi loudness"
    proc = _run_ffmpeg(cmd, _pcm_bytes(x), timeout, task)
    if proc.returncode != 0:
        raise _ffmpeg_failure(task, proc)
    y = _decode_f32le(proc.stdout)
    if y.size == 0:
        raise _ffmpeg_failure(task, proc)
    match = re.search(r"Normalization Type:\s*(\w+)", proc.stderr.decode("utf-8", errors="replace"))
    logger.debug("loudnorm pass 2: tipe normalisasi %s", match.group(1) if match else "tidak diketahui")
    return y


def normalize_loudness(
    wav: np.ndarray,
    sr: int,
    *,
    target_lufs: float | None = -16.0,
    true_peak_db: float = -1.5,
    lra: float = 11.0,
    out_sr: int | None = None,
    ffmpeg_bin: str | None = None,
    timeout: float = 300.0,
) -> tuple[np.ndarray, int, dict]:
    """Normalisasi loudness 2-pass (ffmpeg loudnorm) dengan fallback ke normalisasi peak.

    - ``target_lufs=None`` -> peak normalize ke ``true_peak_db`` (mode "peak").
    - Loudness tak terukur (terlalu pendek/hening) atau ffmpeg gagal (selain timeout) ->
      peak normalize (mode "peak_fallback", alasan di ``info["reason"]``).
    - Selain itu loudnorm 2-pass (mode "loudnorm_2pass").
    Setelahnya, bila max|x| melebihi plafon true-peak (toleransi 0.05%), audio di-peak
    normalize ke ``true_peak_db`` dan ``info["peak_safety_applied"] = True``.
    Mengembalikan ``(audio float32 mono, sample_rate_aktual, info)``.
    """
    rate = _as_sample_rate(sr)
    final_sr = rate if out_sr is None else _as_sample_rate(out_sr, "out_sr")
    peak_db = _as_finite_float(true_peak_db, "true_peak_db")
    limit = _as_timeout(timeout)
    x = ensure_mono_float32(wav)
    if x.size == 0:
        raise AudioProcessingError("Audio kosong; tidak ada yang bisa dinormalisasi.")

    info: dict[str, Any]
    if target_lufs is None:
        y = _peak_path(x, rate, final_sr, peak_db, ffmpeg_bin, limit)
        info = {"mode": "peak", "target_lufs": None, "true_peak_db": peak_db}
    else:
        target, peak_db, lra_value = _loudnorm_params(target_lufs, peak_db, lra)
        reason: str | None = None
        y = np.zeros(0, dtype=np.float32)
        stats: dict | None = None
        try:
            stats = measure_loudness(
                x, rate, target_lufs=target, true_peak_db=peak_db, lra=lra_value,
                ffmpeg_bin=ffmpeg_bin, timeout=limit,
            )
            if stats is None:
                reason = "Loudness tidak dapat diukur (audio terlalu pendek atau hening); dipakai normalisasi peak."
            else:
                y = _loudnorm_second_pass(x, rate, final_sr, stats, target, peak_db, lra_value, ffmpeg_bin, limit)
        except AudioProcessingError as exc:
            if _is_timeout(exc):
                raise
            logger.warning("loudnorm gagal, fallback ke normalisasi peak: %s", exc)
            reason = f"Normalisasi loudness gagal ({exc}); dipakai normalisasi peak."
        if reason is not None or stats is None:
            y = _peak_path(x, rate, final_sr, peak_db, ffmpeg_bin, limit)
            info = {
                "mode": "peak_fallback",
                "reason": reason,
                "target_lufs": target,
                "true_peak_db": peak_db,
            }
        else:
            info = {
                "mode": "loudnorm_2pass",
                "input_lufs": stats["input_i"],
                "input_true_peak": stats["input_tp"],
                "input_lra": stats["input_lra"],
                "target_lufs": target,
                "true_peak_db": peak_db,
            }

    ceiling = 10.0 ** (peak_db / 20.0)
    if y.size and float(np.max(np.abs(y))) > ceiling * _PEAK_SAFETY_TOLERANCE:
        y = peak_normalize(y, peak_db)
        info["peak_safety_applied"] = True
    return np.ascontiguousarray(y, dtype=np.float32), final_sr, info


def _mp3_output_rate(rate: int) -> int:
    """Sample rate valid MP3; selain daftar -> 48000 bila > 44100, selain itu 44100."""
    if rate in MP3_SAMPLE_RATES:
        return rate
    return 48000 if rate > 44100 else 44100


def encode_mp3(
    wav: np.ndarray,
    sr: int,
    *,
    bitrate: str = "128k",
    out_sr: int | None = None,
    ffmpeg_bin: str | None = None,
    timeout: float = 300.0,
) -> bytes:
    """Encode audio mono ke MP3 CBR (libmp3lame) dan kembalikan bytes-nya.

    ``bitrate`` harus berformat ``"<angka>k"`` dalam rentang 32k-320k (selain itu ValueError).
    Sample rate output = ``out_sr`` (atau ``sr``); bila bukan rate MP3 yang valid,
    di-resample ke 48000 (rate > 44100) atau 44100.
    """
    if not isinstance(bitrate, str) or _BITRATE_PATTERN.fullmatch(bitrate) is None:
        raise ValueError(f"Bitrate MP3 tidak valid: {bitrate!r}. Gunakan format seperti '128k' (32k-320k).")
    if not 32 <= int(bitrate[:-1]) <= 320:
        raise ValueError(f"Bitrate MP3 {bitrate!r} di luar rentang 32k-320k.")
    rate = _as_sample_rate(sr)
    requested = rate if out_sr is None else _as_sample_rate(out_sr, "out_sr")
    target = _mp3_output_rate(requested)
    if target != requested:
        logger.info("Sample rate %d Hz tidak didukung MP3; di-resample ke %d Hz.", requested, target)
    limit = _as_timeout(timeout)
    x = ensure_mono_float32(wav)
    if x.size == 0:
        raise AudioProcessingError("Audio kosong; tidak bisa di-encode ke MP3.")
    ffmpeg = resolve_ffmpeg(ffmpeg_bin)
    cmd = [
        ffmpeg, "-hide_banner", "-nostats", "-loglevel", "error",
        "-f", "f32le", "-ar", str(rate), "-ac", "1", "-i", "pipe:0",
    ]
    if target != rate:
        cmd += ["-ar", str(target)]
    cmd += ["-ac", "1", "-c:a", "libmp3lame", "-b:a", bitrate, "-f", "mp3", "pipe:1"]
    task = "encode MP3"
    proc = _run_ffmpeg(cmd, _pcm_bytes(x), limit, task)
    if proc.returncode != 0 or not proc.stdout:
        raise _ffmpeg_failure(task, proc)
    return bytes(proc.stdout)
