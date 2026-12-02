"""Unit test audio_utils (butuh numpy + ffmpeg; set FFMPEG_BIN bila ffmpeg tidak di PATH)."""

from __future__ import annotations

import subprocess
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import numpy as np

    HAVE_NUMPY = True
except ImportError:  # pragma: no cover
    HAVE_NUMPY = False

if HAVE_NUMPY:
    import audio_utils as au

    try:
        FFMPEG = au.resolve_ffmpeg()
    except au.AudioProcessingError:
        FFMPEG = None
else:  # pragma: no cover
    FFMPEG = None

SR = 48000


def sine(seconds: float, freq: float = 220.0, amp: float = 0.5, sr: int = SR):
    t = np.arange(int(round(seconds * sr))) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def decode_mp3(data: bytes, sr: int = SR):
    proc = subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(sr), "pipe:1"],
        input=data, capture_output=True, check=True,
    )
    return np.frombuffer(proc.stdout, dtype="<f4")


@unittest.skipUnless(HAVE_NUMPY, "numpy tidak tersedia")
class BasicDspTest(unittest.TestCase):
    def test_ensure_mono(self):
        self.assertEqual(au.ensure_mono_float32([0.1, 0.2]).dtype, np.float32)
        stereo = np.stack([np.ones(100), np.zeros(100)], axis=1)
        np.testing.assert_allclose(au.ensure_mono_float32(stereo), 0.5)
        np.testing.assert_allclose(au.ensure_mono_float32(stereo.T), 0.5)
        dirty = np.array([1.0, np.nan, np.inf, -np.inf], dtype=np.float32)
        np.testing.assert_array_equal(au.ensure_mono_float32(dirty), [1.0, 0.0, 0.0, 0.0])

        class FakeTensor:
            def __init__(self, arr):
                self.arr = arr

            def detach(self):
                return self

            def float(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self.arr

        out = au.ensure_mono_float32(FakeTensor(np.ones((1, 50), dtype=np.float64)))
        self.assertEqual(out.shape, (50,))
        self.assertEqual(out.dtype, np.float32)

    def test_make_silence_and_duration(self):
        self.assertEqual(au.make_silence(0.5, SR).shape[0], 24000)
        self.assertEqual(au.make_silence(-1, SR).shape[0], 0)
        self.assertAlmostEqual(au.duration_sec(np.zeros(SR), SR), 1.0)

    def test_trim_silence(self):
        x = np.concatenate([np.zeros(SR), sine(1.0), np.zeros(SR)])
        y = au.trim_silence(x, SR, pad_ms=40)
        self.assertAlmostEqual(y.shape[0] / SR, 1.0 + 0.08, delta=0.04)
        self.assertEqual(au.trim_silence(np.zeros(SR), SR).shape[0], 0)
        y[0] = 123.0
        self.assertNotEqual(x[SR - 1920], 123.0)
        self.assertFalse(np.shares_memory(x, au.trim_silence(x, SR)))

    def test_apply_fades(self):
        x = np.ones(1000, dtype=np.float32)
        y = au.apply_fades(x, 1000, fade_in_ms=100, fade_out_ms=100)
        self.assertEqual(y[0], 0.0)
        self.assertLess(y[-1], 0.05)
        self.assertEqual(y[500], 1.0)
        self.assertEqual(x[0], 1.0)

    def test_concat_lengths_offsets_and_no_mutation(self):
        a, b, c = sine(1.0), sine(0.5, 330), sine(0.25, 440)
        copies = [a.copy(), b.copy(), c.copy()]
        out, starts = au.concat_with_crossfade([a, np.zeros(0, np.float32), b, c], SR, crossfade_ms=30)
        n = int(round(0.03 * SR))
        self.assertEqual(out.shape[0], a.size + b.size + c.size - 2 * n)
        self.assertEqual(starts, [0, a.size, a.size - n, a.size - n + b.size - n])
        for original, copy in zip((a, b, c), copies):
            np.testing.assert_array_equal(original, copy)

    def test_concat_zero_and_tiny(self):
        a, b = sine(0.1), sine(0.1, 330)
        out, starts = au.concat_with_crossfade([a, b], SR, crossfade_ms=0)
        np.testing.assert_array_equal(out, np.concatenate([a, b]))
        self.assertEqual(starts, [0, a.size])
        tiny = np.ones(10, dtype=np.float32)
        out2, starts2 = au.concat_with_crossfade([a, tiny, b], SR, crossfade_ms=30)
        self.assertEqual(out2.shape[0], a.size + 10 + b.size - 5 - 5)
        self.assertEqual(starts2[1], a.size - 5)

    def test_concat_no_click(self):
        t = np.arange(SR) / SR
        a = (0.5 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
        b = (0.5 * np.sin(2 * np.pi * 200 * t + 1.0)).astype(np.float32)
        out, _ = au.concat_with_crossfade([a, b], SR, crossfade_ms=30)
        max_step = float(np.max(np.abs(np.diff(out))))
        natural = float(np.max(np.abs(np.diff(a))))
        self.assertLess(max_step, natural * 2.0)

    def test_concat_performance(self):
        rng = np.random.default_rng(0)
        pieces = [rng.standard_normal(int(3.0 * SR)).astype(np.float32) * 0.1 for _ in range(200)]
        start = time.perf_counter()
        out, starts = au.concat_with_crossfade(pieces, SR, crossfade_ms=30)
        self.assertLess(time.perf_counter() - start, 2.0)
        self.assertEqual(len(starts), 200)
        self.assertGreater(out.shape[0], 590 * SR)

    def test_peak_normalize(self):
        y = au.peak_normalize(sine(0.5, amp=0.1), -1.0)
        self.assertAlmostEqual(float(np.max(np.abs(y))), 10 ** (-1 / 20), places=4)
        silent = np.zeros(100, dtype=np.float32)
        self.assertEqual(float(np.max(np.abs(au.peak_normalize(silent)))), 0.0)


@unittest.skipUnless(HAVE_NUMPY and FFMPEG, "numpy/ffmpeg tidak tersedia")
class FfmpegTest(unittest.TestCase):
    @staticmethod
    def speech_like(seconds: float = 8.0, amp: float = 0.05):
        rng = np.random.default_rng(42)
        t = np.arange(int(seconds * SR)) / SR
        noise = rng.standard_normal(t.size)
        envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t) ** 2
        return (amp * noise * envelope).astype(np.float32)

    def test_resample(self):
        y = au.resample_ffmpeg(sine(1.0), SR, 24000)
        self.assertAlmostEqual(y.shape[0], 24000, delta=200)
        np.testing.assert_array_equal(au.resample_ffmpeg(sine(0.1), SR, SR), sine(0.1))

    def test_measure_loudness(self):
        stats = au.measure_loudness(self.speech_like(), SR)
        self.assertIsNotNone(stats)
        self.assertTrue(all(np.isfinite(v) for v in stats.values()))
        self.assertIsNone(au.measure_loudness(np.zeros(5 * SR, dtype=np.float32), SR))

    def test_normalize_loudness_two_pass(self):
        y, sr, info = au.normalize_loudness(self.speech_like(), SR, target_lufs=-16.0, true_peak_db=-1.5)
        self.assertEqual(sr, SR)
        self.assertEqual(info["mode"], "loudnorm_2pass")
        measured = au.measure_loudness(y, SR)
        self.assertAlmostEqual(measured["input_i"], -16.0, delta=1.0)
        self.assertLessEqual(float(np.max(np.abs(y))), 10 ** (-1.5 / 20) * 1.0006)

    def test_normalize_loudness_variants(self):
        y, sr, info = au.normalize_loudness(self.speech_like(), SR, target_lufs=-16.0, out_sr=24000)
        self.assertEqual(sr, 24000)
        self.assertAlmostEqual(y.shape[0], 8 * 24000, delta=400)
        y2, sr2, info2 = au.normalize_loudness(sine(1.0, amp=0.1), SR, target_lufs=None, true_peak_db=-3.0)
        self.assertEqual(info2["mode"], "peak")
        self.assertAlmostEqual(float(np.max(np.abs(y2))), 10 ** (-3 / 20), places=3)
        y3, _, info3 = au.normalize_loudness(sine(0.3, amp=0.2), SR)
        self.assertGreater(y3.shape[0], 0)
        self.assertIn(info3["mode"], ("loudnorm_2pass", "peak_fallback"))
        with self.assertRaises(au.AudioProcessingError):
            au.normalize_loudness(np.zeros(0, dtype=np.float32), SR)

    def test_encode_mp3(self):
        x = self.speech_like(10.0, amp=0.2)
        data = au.encode_mp3(x, SR, bitrate="128k")
        self.assertTrue(data[:3] == b"ID3" or (data[0] == 0xFF and (data[1] & 0xE0) == 0xE0))
        decoded = decode_mp3(data)
        self.assertAlmostEqual(decoded.shape[0] / SR, 10.0, delta=0.06)
        self.assertAlmostEqual(len(data) / 10.0, 16000, delta=16000 * 0.15)

    def test_encode_mp3_validation_and_resample(self):
        with self.assertRaises(ValueError):
            au.encode_mp3(sine(0.5), SR, bitrate="128")
        with self.assertRaises(ValueError):
            au.encode_mp3(sine(0.5), SR, bitrate="999k")
        data = au.encode_mp3(sine(1.0, sr=47000), 47000, bitrate="64k")
        self.assertGreater(len(data), 1000)
        with self.assertRaises(au.AudioProcessingError):
            au.encode_mp3(sine(0.5), SR, ffmpeg_bin="/tidak/ada/ffmpeg")
        with self.assertRaises(au.AudioProcessingError):
            au.encode_mp3(np.zeros(0, dtype=np.float32), SR)


if __name__ == "__main__":
    unittest.main()
