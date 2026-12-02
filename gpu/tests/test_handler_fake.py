"""Uji end-to-end handler.handler() dengan FakeEngine (tanpa GPU/model; butuh numpy, soundfile, ffmpeg)."""

from __future__ import annotations

import base64
import importlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import numpy as np
    import soundfile as sf

    import audio_utils

    try:
        FFMPEG = audio_utils.resolve_ffmpeg()
    except audio_utils.AudioProcessingError:
        FFMPEG = None
    HAVE_DEPS = True
except ImportError:  # pragma: no cover
    HAVE_DEPS = False
    FFMPEG = None

SR = 48000
CANONICAL = (
    "[semangat] Pernah kepikiran enggak sih kenapa harga server bisa beda jauh? [jeda 1.2s] "
    "[serius] Di video ini kita bedah hitungannya satu per satu. [B-roll: grafik]"
)


def write_voice(folder: Path, name: str, seconds: float = 8.0) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * SR)) / SR
    sf.write(str(folder / f"{name}.wav"), (0.2 * np.sin(2 * np.pi * 160 * t)).astype(np.float32), SR, subtype="PCM_16")
    (folder / f"{name}.txt").write_text("Halo, ini contoh suara saya.\n", encoding="utf-8")


@unittest.skipUnless(HAVE_DEPS and FFMPEG, "numpy/soundfile/ffmpeg tidak tersedia")
class HandlerFakeEngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.volume = Path(tempfile.mkdtemp(prefix="tts-test-volume-"))
        write_voice(cls.volume / "voices", "default")
        write_voice(cls.volume / "voices", "santai")
        (cls.volume / "lexicon.json").write_text(json.dumps({"GPU": "ji pi yu"}), encoding="utf-8")
        cls._old_env = {k: os.environ.get(k) for k in ("TTS_ENGINE", "VOLUME_ROOT", "VOICES_DIR", "LEXICON_PATH")}
        os.environ.update(TTS_ENGINE="fake", VOLUME_ROOT=str(cls.volume), VOICES_DIR="", LEXICON_PATH="")
        import tts_engine

        cls.tts_engine = tts_engine
        tts_engine.STORAGE = tts_engine.configure_storage()
        cls.handler = importlib.import_module("handler")
        cls.handler.ENGINE = None
        cls.handler.ENGINE_ERROR = None
        cls.handler._ENGINE_ATTEMPTED = False
        cls.handler.JOBS_HANDLED = 0

    @classmethod
    def tearDownClass(cls):
        for key, value in cls._old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        shutil.rmtree(cls.volume, ignore_errors=True)

    def run_job(self, job_input):
        result = self.handler.handle_job({"id": "local_test", "input": job_input})
        json.dumps(result, allow_nan=False)
        return result

    def decode(self, b64: str):
        data = base64.b64decode(b64)
        proc = subprocess.run(
            [FFMPEG, "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(SR), "pipe:1"],
            input=data, capture_output=True, check=True,
        )
        return data, np.frombuffer(proc.stdout, dtype="<f4")

    def test_success_tagged_script(self):
        out = self.run_job({"script": CANONICAL + " Pakai GPU murah.", "output_name": "video 01!"})
        self.assertEqual(out["status"], "success", out)
        self.assertEqual(out["output_name"], "video-01")
        data, pcm = self.decode(out["audio_base64"])
        self.assertEqual(len(data), out["size_bytes"])
        self.assertTrue(data[:3] == b"ID3" or data[0] == 0xFF)
        self.assertAlmostEqual(pcm.shape[0] / SR, out["duration_sec"], delta=0.1)
        self.assertEqual((out["mime_type"], out["channels"], out["bitrate"], out["sample_rate"]), ("audio/mpeg", 1, "128k", SR))
        starts = [seg["start_sec"] for seg in out["segments"]]
        self.assertEqual(starts, sorted(starts))
        self.assertEqual(out["segments"][0]["emotion"], "semangat")
        self.assertIn("ji pi yu", out["segments"][1]["text"])
        self.assertTrue(any("[B-roll: grafik]" in w for w in out["warnings"]))
        self.assertEqual(out["loudness"]["mode"], "loudnorm_2pass")
        for key in ("parse_sec", "tts_sec", "postprocess_sec", "total_sec"):
            self.assertIn(key, out["timings"])
        self.assertEqual(out["engine"]["engine"], "fake")
        self.assertIn("cold_start", out["worker"])

    def test_structured_segments_and_options(self):
        out = self.run_job({
            "segments": [
                {"text": "Halo semuanya!", "emotion": "semangat", "pause_after": 0.5},
                {"text": "Bagian santai.", "emotion": "santai"},
            ],
            "options": {"mp3_bitrate": "64k", "output_sample_rate": 24000, "target_lufs": None,
                        "return_timeline": False, "seed": 3, "lexicon": {"Halo": "Hai"}},
        })
        self.assertEqual(out["status"], "success", out)
        self.assertEqual((out["bitrate"], out["sample_rate"]), ("64k", 24000))
        self.assertNotIn("segments", out)
        self.assertEqual(out["loudness"]["mode"], "peak")

    def test_inline_voice(self):
        buffer = io.BytesIO()
        t = np.arange(6 * SR) / SR
        sf.write(buffer, (0.2 * np.sin(2 * np.pi * 300 * t)).astype(np.float32), SR, format="WAV", subtype="PCM_16")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        out = self.run_job({
            "script": "[marah] Kenapa begini?",
            "voices_inline": {"marah": {"audio_base64": encoded, "text": "Kenapa harus begini terus."}},
        })
        self.assertEqual(out["status"], "success", out)
        self.assertEqual(out["segments"][0]["voice"], "marah")

    def test_invalid_inputs(self):
        cases = [
            {"script": "Halo.", "options": {"bogus": 1}},
            {"script": "   "},
            {"script": "a", "segments": [{"text": "b"}]},
            {"script": "a", "text": "b"},
            {"script": "Halo.", "extra": True},
            {"script": "Halo.", "options": {"crossfade_ms": 500}},
            {"script": "Halo.", "options": {"normalize_text": "ya"}},
            {"script": "Halo.", "options": {"mp3_bitrate": "320k"}},
            {"segments": [{"text": "a", "pause_after": "x"}]},
            {"script": "Halo.", "voices_inline": {"x": {"audio_base64": "!!"}}},
            {"action": "hapus"},
        ]
        for case in cases:
            with self.subTest(case=case):
                out = self.run_job(case)
                self.assertEqual(out.get("error_type"), "invalid_input", out)
                self.assertIn("error", out)
        out = self.handler.handle_job({"id": "x", "input": None})
        self.assertEqual(out["error_type"], "invalid_input")

    def test_missing_default_voice(self):
        original = self.handler.ENGINE
        try:
            empty = self.volume / "kosong"
            empty.mkdir(exist_ok=True)
            self.handler.ENGINE = self.tts_engine.FakeEngine(self.tts_engine.VoiceRegistry(empty))
            out = self.run_job({"script": "Halo semuanya."})
            self.assertEqual(out["error_type"], "voice_not_found", out)
            self.assertIn("default.wav", out["error"])
        finally:
            self.handler.ENGINE = original

    def test_bitrate_ladder_and_preflight(self):
        sentence = "Ini kalimat panjang untuk menguji batas ukuran keluaran audio. "
        out = self.run_job({"script": sentence * 14, "options": {"max_output_mb": 1.0}})
        if "error" in out:
            self.assertIn("terlalu", out["error"])
        else:
            self.assertNotEqual(out["bitrate"], "128k")
            self.assertTrue(any("diturunkan" in w for w in out["warnings"]))
            self.assertLessEqual(len(json.dumps(out)), 1024 * 1024)
        huge = self.run_job({"script": sentence * 60, "options": {"max_output_mb": 1.0}})
        self.assertEqual(huge["error_type"], "invalid_input")
        self.assertIn("terlalu panjang", huge["error"])

    def test_info_actions(self):
        for action in ("health", "warmup"):
            out = self.run_job({"action": action})
            self.assertIn(out["status"], ("ok", "warm"))
            self.assertIn("default", out["voices"])
            self.assertEqual(out["engine"]["engine"], "fake")
        listed = self.run_job({"action": "list_voices"})
        self.assertEqual({v["name"] for v in listed["voices"]}, {"default", "santai"})

    def test_engine_failure_is_returned_not_raised(self):
        original = self.handler.ENGINE
        try:
            self.handler.ENGINE = self.tts_engine.FakeEngine(
                self.tts_engine.VoiceRegistry(self.volume / "voices"), fail_on="RUSAK"
            )
            out = self.run_job({"script": "Kalimat RUSAK ini."})
            self.assertEqual(out["error_type"], "internal_error")
            self.assertIn("fake failure", out["error"])
        finally:
            self.handler.ENGINE = original

    def test_async_handler_and_cancellation(self):
        import asyncio
        import time

        result = asyncio.run(self.handler.handler({"id": "async-ok", "input": {"script": "Halo semuanya."}}))
        self.assertEqual(result["status"], "success", result)

        te = self.tts_engine

        class SlowEngine(te.FakeEngine):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.calls = 0

            def generate_chunk(self, text, voice, options, seed, clone_mode):
                self.calls += 1
                time.sleep(0.15)
                return super().generate_chunk(text, voice, options, seed, clone_mode)

        slow = SlowEngine(te.VoiceRegistry(self.volume / "voices"))
        original = self.handler.ENGINE
        self.handler.ENGINE = slow
        try:
            script = " ".join(f"Kalimat nomor {i} cukup panjang." for i in range(40))

            async def run_and_cancel():
                job = {"id": "async-cancel", "input": {"script": script, "options": {"max_chars_per_chunk": 60}}}
                task = asyncio.ensure_future(self.handler.handler(job))
                await asyncio.sleep(0.5)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

            asyncio.run(run_and_cancel())
            self.handler._GPU_EXECUTOR.submit(lambda: None).result(timeout=60)
            self.assertGreater(slow.calls, 0)
            self.assertLess(slow.calls, 10, "sintesis harus berhenti tak lama setelah job dibatalkan")
        finally:
            self.handler.ENGINE = original

    def test_bitrate_ladder_and_log_level(self):
        self.assertEqual(self.handler._bitrate_ladder("192k"), ["192k", "160k", "128k", "96k", "64k", "48k"])
        self.assertEqual(self.handler._bitrate_ladder("128k"), ["128k", "96k", "64k", "48k"])
        self.assertEqual(self.handler._bitrate_ladder("48k"), ["48k"])
        old = os.environ.get("RUNPOD_LOG_LEVEL")
        try:
            for raw, expected in (("WARNING", "WARN"), ("info", "INFO"), ("rusak", "INFO"), ("ERROR", "ERROR")):
                os.environ["RUNPOD_LOG_LEVEL"] = raw
                self.handler._normalize_runpod_log_level()
                self.assertEqual(os.environ["RUNPOD_LOG_LEVEL"], expected)
        finally:
            if old is None:
                os.environ.pop("RUNPOD_LOG_LEVEL", None)
            else:
                os.environ["RUNPOD_LOG_LEVEL"] = old

    def test_model_load_failure(self):
        original = (self.handler.ENGINE, self.handler.ENGINE_ERROR, self.handler._ENGINE_ATTEMPTED)
        try:
            self.handler.ENGINE = None
            self.handler.ENGINE_ERROR = "RuntimeError: contoh gagal"
            self.handler._ENGINE_ATTEMPTED = True
            out = self.run_job({"script": "Halo."})
            self.assertEqual(out["error_type"], "tts_engine_error")
            self.assertTrue(out.get("refresh_worker"))
        finally:
            self.handler.ENGINE, self.handler.ENGINE_ERROR, self.handler._ENGINE_ATTEMPTED = original


if __name__ == "__main__":
    unittest.main()
