"""Uji pipeline versi CPU (run_job / handle_job / state engine) dengan FakeEngine.

Tanpa model/torch/jaringan; butuh numpy, soundfile, dan ffmpeg (FFMPEG_BIN).
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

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
THREE_CHUNKS = "Kalimat satu. [jeda 0.2s] Kalimat dua. [jeda 0.2s] Kalimat tiga."
SUCCESS_KEYS = {
    "status", "output_name", "audio_format", "mime_type", "bitrate", "sample_rate", "channels", "duration_sec",
    "size_bytes", "segments", "stats", "loudness", "warnings", "timings", "engine", "worker",
}
_OLD_TTS_LOG_LEVEL = logging.NOTSET


def setUpModule():
    global _OLD_TTS_LOG_LEVEL
    tts_logger = logging.getLogger("tts")
    _OLD_TTS_LOG_LEVEL = tts_logger.level
    tts_logger.setLevel(logging.CRITICAL)


def tearDownModule():
    logging.getLogger("tts").setLevel(_OLD_TTS_LOG_LEVEL)


def write_voice(folder: Path, name: str, seconds: float = 8.0) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * SR)) / SR
    sf.write(str(folder / f"{name}.wav"), (0.2 * np.sin(2 * np.pi * 160 * t)).astype(np.float32), SR, subtype="PCM_16")
    (folder / f"{name}.txt").write_text("Halo, ini contoh suara saya.\n", encoding="utf-8")


@unittest.skipUnless(HAVE_DEPS and FFMPEG, "numpy/soundfile/ffmpeg tidak tersedia")
class PipelineFakeEngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = Path(tempfile.mkdtemp(prefix="tts-test-data-"))
        write_voice(cls.data / "voices", "default")
        write_voice(cls.data / "voices", "santai")
        (cls.data / "lexicon.json").write_text(json.dumps({"GPU": "ji pi yu"}), encoding="utf-8")
        cls._env = mock.patch.dict(os.environ, {
            "TTS_ENGINE": "fake", "DATA_DIR": str(cls.data), "VOICES_DIR": "", "LEXICON_PATH": "",
            "FAKE_CHUNK_DELAY": "", "FAKE_FAIL_ON": "", "FAKE_SAMPLE_RATE": "", "MAX_OUTPUT_MB": "",
            "MAX_SCRIPT_CHARS": "", "TTS_DEFAULT_EMOTION": "", "MP3_BITRATE": "", "TARGET_LUFS": "",
            "CROSSFADE_MS": "", "MAX_CHARS_PER_CHUNK": "", "QUALITY_RETRIES": "", "VOXCPM_TIMESTEPS": "",
            "VOXCPM_CFG": "", "VOXCPM_CLONE_MODE": "", "LOW_MEMORY": "", "LOW_MEMORY_SCOPE": "",
            "VOXCPM_MAX_LENGTH": "",
        })
        cls._env.start()
        import pipeline
        import tts_engine

        cls.te = tts_engine
        cls.p = pipeline
        cls._old_storage = tts_engine.STORAGE
        tts_engine.STORAGE = tts_engine.configure_storage()

    @classmethod
    def tearDownClass(cls):
        cls.p.reset_engine()
        cls.te.STORAGE = cls._old_storage
        cls._env.stop()
        shutil.rmtree(cls.data, ignore_errors=True)

    def setUp(self):
        self.p.reset_engine()
        self.p.init_engine()
        self.assertEqual(self.p.engine_state()["state"], "ready")

    # -- helper ----------------------------------------------------------

    def run_tts(self, job_input, **kwargs):
        outcome = self.p.run_job({"id": "uji", "input": job_input}, **kwargs)
        json.dumps(outcome.output, allow_nan=False)
        return outcome

    def handle(self, job_input):
        result = self.p.handle_job({"id": "local_test", "input": job_input})
        json.dumps(result, allow_nan=False)
        return result

    def decode(self, data: bytes):
        proc = subprocess.run(
            [FFMPEG, "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(SR), "pipe:1"],
            input=data, capture_output=True, check=True,
        )
        return np.frombuffer(proc.stdout, dtype="<f4")

    # -- tts ---------------------------------------------------------------

    def test_success_tagged_script_handle_job(self):
        out = self.handle({"script": CANONICAL + " Pakai GPU murah.", "output_name": "video 01!"})
        self.assertEqual(out["status"], "success", out)
        self.assertEqual(out["output_name"], "video-01")
        self.assertEqual(list(out)[-1], "audio_base64")
        data = base64.b64decode(out["audio_base64"])
        pcm = self.decode(data)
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
        for key in ("engine_wait_sec", "parse_sec", "tts_sec", "postprocess_sec", "total_sec"):
            self.assertIn(key, out["timings"])
        engine = out["engine"]
        self.assertEqual((engine["engine"], engine["device"], engine["dtype"]), ("fake", "cpu", "float32"))
        for key in ("model_id", "revision", "threads", "sample_rate", "load_sec", "peak_ram_mb"):
            self.assertIn(key, engine)
        self.assertNotIn("peak_vram_mb", engine)
        self.assertEqual(out["worker"], {"hostname": socket.gethostname(), "cold_start": True, "jobs_handled": 1})
        second = self.handle({"script": "Halo lagi."})
        self.assertFalse(second["worker"]["cold_start"])
        self.assertEqual(second["worker"]["jobs_handled"], 2)

    def test_run_job_outcome_has_mp3_bytes_without_base64(self):
        outcome = self.run_tts({"script": "Halo semuanya, ini uji pipeline CPU.", "output_name": "uji"})
        self.assertIsInstance(outcome, self.p.JobOutcome)
        self.assertTrue(outcome.ok, outcome.output)
        self.assertEqual(set(outcome.output), SUCCESS_KEYS)
        self.assertNotIn("audio_base64", outcome.output)
        self.assertIsInstance(outcome.mp3, bytes)
        self.assertEqual(outcome.output["size_bytes"], len(outcome.mp3))
        self.assertTrue(outcome.mp3[:3] == b"ID3" or outcome.mp3[0] == 0xFF)
        pcm = self.decode(outcome.mp3)
        self.assertAlmostEqual(pcm.shape[0] / SR, outcome.output["duration_sec"], delta=0.1)

        bad = self.p.run_job({"id": "x", "input": {"script": "   "}})
        self.assertFalse(bad.ok)
        self.assertIsNone(bad.mp3)
        self.assertEqual(set(bad.output), {"error", "error_type"})
        self.assertEqual(bad.output["error_type"], "invalid_input")

    def test_structured_segments_and_options(self):
        out = self.handle({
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
        out = self.handle({
            "script": "[marah] Kenapa begini?",
            "voices_inline": {"marah": {"audio_base64": encoded, "text": "Kenapa harus begini terus."}},
        })
        self.assertEqual(out["status"], "success", out)
        self.assertEqual(out["segments"][0]["voice"], "marah")
        leftovers = list((self.data / "tmp").glob("tts-job-*"))
        self.assertEqual(leftovers, [], "folder sementara job harus dihapus")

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
            {"script": "Halo.", "options": {"max_output_mb": 0.5}},
            {"script": "Halo.", "options": {"max_output_mb": 1001}},
            {"script": "Halo.", "options": {"max_output_mb": "200"}},
            {"segments": [{"text": "a", "pause_after": "x"}]},
            {"script": "Halo.", "voices_inline": {"x": {"audio_base64": "!!"}}},
            {"action": "hapus"},
        ]
        for case in cases:
            with self.subTest(case=case):
                outcome = self.run_tts(case)
                self.assertEqual(outcome.output.get("error_type"), "invalid_input", outcome.output)
                self.assertIn("error", outcome.output)
                self.assertIsNone(outcome.mp3)
        for job in (None, [], {"input": None}, {"input": []}, {"id": "x"}, {"input": "naskah"}):
            with self.subTest(job=job):
                out = self.p.handle_job(job)
                self.assertEqual(out["error_type"], "invalid_input")
                self.assertEqual(set(out), {"error", "error_type"})

    def test_max_output_mb_range_and_env(self):
        validate = self.p.validate_job_input
        request = validate({"script": "Halo."})
        self.assertEqual(set(request), {"action", "script", "output_name", "voices_inline", "options"})
        self.assertEqual(request["options"]["max_output_mb"], 200.0)
        self.assertEqual(self.p.MAX_OUTPUT_MB_DEFAULT, 200.0)
        for value in (1, 1000, 512.5):
            self.assertEqual(validate({"script": "Halo.", "options": {"max_output_mb": value}})["options"]["max_output_mb"],
                             float(value))
        for bad in (0.99, 1000.5, None, "50", True):
            with self.subTest(bad=bad), self.assertRaises(self.p.InputError):
                validate({"script": "Halo.", "options": {"max_output_mb": bad}})
        for raw, expected in (("500", 500.0), ("1000", 1000.0), ("1", 1.0), ("5000", 200.0), ("0.5", 200.0),
                              ("abc", 200.0), ("", 200.0)):
            with self.subTest(env=raw), mock.patch.dict(os.environ, {"MAX_OUTPUT_MB": raw}):
                self.assertEqual(validate({"script": "Halo."})["options"]["max_output_mb"], expected)
        outcome = self.run_tts({"script": "Halo semuanya.", "options": {"max_output_mb": 1000}})
        self.assertTrue(outcome.ok, outcome.output)

    def test_low_memory_chunk_default(self):
        validate, p = self.p.validate_job_input, self.p

        def chars(env, options=None):
            with mock.patch.dict(os.environ, env):
                job = {"script": "Halo.", **({"options": options} if options else {})}
                return validate(job)["options"]["max_chars_per_chunk"], p.default_max_chars_per_chunk()

        self.assertEqual(chars({"LOW_MEMORY": "", "MAX_CHARS_PER_CHUNK": ""}), (200, 200))
        self.assertEqual(chars({"LOW_MEMORY": "1", "MAX_CHARS_PER_CHUNK": ""}), (120, 120))
        self.assertEqual(chars({"LOW_MEMORY": "1", "MAX_CHARS_PER_CHUNK": "150"}), (150, 150), "env eksplisit menang")
        self.assertEqual(chars({"LOW_MEMORY": "1", "MAX_CHARS_PER_CHUNK": "abc"}), (120, 120))
        self.assertEqual(chars({"LOW_MEMORY": "1", "MAX_CHARS_PER_CHUNK": "9999"}), (120, 120))
        self.assertEqual(chars({"LOW_MEMORY": "0", "MAX_CHARS_PER_CHUNK": ""}), (200, 200))
        self.assertEqual(chars({"LOW_MEMORY": "1"}, {"max_chars_per_chunk": 300})[0], 300, "opsi job tetap menang")
        script = ("Ini kalimat yang cukup panjang untuk dipotong menjadi beberapa bagian kecil, " * 6).strip()
        counts = {}
        for low in ("0", "1"):
            with mock.patch.dict(os.environ, {"LOW_MEMORY": low, "MAX_CHARS_PER_CHUNK": ""}):
                counts[low] = p.precheck_job(validate({"script": script}))["chunks"]
        self.assertGreater(counts["1"], counts["0"])
        outcome = self.run_tts({"script": "Halo semuanya."})
        self.assertIn("low_memory", outcome.output["engine"])
        self.assertFalse(outcome.output["engine"]["low_memory"])

    def test_missing_default_voice(self):
        empty = self.data / "kosong"
        empty.mkdir(exist_ok=True)
        self.p.ENGINE = self.te.FakeEngine(self.te.VoiceRegistry(empty))
        outcome = self.run_tts({"script": "Halo semuanya."})
        self.assertEqual(outcome.output["error_type"], "voice_not_found", outcome.output)
        self.assertIn("default.wav", outcome.output["error"])

    def test_bitrate_ladder_and_preflight(self):
        sentence = "Ini kalimat panjang untuk menguji batas ukuran keluaran audio. "
        out = self.handle({"script": sentence * 14, "options": {"max_output_mb": 1.0}})
        if "error" in out:
            self.assertIn("terlalu", out["error"])
        else:
            self.assertNotEqual(out["bitrate"], "128k")
            self.assertTrue(any("diturunkan" in w for w in out["warnings"]))
            self.assertLessEqual(len(json.dumps(out)), 1_000_000)
        huge = self.handle({"script": sentence * 60, "options": {"max_output_mb": 1.0}})
        self.assertEqual(huge["error_type"], "invalid_input")
        self.assertIn("terlalu panjang", huge["error"])
        self.assertIn("max_output_mb", huge["error"])
        self.assertEqual(self.p._bitrate_ladder("192k"), ["192k", "160k", "128k", "96k", "64k", "48k"])
        self.assertEqual(self.p._bitrate_ladder("48k"), ["48k"])

    def test_script_too_long(self):
        with mock.patch.dict(os.environ, {"MAX_SCRIPT_CHARS": "100"}):
            outcome = self.run_tts({"script": "Kalimat yang lumayan panjang untuk diuji. " * 5})
        self.assertEqual(outcome.output["error_type"], "invalid_input")
        self.assertIn("maksimal 100", outcome.output["error"])

    # -- aksi info -----------------------------------------------------------

    def test_info_actions(self):
        for action in ("health", "warmup"):
            out = self.handle({"action": action})
            self.assertEqual(out["status"], "ok" if action == "health" else "warm", out)
            self.assertIn("default", out["voices"])
            self.assertEqual(out["engine"]["engine"], "fake")
            self.assertEqual(out["engine"]["device"], "cpu")
            self.assertEqual(out["storage"]["data_dir"], str(self.data))
            self.assertIn("memory", out)
            self.assertEqual(out["worker"]["hostname"], socket.gethostname())
            self.assertNotIn("audio_base64", out)
        listed = self.handle({"action": "list_voices"})
        self.assertEqual({v["name"] for v in listed["voices"]}, {"default", "santai"})
        self.assertEqual(listed["voices_dir"], str(self.data / "voices"))
        outcome = self.p.run_job({"id": "i", "input": {"action": "health"}})
        self.assertTrue(outcome.ok)
        self.assertIsNone(outcome.mp3)

    def test_health_and_list_voices_do_not_load_engine(self):
        self.p.reset_engine()
        with mock.patch.object(self.te, "create_engine_from_env", wraps=self.te.create_engine_from_env) as create:
            health = self.handle({"action": "health"})
            self.assertEqual(health["status"], "not_loaded", health)
            self.assertIsNone(health["engine"])
            self.assertIn("default", health["voices"])
            listed = self.handle({"action": "list_voices"})
            self.assertEqual({v["name"] for v in listed["voices"]}, {"default", "santai"})
            self.assertEqual(create.call_count, 0)
            self.assertEqual(self.p.engine_state()["state"], "not_loaded")
            warm = self.handle({"action": "warmup"})
            self.assertEqual(warm["status"], "warm", warm)
            self.assertEqual(create.call_count, 1)
        self.assertEqual(self.p.engine_state()["state"], "ready")

    # -- error -----------------------------------------------------------------

    def test_engine_failure_is_returned_not_raised(self):
        self.p.ENGINE = self.te.FakeEngine(self.te.VoiceRegistry(self.data / "voices"), fail_on="RUSAK")
        outcome = self.run_tts({"script": "Kalimat RUSAK ini."})
        self.assertEqual(outcome.output["error_type"], "internal_error")
        self.assertIn("fake failure", outcome.output["error"])
        self.assertNotIn("swap", outcome.output["error"])

    def test_memory_errors_map_to_internal_error_with_hint(self):
        te = self.te

        class Hungry(te.FakeEngine):
            def __init__(self, *args, error=None, **kwargs):
                super().__init__(*args, **kwargs)
                self.error = error
                self.released = 0

            def generate_chunk(self, text, voice, options, seed, clone_mode):
                raise self.error

            def release_memory(self):
                self.released += 1
                super().release_memory()

        errors = (MemoryError(), RuntimeError("DefaultCPUAllocator: can't allocate memory: you tried to allocate 99 bytes"))
        for error in errors:
            with self.subTest(error=type(error).__name__):
                engine = Hungry(te.VoiceRegistry(self.data / "voices"), error=error)
                self.p.ENGINE = engine
                outcome = self.run_tts({"script": "Halo semuanya."})
                self.assertEqual(outcome.output["error_type"], "internal_error")
                self.assertIn(type(error).__name__, outcome.output["error"])
                self.assertIn("swap", outcome.output["error"])
                self.assertIsNone(outcome.mp3)
                self.assertEqual(engine.released, 1, "RAM dibersihkan setelah job tts")
                self.handle({"action": "health"})
                self.assertEqual(engine.released, 1, "aksi info tidak memanggil release_memory")

    def test_init_failure(self):
        p, te = self.p, self.te
        p.reset_engine()
        error = te.TTSEngineError("RAM + swap tidak cukup untuk memuat VoxCPM2 (bfloat16): tersedia 8.5 GB")
        with mock.patch.object(te, "create_engine_from_env", side_effect=error) as create:
            p.init_engine()  # tidak raise
            p.init_engine()  # tidak dicoba ulang
            self.assertEqual(create.call_count, 1)
            state = p.engine_state()
            self.assertEqual(state["state"], "error")
            self.assertTrue(state["error"].startswith("RAM + swap tidak cukup"), state["error"])
            self.assertIsNone(state["info"])
            self.assertIsNone(state["load_sec"])
            json.dumps(state)
            with self.assertRaises(te.TTSEngineError) as ctx:
                p.get_engine()
            self.assertIn("Model gagal dimuat", str(ctx.exception))
            self.assertIn("RAM + swap tidak cukup", str(ctx.exception))
            for job_input in ({"script": "Halo."}, {"action": "warmup"}, {"action": "health"}):
                with self.subTest(job_input=job_input):
                    outcome = p.run_job({"id": "e", "input": job_input})
                    self.assertEqual(outcome.output["error_type"], "tts_engine_error")
                    self.assertIn("Model gagal dimuat", outcome.output["error"])
                    self.assertIsNone(outcome.mp3)
            listed = p.run_job({"id": "l", "input": {"action": "list_voices"}})
            self.assertTrue(listed.ok, listed.output)
            self.assertEqual(create.call_count, 1)
        for exc, needle in ((RuntimeError("boom"), "RuntimeError: boom"), (MemoryError(), "swap")):
            with self.subTest(exc=type(exc).__name__):
                p.reset_engine()
                with mock.patch.object(te, "create_engine_from_env", side_effect=exc):
                    p.init_engine()
                self.assertEqual(p.engine_state()["state"], "error")
                self.assertIn(needle, p.engine_state()["error"])
        p.reset_engine()
        with mock.patch.object(te, "create_engine_from_env", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                p.init_engine()
        self.assertEqual(p.engine_state()["state"], "not_loaded")

    # -- state, progres, cancel, konkurensi ----------------------------------------

    def test_engine_state_transitions_and_idempotent_init(self):
        p, te = self.p, self.te
        p.reset_engine()
        self.assertEqual(p.engine_state(), {"state": "not_loaded", "error": None, "load_sec": None, "info": None})
        gate = threading.Event()
        entered = threading.Event()
        real_create = te.create_engine_from_env

        def slow_create():
            entered.set()
            if not gate.wait(30):
                raise RuntimeError("gate timeout")
            return real_create()

        threads = [threading.Thread(target=p.init_engine) for _ in range(3)]
        try:
            with mock.patch.object(te, "create_engine_from_env", side_effect=slow_create) as create:
                for thread in threads:
                    thread.start()
                self.assertTrue(entered.wait(30))
                state = p.engine_state()
                self.assertEqual(state["state"], "loading")
                self.assertIsNone(state["info"])
                health = p.run_job({"id": "h", "input": {"action": "health"}})  # tidak menunggu model
                self.assertEqual(health.output["status"], "loading", health.output)
                self.assertIn("dimuat", health.output["message"])
                gate.set()
                for thread in threads:
                    thread.join(30)
                self.assertEqual(create.call_count, 1)
                p.init_engine()
                self.assertEqual(create.call_count, 1)
        finally:
            gate.set()
            for thread in threads:
                if thread.is_alive():
                    thread.join(30)
        state = p.engine_state()
        self.assertEqual(state["state"], "ready")
        self.assertIsNone(state["error"])
        self.assertGreaterEqual(state["load_sec"], 0.0)
        self.assertEqual(state["info"]["engine"], "fake")
        json.dumps(state)
        self.assertIs(p.get_engine(), p.ENGINE)
        self.assertEqual(p.ENGINE_STATES, ("not_loaded", "loading", "ready", "error"))

    def test_progress_callback(self):
        calls = []
        outcome = self.run_tts({"script": THREE_CHUNKS}, progress=lambda done, total: calls.append((done, total)))
        self.assertTrue(outcome.ok, outcome.output)
        self.assertEqual(calls, [(0, 3), (1, 3), (2, 3), (3, 3)])
        self.assertEqual(outcome.output["stats"]["chunks"], 3)

        def broken(done, total):
            raise RuntimeError("progress rusak")

        self.assertTrue(self.run_tts({"script": "Halo."}, progress=broken).ok)

    def test_cancellation(self):
        script = " [jeda 0.1s] ".join(f"Kalimat nomor {i}." for i in range(8))
        event = threading.Event()

        def cancel_after_two(done, total):
            if done >= 2:
                event.set()

        outcome = self.run_tts({"script": script}, cancel_event=event, progress=cancel_after_two)
        self.assertEqual(outcome.output["error_type"], "cancelled", outcome.output)
        self.assertIn("2/8", outcome.output["error"])
        self.assertIsNone(outcome.mp3)

        cancelled = threading.Event()
        cancelled.set()
        out = self.p.handle_job({"id": "c", "input": {"script": "Halo."}}, cancelled)  # posisional seperti GPU
        self.assertEqual(out["error_type"], "cancelled")
        self.assertEqual(set(out), {"error", "error_type"})

        with mock.patch.dict(os.environ, {"FAKE_CHUNK_DELAY": "0.05"}):
            self.p.reset_engine()
            self.p.init_engine()
        self.assertEqual(self.p.get_engine().chunk_delay, 0.05)
        event = threading.Event()
        first = threading.Event()
        seen: list[int] = []

        def progress(done, total):
            seen.append(done)
            if done >= 1:
                first.set()

        result = {}

        def worker():
            result["outcome"] = self.p.run_job({"id": "t", "input": {"script": script}}, cancel_event=event,
                                               progress=progress)

        thread = threading.Thread(target=worker)
        thread.start()
        try:
            self.assertTrue(first.wait(30))
            event.set()
        finally:
            event.set()
            thread.join(60)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result["outcome"].output["error_type"], "cancelled")
        self.assertLess(max(seen), 8, "sintesis harus berhenti sebelum semua chunk selesai")

    def test_tts_jobs_are_serialized(self):
        te = self.te
        state = {"active": 0, "peak": 0}
        guard = threading.Lock()

        class Tracking(te.FakeEngine):
            def generate_chunk(self, text, voice, options, seed, clone_mode):
                with guard:
                    state["active"] += 1
                    state["peak"] = max(state["peak"], state["active"])
                try:
                    time.sleep(0.05)
                    return super().generate_chunk(text, voice, options, seed, clone_mode)
                finally:
                    with guard:
                        state["active"] -= 1

        self.p.ENGINE = Tracking(te.VoiceRegistry(self.data / "voices"))
        results = []

        def worker():
            results.append(self.p.run_job({"id": "s", "input": {"script": "Satu. [jeda 0.1s] Dua."}}))

        threads = [threading.Thread(target=worker) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(120)
        self.assertEqual(len(results), 2)
        self.assertTrue(all(outcome.ok for outcome in results), [o.output for o in results])
        self.assertEqual(state["peak"], 1, "hanya satu sintesis boleh berjalan pada satu waktu")

    def test_stop_event_only_stops_at_chunk_boundaries(self):
        # stop_event (server berhenti) dicek sebelum setiap chunk saja: bila semua chunk sudah selesai, hasilnya
        # tetap di-encode. cancel_event (pengguna) juga membatalkan encode.
        stop = threading.Event()
        stop.set()
        outcome = self.run_tts({"script": THREE_CHUNKS}, stop_event=stop)
        self.assertEqual(outcome.output["error_type"], "cancelled")
        self.assertIn("sebelum diproses", outcome.output["error"])

        stop_mid = threading.Event()
        outcome = self.run_tts({"script": THREE_CHUNKS}, stop_event=stop_mid,
                               progress=lambda done, total: done == 1 and stop_mid.set())
        self.assertEqual(outcome.output["error_type"], "cancelled")
        self.assertIn("1/3", outcome.output["error"])
        self.assertIsNone(outcome.mp3)

        stop_last = threading.Event()
        outcome = self.run_tts({"script": THREE_CHUNKS}, stop_event=stop_last,
                               progress=lambda done, total: done == total and stop_last.set())
        self.assertTrue(stop_last.is_set())
        self.assertTrue(outcome.ok, outcome.output)  # semua chunk selesai: tetap di-encode
        self.assertEqual(len(outcome.mp3), outcome.output["size_bytes"])

        cancel = threading.Event()
        outcome = self.run_tts({"script": THREE_CHUNKS}, cancel_event=cancel, stop_event=threading.Event(),
                               progress=lambda done, total: done == total and cancel.set())
        self.assertEqual(outcome.output["error_type"], "cancelled")
        self.assertIn("sebelum encode", outcome.output["error"])

    def test_precheck_job_without_engine(self):
        p, te = self.p, self.te
        p.reset_engine()  # cek awal tidak butuh model
        summary = p.precheck_job(p.validate_job_input({"script": THREE_CHUNKS}), check_voices=True)
        self.assertEqual((summary["chunks"], summary["segments"]), (3, 3))
        self.assertEqual(p.precheck_job(p.validate_job_input({"action": "health"})), {})
        with mock.patch.dict(os.environ, {"MAX_SCRIPT_CHARS": "100"}):
            with self.assertRaisesRegex(p.InputError, "terlalu panjang"):
                p.precheck_job(p.validate_job_input({"script": "Kalimat yang cukup panjang. " * 10}))
        for job_input, needle in (
            ({"script": "[santai] [jeda 1s] [B-roll: kota]"}, "Naskah kosong"),
            ({"segments": [{"text": "Halo."}, {"emotion": "santai"}]}, "Segmen #2: field 'text' wajib diisi"),
            ({"segments": [{"text": "Halo.", "pause_after": float("inf")}]}, "pause_after"),
            ({"script": "Halo semuanya. " * 400, "options": {"max_output_mb": 1}}, "batas output 1 MB"),
        ):
            with self.subTest(needle=needle), self.assertRaisesRegex(p.InputError, needle):
                p.precheck_job(p.validate_job_input(job_input))
        self.assertEqual(p.engine_state()["state"], "not_loaded")

        empty = Path(tempfile.mkdtemp(prefix="tts-tanpa-suara-"))
        self.addCleanup(shutil.rmtree, empty, True)
        with mock.patch.dict(os.environ, {"VOICES_DIR": str(empty)}):
            storage = te.configure_storage()
        with mock.patch.object(te, "STORAGE", storage):
            plain = p.validate_job_input({"script": "[santai] Halo semuanya."})
            self.assertEqual(p.precheck_job(plain)["chunks"], 1)  # tanpa cek suara: lolos (server)
            with self.assertRaises(te.VoiceNotFoundError) as ctx:
                p.precheck_job(plain, check_voices=True)  # tts_cli.py: berhenti sebelum memuat model
            self.assertIn("default.wav", str(ctx.exception))
            inline = p.validate_job_input(
                {"script": "Halo semuanya.", "voices_inline": {"Default": {"audio_base64": "AAAA", "text": "x"}}}
            )
            self.assertEqual(p.precheck_job(inline, check_voices=True)["chunks"], 1)  # suara inline mencukupi
            # [santai] tidak ada -> jatuh ke 'default' inline (jalur fallback resolve_voice memakai voice.name).
            default_inline = {"default": {"audio_base64": "AAAA", "text": "x"}}
            fallback = p.validate_job_input({"script": "[santai] Halo semuanya.", "voices_inline": default_inline})
            self.assertEqual(p.precheck_job(fallback, check_voices=True)["chunks"], 1)

    def test_clear_engine_error_allows_retry(self):
        p = self.p
        p.reset_engine()
        with mock.patch.dict(os.environ, {"TTS_ENGINE": "rusak"}):
            p.init_engine()
            self.assertEqual(p.engine_state()["state"], "error")
            p.init_engine()  # tanpa clear_engine_error: tidak dicoba lagi
            self.assertIn("rusak", p.engine_state()["error"])
        self.assertTrue(p.clear_engine_error())
        self.assertEqual(p.engine_state(), {"state": "not_loaded", "error": None, "load_sec": None, "info": None})
        self.assertFalse(p.clear_engine_error())
        p.init_engine()
        self.assertEqual(p.engine_state()["state"], "ready")
        self.assertFalse(p.clear_engine_error())  # engine yang sudah siap tidak disentuh
        self.assertEqual(p.engine_state()["state"], "ready")

    def test_thread_env_is_set_before_numpy_is_imported(self):
        # pipeline (dipakai server.py & tts_cli.py) harus membuat tts_engine mengisi OMP/MKL_NUM_THREADS dari
        # TORCH_NUM_THREADS SEBELUM numpy (lewat audio_utils) di-import.
        probe = (
            "import os, sys\n"
            "seen = {}\n"
            "class Probe:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name == 'numpy' and 'numpy' not in seen:\n"
            "            seen['numpy'] = os.environ.get('OMP_NUM_THREADS')\n"
            "        return None\n"
            "sys.meta_path.insert(0, Probe())\n"
            "import pipeline\n"
            "print(seen.get('numpy'))\n"
        )
        env = {key: value for key, value in os.environ.items() if key not in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")}
        env.update(TORCH_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1")
        proc = subprocess.run(
            [sys.executable, "-c", probe], cwd=str(Path(self.p.__file__).resolve().parent), env=env,
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "2")

    # -- lain-lain -------------------------------------------------------------

    def test_no_runpod_or_asyncio(self):
        source = Path(self.p.__file__).read_text(encoding="utf-8")
        for needle in ("import runpod", "asyncio", "RUNPOD_"):
            self.assertNotIn(needle, source)
        engine_source = Path(self.te.__file__).read_text(encoding="utf-8")
        for needle in ("runpod-volume", "torch.cuda", "RUNPOD_"):
            self.assertNotIn(needle, engine_source)

    def test_setup_logging(self):
        root = logging.getLogger()
        old_level, old_handlers = root.level, list(root.handlers)
        try:
            with mock.patch.object(logging, "basicConfig") as basic:
                for raw, expected in (("warn", logging.WARNING), ("DEBUG", logging.DEBUG), ("rusak", logging.INFO),
                                      ("basic_format", logging.INFO), (logging.ERROR, logging.ERROR)):
                    with self.subTest(raw=raw):
                        self.p.setup_logging(raw)
                        self.assertEqual(basic.call_args[1]["level"], expected)
                        self.assertEqual(root.level, expected)
                with mock.patch.dict(os.environ, {"LOG_LEVEL": "critical"}):
                    self.p.setup_logging()
                    self.assertEqual(root.level, logging.CRITICAL)
        finally:
            root.setLevel(old_level)
            root.handlers[:] = old_handlers


if __name__ == "__main__":
    unittest.main()
