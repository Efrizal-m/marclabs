"""Unit test tts_engine tanpa GPU (registry suara, helper model, FakeEngine.synthesize)."""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import numpy as np
    import soundfile as sf

    HAVE_DEPS = True
except ImportError:  # pragma: no cover
    HAVE_DEPS = False

if HAVE_DEPS:
    import tts_engine as te
    from script_parser import parse_tagged_script

SR = 48000


def write_voice(folder: Path, name: str, seconds: float = 8.0, transcript: str | None = "Halo, ini suara saya.", sr: int = SR):
    folder.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * sr)) / sr
    sf.write(str(folder / f"{name}.wav"), (0.2 * np.sin(2 * np.pi * 150 * t)).astype(np.float32), sr, subtype="PCM_16")
    if transcript is not None:
        (folder / f"{name}.txt").write_text(transcript + "\n", encoding="utf-8")


def wav_bytes(seconds: float = 6.0) -> bytes:
    buffer = io.BytesIO()
    t = np.arange(int(seconds * SR)) / SR
    sf.write(buffer, (0.2 * np.sin(2 * np.pi * 200 * t)).astype(np.float32), SR, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


@unittest.skipUnless(HAVE_DEPS, "numpy/soundfile tidak tersedia")
class StorageAndHelpersTest(unittest.TestCase):
    def test_configure_storage_with_volume_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"VOLUME_ROOT": tmp, "VOICES_DIR": "", "LEXICON_PATH": ""}):
                paths = te.configure_storage()
            self.assertEqual(paths.root, Path(tmp))
            self.assertTrue(paths.is_network_volume)
            self.assertEqual(paths.voices_dir, Path(tmp) / "voices")
            self.assertEqual(paths.lexicon_path, Path(tmp) / "lexicon.json")
            self.assertTrue(paths.voices_dir.is_dir())
            self.assertIn("root", paths.to_dict())

    def test_env_flag(self):
        with mock.patch.dict(os.environ, {"X_FLAG": "0"}):
            self.assertFalse(te.env_flag("X_FLAG", True))
        with mock.patch.dict(os.environ, {"X_FLAG": "yes"}):
            self.assertTrue(te.env_flag("X_FLAG", False))
        with mock.patch.dict(os.environ, {"X_FLAG": "mungkin"}):
            self.assertTrue(te.env_flag("X_FLAG", True))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("X_FLAG", None)
            self.assertFalse(te.env_flag("X_FLAG", False))

    def test_format_prompt_text(self):
        self.assertEqual(te.format_prompt_text("halo   dunia"), "halo dunia.")
        self.assertEqual(te.format_prompt_text("Apa kabar?"), "Apa kabar?")
        out = te.format_prompt_text("(Tes) harga 15.000")
        self.assertNotIn("(", out)
        self.assertIn("lima belas ribu", out)
        self.assertTrue(out.endswith("."))
        self.assertEqual(te.format_prompt_text(""), "")

    def test_model_dir_helpers(self):
        with tempfile.TemporaryDirectory() as tmp:
            hub = Path(tmp) / "hub"
            base = hub / "models--openbmb--VoxCPM2"
            snap = base / "snapshots" / "abc123"
            snap.mkdir(parents=True)
            self.assertIsNone(te.runpod_cached_model_dir("openbmb/VoxCPM2", "abc123", hub))
            for name in ("config.json", "model.safetensors", "audiovae.pth", "tokenizer.json"):
                content = json.dumps({"dtype": "bfloat16", "architecture": "voxcpm2"}) if name == "config.json" else "x"
                (snap / name).write_text(content, encoding="utf-8")
            (base / "refs").mkdir()
            (base / "refs" / "main").write_text("abc123", encoding="utf-8")
            self.assertEqual(te.runpod_cached_model_dir("openbmb/VoxCPM2", "abc123", hub), snap)
            self.assertEqual(te.runpod_cached_model_dir("openbmb/VoxCPM2", "rev-lain", hub), snap)
            self.assertIsNone(te.runpod_cached_model_dir("tanpa-org", None, hub))
            self.assertTrue(te.is_complete_model_dir(snap))
            self.assertFalse(te.is_complete_model_dir(base))

            self.assertEqual(te.prepare_model_dir(snap, "auto", Path(tmp) / "work"), snap)
            self.assertEqual(te.prepare_model_dir(snap, "bf16", Path(tmp) / "work"), snap)
            fp16 = te.prepare_model_dir(snap, "float16", Path(tmp) / "work")
            self.assertNotEqual(fp16, snap)
            self.assertEqual(json.loads((fp16 / "config.json").read_text())["dtype"], "float16")
            self.assertTrue((fp16 / "model.safetensors").is_symlink())
            self.assertTrue(te.is_complete_model_dir(fp16))
            self.assertEqual(te.prepare_model_dir(snap, "fp16", Path(tmp) / "work"), fp16)
            with self.assertRaises(ValueError):
                te.prepare_model_dir(snap, "int4", Path(tmp) / "work")

            with mock.patch.dict(os.environ, {"MODEL_DIR": str(snap)}):
                self.assertEqual(te.resolve_model_dir("openbmb/VoxCPM2", None), (snap, "MODEL_DIR"))
            with mock.patch.dict(os.environ, {"MODEL_DIR": str(base)}):
                with self.assertRaises(te.TTSEngineError):
                    te.resolve_model_dir("openbmb/VoxCPM2", None)


@unittest.skipUnless(HAVE_DEPS, "numpy/soundfile tidak tersedia")
class VoiceRegistryTest(unittest.TestCase):
    def test_scan_validation_and_rescan(self):
        with tempfile.TemporaryDirectory() as tmp:
            voices = Path(tmp) / "voices"
            write_voice(voices, "default")
            write_voice(voices, "santai", transcript=None)
            write_voice(voices, "Pelan")
            write_voice(voices, "nama spasi")
            write_voice(voices, "pendek", seconds=0.5)
            write_voice(voices, "panjang", seconds=20.0)
            registry = te.VoiceRegistry(voices)
            found = registry.scan()
            self.assertEqual(set(found), {"default", "santai", "pelan", "panjang"})
            self.assertIsNone(found["santai"].transcript)
            warnings = " ".join(registry.scan_warnings)
            self.assertIn("nama spasi", warnings)
            self.assertIn("terlalu pendek", warnings)
            self.assertIn("disarankan 5-15 detik", warnings)
            self.assertEqual(found["default"].transcript, "Halo, ini suara saya.")
            json.dumps(found["default"].to_dict())
            write_voice(voices, "serius")
            self.assertIn("serius", registry.names())
            self.assertIsNotNone(registry.get("Serius"))

    def test_missing_dir(self):
        registry = te.VoiceRegistry("/tidak/ada/folder-suara")
        self.assertEqual(registry.scan(), {})
        self.assertTrue(registry.scan_warnings)


@unittest.skipUnless(HAVE_DEPS, "numpy/soundfile tidak tersedia")
class InlineVoiceTest(unittest.TestCase):
    def test_decode_variants_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            encoded = base64.b64encode(wav_bytes()).decode("ascii")
            profiles = te.decode_inline_voices(
                {"Santai": {"audio_base64": encoded, "text": "Halo."},
                 "semangat": {"audio_base64": "data:audio/wav;base64," + encoded}},
                tmp,
            )
            self.assertEqual(set(profiles), {"santai", "semangat"})
            self.assertEqual(profiles["santai"].source, "inline")
            self.assertTrue(profiles["santai"].audio_path.endswith(".wav"))
            self.assertIsNone(profiles["semangat"].transcript)
            self.assertEqual(te.decode_inline_voices({}, tmp), {})
            bad_cases = [
                {"x": {"audio_base64": "!!!bukan-base64!!!"}},
                {"nama spasi": {"audio_base64": encoded}},
                {"x": "bukan-dict"},
                {"x": {"audio_base64": ""}},
                {"x": {"audio_base64": encoded, "text": 5}},
                {"x": {"audio_base64": base64.b64encode(b"\x00" * (6 * 1024 * 1024)).decode()}},
                {f"v{i}": {"audio_base64": encoded} for i in range(9)},
            ]
            for case in bad_cases:
                with self.subTest(keys=list(case)[:2]):
                    with self.assertRaises(te.InvalidVoiceError):
                        te.decode_inline_voices(case, tmp)
            with self.assertRaises(te.InvalidVoiceError):
                te.decode_inline_voices(["bukan", "dict"], tmp)  # type: ignore[arg-type]


@unittest.skipUnless(HAVE_DEPS, "numpy/soundfile tidak tersedia")
class FakeEngineSynthesisTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.voices = Path(self.tmp.name) / "voices"
        write_voice(self.voices, "default")
        write_voice(self.voices, "santai")
        self.engine = te.FakeEngine(te.VoiceRegistry(self.voices))

    def tearDown(self):
        self.tmp.cleanup()

    def test_timeline_pauses_progress(self):
        parsed = parse_tagged_script("[santai] Kalimat pertama. [jeda 1.2s] [serius] Kalimat kedua di sini. [jeda 0.5s] Akhir.")
        calls = []
        result = self.engine.synthesize(parsed.segments, te.SynthesisOptions(crossfade_ms=30), progress=lambda d, t: calls.append((d, t)))
        self.assertEqual(calls, [(1, 3), (2, 3), (3, 3)])
        timeline = result.timeline
        self.assertEqual([item["voice"] for item in timeline], ["santai", "default", "default"])
        for prev, cur in zip(timeline, timeline[1:]):
            self.assertLessEqual(prev["end_sec"], cur["start_sec"])
            self.assertAlmostEqual(cur["start_sec"] - prev["end_sec"], prev["pause_after"], delta=0.002)
        self.assertAlmostEqual(result.stats["audio_sec"], result.audio.shape[0] / SR, places=2)
        self.assertEqual(result.stats["chunks"], 3)
        self.assertIn("Suara 'serius' tidak ditemukan, memakai 'default'.", result.warnings)
        self.assertEqual(result.sample_rate, SR)
        self.assertEqual(result.audio.dtype, np.float32)

    def test_leading_silence_and_seed_determinism(self):
        parsed = parse_tagged_script("[jeda 1s] Halo semuanya.")
        a = self.engine.synthesize(parsed.segments, te.SynthesisOptions(seed=7))
        b = self.engine.synthesize(parsed.segments, te.SynthesisOptions(seed=7))
        np.testing.assert_array_equal(a.audio, b.audio)
        self.assertEqual(a.timeline[0]["voice"], None)
        self.assertAlmostEqual(a.timeline[1]["start_sec"], 1.0, delta=0.002)

    def test_voice_not_found(self):
        engine = te.FakeEngine(te.VoiceRegistry(Path(self.tmp.name) / "kosong"))
        parsed = parse_tagged_script("Halo.")
        with self.assertRaises(te.VoiceNotFoundError):
            engine.synthesize(parsed.segments, te.SynthesisOptions())

    def test_clone_mode_without_transcript(self):
        write_voice(self.voices, "pelan", transcript=None)
        voice = te.VoiceRegistry(self.voices).get("pelan")
        mode, warning = self.engine.effective_clone_mode(voice, "ref_continuation")
        self.assertEqual(mode, "reference")
        self.assertIsNotNone(warning)
        self.assertEqual(self.engine.effective_clone_mode(voice, "reference"), ("reference", None))

    def test_quality_retry(self):
        class Flaky(te.FakeEngine):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.calls = 0

            def generate_chunk(self, text, voice, options, seed, clone_mode):
                self.calls += 1
                if self.calls == 1:
                    return np.full(int(0.1 * SR), 0.3, dtype=np.float32)
                return super().generate_chunk(text, voice, options, seed, clone_mode)

        engine = Flaky(te.VoiceRegistry(self.voices))
        parsed = parse_tagged_script("Ini kalimat yang cukup panjang untuk menguji ulang otomatis.")
        result = engine.synthesize(parsed.segments, te.SynthesisOptions(quality_retries=1))
        self.assertEqual(engine.calls, 2)
        self.assertTrue(any("diulang" in w for w in result.warnings))
        self.assertGreater(result.stats["speech_sec"], 2.0)

    def test_fail_on(self):
        engine = te.FakeEngine(te.VoiceRegistry(self.voices), fail_on="RUSAK")
        parsed = parse_tagged_script("Teks RUSAK di sini.", )
        with self.assertRaises(RuntimeError):
            engine.synthesize(parsed.segments, te.SynthesisOptions())

    def test_create_engine_from_env(self):
        with mock.patch.dict(os.environ, {"TTS_ENGINE": "fake", "FAKE_SAMPLE_RATE": "24000"}):
            engine = te.create_engine_from_env()
        self.assertIsInstance(engine, te.FakeEngine)
        self.assertEqual(engine.sample_rate, 24000)
        with mock.patch.dict(os.environ, {"TTS_ENGINE": "lain"}):
            with self.assertRaises(te.TTSEngineError):
                te.create_engine_from_env()


if __name__ == "__main__":
    unittest.main()
