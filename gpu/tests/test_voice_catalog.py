"""Uji katalog pembicara (voice_id): tag [suara: ...] di parser, VoiceCatalog, handler worker, dan client."""

from __future__ import annotations

import base64
import contextlib
import importlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import script_parser as sp  # noqa: E402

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
EFRIZAL_ID = "kPqRzXaB"
FANDI_ID = "TmWzLcQe"
CATALOG = {
    "default": EFRIZAL_ID,
    "voices": [
        {"id": EFRIZAL_ID, "name": "efrizal1", "label": "Efrizal"},
        {"id": FANDI_ID, "name": "fandi2", "label": "Fandi"},
    ],
}


def write_voice(folder: Path, name: str, seconds: float = 6.0, freq: float = 160.0) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * SR)) / SR
    sf.write(str(folder / f"{name}.wav"), (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32), SR, subtype="PCM_16")
    (folder / f"{name}.txt").write_text("Halo, ini contoh suara saya.\n", encoding="utf-8")


def write_catalog(voices_dir: Path, data) -> None:
    path = voices_dir / "catalog.json"
    old = path.stat().st_mtime_ns if path.exists() else 0
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    # Pastikan tanda (mtime, ukuran) berubah walau ditulis ulang dalam waktu yang sangat singkat.
    os.utime(path, ns=(old + 10**9, old + 10**9))


class SpeakerTagParserTest(unittest.TestCase):
    def test_speaker_tags_split_segments_and_close(self):
        result = sp.parse_tagged_script(
            "[santai] Halo semua. [suara: Fandi2] Hai juga [semangat] mantap! [/suara] Balik lagi."
        )
        rows = [(seg.emotion, seg.speaker, seg.text) for seg in result.segments]
        self.assertEqual(rows, [
            ("santai", None, "Halo semua."),
            ("santai", "Fandi2", "Hai juga,"),
            ("semangat", "Fandi2", "mantap!"),
            ("semangat", None, "Balik lagi."),
        ])
        # Batas segmen karena ganti pembicara mendapat jeda kalimat otomatis seperti ganti emosi.
        self.assertGreater(result.segments[0].pause_after, 0)
        self.assertEqual(result.speakers, ["Fandi2"])

    def test_aliases_and_separator_required(self):
        for tag in ("[voice: TmWzLcQe]", "[voice_id=TmWzLcQe]", "[pembicara: TmWzLcQe]", "[Speaker = TmWzLcQe]",
                    "[suara:TmWzLcQe]"):
            with self.subTest(tag=tag):
                result = sp.parse_tagged_script(f"Satu. {tag} Dua.")
                self.assertEqual([seg.speaker for seg in result.segments], [None, "TmWzLcQe"])
        result = sp.parse_tagged_script("[suara pelan] Halo.")
        self.assertEqual([seg.speaker for seg in result.segments], [None])
        self.assertTrue(any("[suara pelan]" in w for w in result.warnings))
        for close in ("[/voice]", "[/pembicara]", "[/speaker]", "[/ suara]"):
            with self.subTest(close=close):
                result = sp.parse_tagged_script(f"[suara: fandi2] Satu. {close} Dua.")
                self.assertEqual([seg.speaker for seg in result.segments], ["fandi2", None])

    def test_to_dict_and_preview_only_show_speaker_when_set(self):
        plain = sp.parse_tagged_script("Halo semua.")
        self.assertNotIn("speaker", plain.segments[0].to_dict())
        self.assertNotIn("speakers", plain.to_dict())
        self.assertNotIn("suara=", sp.format_preview(plain))
        tagged = sp.parse_tagged_script("[suara: fandi2] Halo semua.")
        self.assertEqual(tagged.segments[0].to_dict()["speaker"], "fandi2")
        self.assertEqual(tagged.to_dict()["speakers"], ["fandi2"])
        self.assertIn("suara=fandi2", sp.format_preview(tagged))

    def test_silent_speaker_only_is_not_reported(self):
        result = sp.parse_tagged_script("Halo. [suara: hantu] [jeda 1s]")
        self.assertEqual(result.speakers, [])

    def test_parse_segments_speaker_keys(self):
        result = sp.parse_segments([
            {"text": "Satu.", "speaker": 12346},
            {"text": "Dua."},
            {"text": "Tiga.", "voice_id": " kPqRzXaB "},
            {"text": "Empat.", "suara": "fandi2", "emotion": "santai"},
        ])
        self.assertEqual([seg.speaker for seg in result.segments], ["12346", None, "kPqRzXaB", "fandi2"])
        self.assertEqual(result.speakers, ["12346", "kPqRzXaB", "fandi2"])
        for bad in (True, 1.5, "a b", {"x": 1}):
            with self.subTest(bad=bad):
                with self.assertRaises(sp.ScriptParseError):
                    sp.parse_segments([{"text": "Satu.", "speaker": bad}])

    def test_tag_inside_segment_overrides_segment_speaker(self):
        result = sp.parse_segments([{"text": "Satu. [suara: b] Dua.", "speaker": "a"}, {"text": "Tiga."}])
        self.assertEqual([seg.speaker for seg in result.segments], ["a", "b", None])


@unittest.skipUnless(HAVE_DEPS, "numpy/soundfile tidak tersedia")
class VoiceCatalogTest(unittest.TestCase):
    def setUp(self):
        import tts_engine

        self.te = tts_engine
        self.root = Path(tempfile.mkdtemp(prefix="tts-catalog-"))
        self.voices = self.root / "voices"
        write_voice(self.voices, "default")  # file datar lama (mode tanpa katalog)
        write_voice(self.voices / "efrizal1", "default")
        write_voice(self.voices / "efrizal1", "semangat")
        write_voice(self.voices / "fandi2", "default", freq=220.0)
        self.catalog = tts_engine.VoiceCatalog(tts_engine.VoiceRegistry(self.voices))

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_legacy_mode_without_catalog_file(self):
        self.assertTrue(self.catalog.is_legacy())
        default = self.catalog.resolve(None)
        self.assertEqual((default.id, default.name, default.legacy), ("default", "default", True))
        self.assertEqual(default.registry.voices_dir, self.voices)
        self.assertIs(self.catalog.resolve("DEFAULT"), default)
        with self.assertRaises(self.te.VoiceNotFoundError) as ctx:
            self.catalog.resolve(EFRIZAL_ID)
        self.assertIn("catalog.json", str(ctx.exception))
        self.assertIsNone(self.catalog.error)

    def test_resolve_by_id_name_any_case_and_default(self):
        write_catalog(self.voices, CATALOG)
        self.assertFalse(self.catalog.is_legacy())
        efrizal = self.catalog.resolve(None)
        self.assertEqual((efrizal.id, efrizal.name, efrizal.label, efrizal.is_default),
                         (EFRIZAL_ID, "efrizal1", "Efrizal", True))
        for value in (FANDI_ID, FANDI_ID.lower(), FANDI_ID.upper(), f" {FANDI_ID} ", " FANDI2 ", "fandi2"):
            with self.subTest(value=value):
                fandi = self.catalog.resolve(value)
                # id tetap ditampilkan dengan kapitalisasi asli dari catalog.json
                self.assertEqual((fandi.id, fandi.name, fandi.is_default), (FANDI_ID, "fandi2", False))
        self.assertEqual(sorted(self.catalog.resolve("fandi2").registry.names()), ["default"])
        self.assertEqual(sorted(efrizal.registry.names()), ["default", "semangat"])
        with self.assertRaises(self.te.VoiceNotFoundError) as ctx:
            self.catalog.resolve(99999)
        self.assertIn(f"{EFRIZAL_ID} (efrizal1)", str(ctx.exception))
        self.assertIn(f"{FANDI_ID} (fandi2)", str(ctx.exception))
        listed = [speaker.to_dict() for speaker in self.catalog.speakers()]
        self.assertEqual([item["styles"] for item in listed], [["default", "semangat"], ["default"]])

    def test_mixed_case_name_uses_folder_as_written(self):
        write_voice(self.voices / "Budi3", "default")
        write_catalog(self.voices, {"voices": [{"id": "QwErTyUi", "name": "Budi3"}]})
        budi = self.catalog.resolve("budi3")
        self.assertEqual((budi.id, budi.name), ("QwErTyUi", "budi3"))
        self.assertEqual(budi.registry.voices_dir, self.voices / "Budi3")
        self.assertEqual(sorted(budi.registry.names()), ["default"])

    def test_default_omitted_uses_first_entry(self):
        write_catalog(self.voices, {"voices": [{"id": FANDI_ID, "name": "fandi2"}, {"id": EFRIZAL_ID, "name": "efrizal1"}]})
        self.assertEqual(self.catalog.default_speaker().name, "fandi2")

    def test_bad_entries_skipped_with_warnings(self):
        write_catalog(self.voices, {
            "default": "efrizal1",
            "voices": [
                {"id": EFRIZAL_ID, "name": "efrizal1"},
                {"id": EFRIZAL_ID.lower(), "name": "lain"},       # id sama tanpa peduli kapitalisasi
                {"id": "QwErTyUi", "name": "EFRIZAL1"},          # nama sama
                {"id": "Efrizal1", "name": "beda"},              # id bentrok dengan nama entri lain
                {"id": "x y", "name": "spasi"},
                {"id": "AbCdEfGh", "name": "NamaBesar!"},
                {"id": "ZxCvBnMa", "name": "jalur", "folder": "../luar"},
                {"id": True, "name": "bool"},
                "bukan-objek",
                {"id": FANDI_ID, "name": "fandi2"},
            ],
        })
        self.assertEqual([(s.id, s.name) for s in self.catalog.speakers()], [(EFRIZAL_ID, "efrizal1"), (FANDI_ID, "fandi2")])
        self.assertEqual(len(self.catalog.warnings), 8)
        self.assertIsNone(self.catalog.error)

    def test_broken_catalog_raises_until_fixed(self):
        broken_cases = [
            "{bukan json",
            json.dumps([1, 2]),
            json.dumps({"voices": []}),
            json.dumps({"voices": [{"id": "x y", "name": "a"}]}),
            json.dumps({"default": "TidakAda", "voices": [{"id": EFRIZAL_ID, "name": "efrizal1"}]}),
        ]
        for text in broken_cases:
            with self.subTest(text=text):
                write_catalog(self.voices, text)
                with self.assertRaises(self.te.VoiceCatalogError):
                    self.catalog.resolve(None)
                self.assertIn("catalog.json", self.catalog.error)
        write_catalog(self.voices, CATALOG)
        self.assertEqual(self.catalog.resolve(None).name, "efrizal1")
        self.assertIsNone(self.catalog.error)

    def test_reload_reuses_registries(self):
        write_catalog(self.voices, CATALOG)
        first = self.catalog.resolve("fandi2").registry
        updated = json.loads(json.dumps(CATALOG))
        updated["voices"][1]["label"] = "Fandi Baru"
        write_catalog(self.voices, updated)
        fandi = self.catalog.resolve("fandi2")
        self.assertEqual(fandi.label, "Fandi Baru")
        self.assertIs(fandi.registry, first)

    def test_synthesize_fallback_stays_within_speaker(self):
        write_catalog(self.voices, CATALOG)
        engine = self.te.FakeEngine(self.te.VoiceRegistry(self.voices))
        parsed = sp.parse_tagged_script("[semangat] Halo semua. [suara: fandi2] Hai juga.")
        speakers = {None: engine.catalog.resolve(None), "fandi2": engine.catalog.resolve("fandi2")}
        result = engine.synthesize(parsed.segments, self.te.SynthesisOptions(quality_retries=0), speakers=speakers)
        rows = [(row["speaker"], row["voice_id"], row["voice"]) for row in result.timeline]
        self.assertEqual(rows, [("efrizal1", EFRIZAL_ID, "semangat"), ("fandi2", FANDI_ID, "default")])
        self.assertIn("Pembicara fandi2: Suara 'semangat' tidak ditemukan, memakai 'default'.", result.warnings)
        self.assertEqual(result.stats["speakers_used"], ["efrizal1", "fandi2"])

    def test_synthesize_unmapped_speaker_is_rejected(self):
        write_catalog(self.voices, CATALOG)
        engine = self.te.FakeEngine(self.te.VoiceRegistry(self.voices))
        parsed = sp.parse_tagged_script("[suara: fandi2] Hai.")
        with self.assertRaises(self.te.VoiceNotFoundError):
            engine.synthesize(parsed.segments, self.te.SynthesisOptions(), speakers={None: engine.catalog.resolve(None)})


@unittest.skipUnless(HAVE_DEPS and FFMPEG, "numpy/soundfile/ffmpeg tidak tersedia")
class HandlerVoiceCatalogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.volume = Path(tempfile.mkdtemp(prefix="tts-test-catalog-volume-"))
        cls.voices = cls.volume / "voices"
        write_voice(cls.voices, "default")  # file datar lama: diabaikan dalam mode katalog
        for style in ("default", "santai", "semangat"):
            write_voice(cls.voices / "efrizal1", style)
        write_voice(cls.voices / "fandi2", "default", freq=220.0)
        write_catalog(cls.voices, CATALOG)
        cls._old_env = {k: os.environ.get(k) for k in ("TTS_ENGINE", "VOLUME_ROOT", "VOICES_DIR", "LEXICON_PATH")}
        os.environ.update(TTS_ENGINE="fake", VOLUME_ROOT=str(cls.volume), VOICES_DIR="", LEXICON_PATH="")
        import tts_engine

        cls.te = tts_engine
        cls._old_storage = tts_engine.STORAGE
        tts_engine.STORAGE = tts_engine.configure_storage()
        cls.handler = importlib.import_module("handler")
        cls._old_engine = (cls.handler.ENGINE, cls.handler._ENGINE_ATTEMPTED)
        cls.handler.ENGINE = tts_engine.FakeEngine(tts_engine.VoiceRegistry(cls.voices))
        cls.handler._ENGINE_ATTEMPTED = True

    @classmethod
    def tearDownClass(cls):
        cls.handler.ENGINE, cls.handler._ENGINE_ATTEMPTED = cls._old_engine
        cls.te.STORAGE = cls._old_storage
        for key, value in cls._old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        shutil.rmtree(cls.volume, ignore_errors=True)

    def run_job(self, job_input):
        result = self.handler.handle_job({"id": "catalog_test", "input": job_input})
        json.dumps(result, allow_nan=False)
        return result

    def test_default_and_explicit_voice_ids(self):
        out = self.run_job({"script": "Halo semua."})
        self.assertEqual(out["status"], "success", out)
        self.assertEqual((out["voice_id"], out["voice_name"]), (EFRIZAL_ID, "efrizal1"))
        self.assertEqual(out["segments"][0]["speaker"], "efrizal1")
        self.assertEqual(out["stats"]["speakers_used"], ["efrizal1"])
        for value in (FANDI_ID, FANDI_ID.lower(), "FANDI2"):
            with self.subTest(value=value):
                out = self.run_job({"script": "Halo semua.", "voice_id": value})
                self.assertEqual(out["status"], "success", out)
                self.assertEqual((out["voice_id"], out["voice_name"]), (FANDI_ID, "fandi2"))
                self.assertEqual(out["segments"][0]["voice_id"], FANDI_ID)

    def test_unknown_and_invalid_voice_ids(self):
        for missing in (12345, "XyXyXyXy"):
            out = self.run_job({"script": "Halo.", "voice_id": missing})
            self.assertEqual(out["error_type"], "voice_not_found", out)
            self.assertIn(f"{EFRIZAL_ID} (efrizal1)", out["error"])
        for bad in (True, 1.5, "a b", ["12345"]):
            with self.subTest(bad=bad):
                out = self.run_job({"script": "Halo.", "voice_id": bad})
                self.assertEqual(out["error_type"], "invalid_input", out)
        out = self.run_job({"script": "Halo. [suara: hantu] Siapa?"})
        self.assertEqual(out["error_type"], "voice_not_found", out)
        self.assertIn("hantu", out["error"])

    def test_switch_speaker_mid_script(self):
        out = self.run_job({"script": "[santai] Halo. [suara: fandi2] [semangat] Hai! [/suara] Kembali lagi."})
        self.assertEqual(out["status"], "success", out)
        rows = [(seg["speaker"], seg["voice"]) for seg in out["segments"]]
        self.assertEqual(rows, [("efrizal1", "santai"), ("fandi2", "default"), ("efrizal1", "semangat")])
        self.assertIn("Pembicara fandi2: Suara 'semangat' tidak ditemukan, memakai 'default'.", out["warnings"])
        self.assertEqual(out["stats"]["speakers_used"], ["efrizal1", "fandi2"])
        self.assertEqual(out["voice_name"], "efrizal1")

    def test_structured_segments_with_speaker(self):
        out = self.run_job({"segments": [{"text": "Satu.", "speaker": FANDI_ID}, {"text": "Dua."}], "voice_id": "efrizal1"})
        self.assertEqual(out["status"], "success", out)
        self.assertEqual([seg["speaker"] for seg in out["segments"]], ["fandi2", "efrizal1"])

    def test_inline_voices_apply_to_job_speaker_only(self):
        buffer = io.BytesIO()
        t = np.arange(6 * SR) / SR
        sf.write(buffer, (0.2 * np.sin(2 * np.pi * 300 * t)).astype(np.float32), SR, format="WAV", subtype="PCM_16")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        out = self.run_job({
            "script": f"[marah] Kenapa begini? [suara: fandi2] Sabar dulu. [suara: {EFRIZAL_ID.lower()}] Oke.",
            "voices_inline": {"marah": {"audio_base64": encoded, "text": "Kenapa harus begini terus."}},
        })
        self.assertEqual(out["status"], "success", out)
        rows = [(seg["speaker"], seg["voice"]) for seg in out["segments"]]
        self.assertEqual(rows, [("efrizal1", "marah"), ("fandi2", "default"), ("efrizal1", "marah")])

    def test_list_voices_and_health(self):
        listed = self.run_job({"action": "list_voices"})
        self.assertEqual(listed["status"], "ok", listed)
        self.assertEqual((listed["voice_id"], listed["voice_name"], listed["default_voice_id"]),
                         (EFRIZAL_ID, "efrizal1", EFRIZAL_ID))
        self.assertEqual({v["name"] for v in listed["voices"]}, {"default", "santai", "semangat"})
        self.assertEqual(listed["catalog_mode"], "catalog")
        self.assertIsNone(listed["catalog_error"])
        self.assertEqual([(c["id"], c["name"], c["styles"]) for c in listed["catalog"]], [
            (EFRIZAL_ID, "efrizal1", ["default", "santai", "semangat"]),
            (FANDI_ID, "fandi2", ["default"]),
        ])
        fandi = self.run_job({"action": "list_voices", "voice_id": FANDI_ID.upper()})
        self.assertEqual([v["name"] for v in fandi["voices"]], ["default"])
        self.assertEqual(fandi["voice_name"], "fandi2")
        missing = self.run_job({"action": "list_voices", "voice_id": "XyXyXyXy"})
        self.assertEqual(missing["error_type"], "voice_not_found", missing)
        health = self.run_job({"action": "health"})
        self.assertEqual(health["catalog"]["default_voice_id"], EFRIZAL_ID)
        self.assertEqual([s["name"] for s in health["catalog"]["speakers"]], ["efrizal1", "fandi2"])
        self.assertEqual(sorted(health["voices"]), ["default", "santai", "semangat"])

    def test_broken_catalog_blocks_tts_but_info_answers(self):
        try:
            write_catalog(self.voices, "{rusak")
            out = self.run_job({"script": "Halo."})
            self.assertEqual(out["error_type"], "voice_catalog_error", out)
            listed = self.run_job({"action": "list_voices"})
            self.assertEqual(listed["status"], "ok", listed)
            self.assertEqual(listed["catalog_mode"], "error")
            self.assertIn("catalog.json", listed["catalog_error"])
            self.assertEqual(listed["catalog"], [])
            health = self.run_job({"action": "health"})
            self.assertEqual(health["status"], "ok")
            self.assertIn("catalog.json", health["message"])
        finally:
            write_catalog(self.voices, CATALOG)
        self.assertEqual(self.run_job({"script": "Halo."})["status"], "success")

    def test_legacy_volume_keeps_old_behaviour(self):
        original = self.handler.ENGINE
        legacy_dir = self.volume / "lama"
        write_voice(legacy_dir, "default")
        try:
            self.handler.ENGINE = self.te.FakeEngine(self.te.VoiceRegistry(legacy_dir))
            out = self.run_job({"script": "Halo semua."})
            self.assertEqual(out["status"], "success", out)
            self.assertEqual((out["voice_id"], out["voice_name"]), ("default", "default"))
            rejected = self.run_job({"script": "Halo.", "voice_id": EFRIZAL_ID})
            self.assertEqual(rejected["error_type"], "voice_not_found", rejected)
            listed = self.run_job({"action": "list_voices"})
            self.assertEqual(listed["catalog_mode"], "legacy")
            self.assertEqual([v["name"] for v in listed["voices"]], ["default"])
        finally:
            self.handler.ENGINE = original


class ClientVoiceIdTest(unittest.TestCase):
    def setUp(self):
        import client_local

        self.cl = client_local
        self.dir = Path(tempfile.mkdtemp(prefix="tts-client-voice-"))
        self.empty_env = self.dir / "empty.env"
        self.empty_env.write_text("", encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def job_input(self, path: Path, *argv: str, env: dict | None = None) -> dict:
        args = self.cl.build_arg_parser().parse_args([str(path), *argv])
        args.mode = "run"
        with mock.patch.dict(os.environ, env or {}, clear=False):
            if not env:
                os.environ.pop("TTS_VOICE_ID", None)
            return self.cl.build_job_input(path, args)

    def test_voice_id_precedence(self):
        script = self.dir / "a.txt"
        script.write_text("Halo.", encoding="utf-8")
        self.assertNotIn("voice_id", self.job_input(script))
        self.assertEqual(self.job_input(script, env={"TTS_VOICE_ID": EFRIZAL_ID})["voice_id"], EFRIZAL_ID)
        self.assertEqual(self.job_input(script, "--voice-id", FANDI_ID, env={"TTS_VOICE_ID": EFRIZAL_ID})["voice_id"],
                         FANDI_ID)
        data = self.dir / "b.json"
        data.write_text(json.dumps({"script": "Halo.", "voice_id": "fandi2"}), encoding="utf-8")
        self.assertEqual(self.job_input(data, env={"TTS_VOICE_ID": EFRIZAL_ID})["voice_id"], "fandi2")
        self.assertEqual(self.job_input(data, "--voice-id", "efrizal1")["voice_id"], "efrizal1")

    def test_list_voices_action_sends_voice_id(self):
        captured = []

        def fake_run_async(client, jobs, args):
            captured.extend(jobs)
            for job in jobs:
                job["ok"] = True

        env = {"RUNPOD_API_KEY": "k", "RUNPOD_ENDPOINT_ID": "e"}
        with mock.patch.dict(os.environ, env), mock.patch.object(self.cl, "run_async", fake_run_async), \
                contextlib.redirect_stdout(io.StringIO()):
            code = self.cl.main(["--action", "list_voices", "--voice-id", FANDI_ID, "--env-file", str(self.empty_env)])
            self.assertEqual(code, 0)
            code = self.cl.main(["--action", "health", "--voice-id", FANDI_ID, "--env-file", str(self.empty_env)])
            self.assertEqual(code, 0)
        self.assertEqual(captured[0]["payload"]["input"], {"action": "list_voices", "voice_id": FANDI_ID})
        self.assertEqual(captured[1]["payload"]["input"], {"action": "health"})


if __name__ == "__main__":
    unittest.main()
