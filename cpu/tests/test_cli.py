"""Uji tts_cli.py (CLI lokal versi CPU) dengan FakeEngine dan DATA_DIR sementara.

Mencakup MP3 + metadata, batch .txt/.json, -o/--timesteps/--threads/--low-memory, --preview tanpa memuat model,
exit code 0/1/2/130, Ctrl+C (batal di batas chunk), dan pesan saat kunci engine dipegang proses lain.
Tanpa model/torch/jaringan; butuh numpy, soundfile, dan ffmpeg (FFMPEG_BIN).
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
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

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None

SR = 48000
CANONICAL = (
    "[semangat] Halo semuanya, selamat datang di kanal ini! [jeda 0.5s] "
    "[serius] Hari ini kita bahas biaya server satu per satu."
)
THREE_CHUNKS = "Kalimat satu. [jeda 0.2s] Kalimat dua. [jeda 0.2s] Kalimat tiga."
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
class TtsCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = Path(tempfile.mkdtemp(prefix="tts-cli-data-"))
        write_voice(cls.data / "voices", "default")
        write_voice(cls.data / "voices", "santai")
        (cls.data / "lexicon.json").write_text(json.dumps({"marclabs": "mark labs"}), encoding="utf-8")
        import pipeline
        import tts_cli
        import tts_engine

        cls.p, cls.te, cls.cli = pipeline, tts_engine, tts_cli
        cls._old_storage = tts_engine.STORAGE

    @classmethod
    def tearDownClass(cls):
        cls.p.reset_engine()
        cls.te.STORAGE = cls._old_storage
        shutil.rmtree(cls.data, ignore_errors=True)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="tts-cli-")
        self.dir = Path(self.tmp.name)
        self.env = mock.patch.dict(os.environ, {
            "TTS_ENGINE": "fake", "DATA_DIR": str(self.data), "VOICES_DIR": "", "LEXICON_PATH": "",
            "FAKE_CHUNK_DELAY": "", "FAKE_FAIL_ON": "", "FAKE_SAMPLE_RATE": "", "MAX_OUTPUT_MB": "",
            "MAX_SCRIPT_CHARS": "", "TTS_OUTPUT_DIR": "", "TTS_DEFAULT_EMOTION": "", "TTS_MP3_BITRATE": "",
            "TTS_TARGET_LUFS": "", "TTS_CROSSFADE_MS": "", "MP3_BITRATE": "", "TARGET_LUFS": "", "CROSSFADE_MS": "",
            "MAX_CHARS_PER_CHUNK": "", "QUALITY_RETRIES": "", "VOXCPM_TIMESTEPS": "", "VOXCPM_CFG": "",
            "VOXCPM_CLONE_MODE": "", "VOXCPM_DTYPE": "", "TORCH_NUM_THREADS": "", "MEMORY_CHECK": "0",
            "LOW_MEMORY": "", "LOW_MEMORY_SCOPE": "", "VOXCPM_MAX_LENGTH": "",
        })
        self.env.start()
        self.logging_patch = mock.patch.object(self.p, "setup_logging")
        self.logging_patch.start()
        self.p.reset_engine()
        self.te.STORAGE = self.te.configure_storage()
        self.empty_env = self.dir / "empty.env"
        self.empty_env.write_text("", encoding="utf-8")

    def tearDown(self):
        self.p.reset_engine()
        self.te.STORAGE = self._old_storage
        self.logging_patch.stop()
        self.env.stop()
        self.tmp.cleanup()

    # -- helper ----------------------------------------------------------

    def write(self, name: str, content: str) -> Path:
        path = self.dir / name
        path.write_text(content, encoding="utf-8")
        return path

    def run_cli(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = self.cli.main([*argv, "--env-file", str(self.empty_env)])
        return code, out.getvalue(), err.getvalue()

    def decode(self, data: bytes):
        proc = subprocess.run(
            [FFMPEG, "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(SR), "pipe:1"],
            input=data, capture_output=True, check=True,
        )
        return np.frombuffer(proc.stdout, dtype="<f4")

    def no_model(self):
        return mock.patch.object(self.p, "init_engine", side_effect=AssertionError("model tidak boleh dimuat"))

    # -- sukses ------------------------------------------------------------

    def test_single_file_writes_mp3_and_meta(self):
        script = self.write("video01.txt", CANONICAL)
        out_dir = self.dir / "hasil"
        code, out, err = self.run_cli(str(script), "--save-meta", "--out-dir", str(out_dir))
        self.assertEqual(code, 0, err)
        data = (out_dir / "video01.mp3").read_bytes()
        self.assertTrue(data[:3] == b"ID3" or data[0] == 0xFF)
        meta = json.loads((out_dir / "video01.meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["status"], "success")
        self.assertNotIn("audio_base64", meta)
        self.assertEqual(meta["size_bytes"], len(data))
        self.assertEqual(meta["engine"]["engine"], "fake")
        self.assertIn("peak_ram_mb", meta["engine"])
        self.assertAlmostEqual(self.decode(data).shape[0] / SR, meta["duration_sec"], delta=0.1)
        self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ["video01.meta.json", "video01.mp3"])
        for text in ("Model siap", "[1/1] video01.txt", "2 chunk; mulai sintesis...", "chunk 1/2 (50%) | berjalan",
                     "sisa ~", "chunk 2/2 (100%)", "SELESAI ->", "RTF", "puncak RAM", "audio "):
            self.assertIn(text, out)
        self.assertEqual(self.p.engine_state()["state"], "ready")

    def test_batch_txt_and_json_segments(self):
        a = self.write("a.txt", "Kalimat satu. Kalimat dua.")
        b = self.write("b.json", json.dumps({
            "segments": [{"text": "Halo semua.", "emotion": "santai"}, {"text": "Sampai jumpa.", "pause_after": 0.3}],
            "options": {"mp3_bitrate": "64k"},
        }))
        code, out, err = self.run_cli(str(a), str(b))
        self.assertEqual(code, 0, err)
        self.assertTrue((self.dir / "a.mp3").is_file())
        self.assertTrue((self.dir / "b.mp3").is_file())
        self.assertIn("[1/2] a.txt", out)
        self.assertIn("[2/2] b.json", out)
        self.assertIn("64k", out)
        self.assertIn("Total: 2/2 file berhasil", out)
        self.assertEqual(out.count("Model siap"), 1)  # model dimuat sekali untuk semua file

    def test_output_flag_timesteps_and_threads(self):
        script = self.write("x.txt", "Halo semuanya, apa kabar hari ini?")
        target = self.dir / "custom" / "nama.mp3"
        with mock.patch.object(self.p, "run_job", wraps=self.p.run_job) as spy:
            code, out, err = self.run_cli(str(script), "-o", str(target), "--timesteps", "6", "--threads", "3")
        self.assertEqual(code, 0, err)
        self.assertTrue(target.is_file())
        job = spy.call_args.args[0]
        self.assertEqual(job["input"]["options"]["inference_timesteps"], 6)
        self.assertEqual(job["input"]["output_name"], "x")
        self.assertEqual(os.environ["TORCH_NUM_THREADS"], "3")
        self.assertEqual(os.environ["OMP_NUM_THREADS"], "3")
        self.assertIn("3 thread", out)

    def test_low_memory_flag(self):
        text = ("Ini kalimat yang cukup panjang untuk dipotong menjadi beberapa bagian kecil, " * 4).strip() + "."
        script = self.write("hemat.txt", text)
        code, out, err = self.run_cli(str(script), "--save-meta", "--out-dir", str(self.dir / "normal"))
        self.assertEqual(code, 0, err)
        normal = json.loads((self.dir / "normal" / "hemat.meta.json").read_text(encoding="utf-8"))
        self.assertFalse(normal["engine"]["low_memory"])
        self.assertNotIn("hemat RAM", out)
        self.assertEqual(os.environ.get("LOW_MEMORY"), "")
        self.p.reset_engine()
        code, out, err = self.run_cli(str(script), "--low-memory", "--save-meta", "--out-dir", str(self.dir / "hemat"))
        self.assertEqual(code, 0, err)
        self.assertEqual(os.environ["LOW_MEMORY"], "1")  # diset sebelum engine dibuat (dipulihkan oleh setUp/tearDown)
        low = json.loads((self.dir / "hemat" / "hemat.meta.json").read_text(encoding="utf-8"))
        self.assertTrue(low["engine"]["low_memory"])
        self.assertGreater(low["stats"]["chunks"], normal["stats"]["chunks"], "potongan default 120 karakter")
        self.assertIn("Mode hemat RAM aktif", out)
        self.assertIn("int8 (hemat RAM)", out)
        # Opsi job eksplisit tetap menang atas default mode hemat RAM.
        code, _, err = self.run_cli(str(script), "--low-memory", "--option", "max_chars_per_chunk=600", "--save-meta",
                                    "--out-dir", str(self.dir / "opsi"))
        self.assertEqual(code, 0, err)
        explicit = json.loads((self.dir / "opsi" / "hemat.meta.json").read_text(encoding="utf-8"))
        self.assertEqual(explicit["stats"]["chunks"], 1)

    def test_low_memory_preview_matches_processing_chunks(self):
        text = ("Ini kalimat yang cukup panjang untuk dipotong menjadi beberapa bagian kecil, " * 4).strip() + "."
        script = self.write("pratinjau.txt", text)
        with self.no_model():
            code, normal, err = self.run_cli(str(script), "--preview")
            self.assertEqual(code, 0, err)
            code, low, err = self.run_cli(str(script), "--preview", "--low-memory")
            self.assertEqual(code, 0, err)
            with mock.patch.dict(os.environ, {"LOW_MEMORY": "", "MAX_CHARS_PER_CHUNK": "100"}):
                code, env_preview, err = self.run_cli(str(script), "--preview")
            self.assertEqual(code, 0, err)

        def chunks(out):
            texts = [line.split(":", 1)[1].strip() for line in out.splitlines() if line.strip().startswith("tts")]
            return [re.sub(r"\s+\(\+jeda [0-9.]+ s\)$", "", text) for text in texts]

        self.assertTrue(all(len(chunk) <= 200 for chunk in chunks(normal)))
        self.assertTrue(all(len(chunk) <= 120 for chunk in chunks(low)), chunks(low))
        self.assertGreater(len(chunks(low)), len(chunks(normal)))
        self.assertTrue(all(len(chunk) <= 100 for chunk in chunks(env_preview)), "MAX_CHARS_PER_CHUNK dihormati")

    def test_save_failure_uses_fallback_name(self):
        script = self.write("kunci.txt", "Halo semuanya.")
        (self.dir / "kunci.mp3").mkdir()
        code, out, err = self.run_cli(str(script))
        self.assertEqual(code, 0, err)
        saved = [p for p in self.dir.glob("kunci-*.mp3") if p.is_file()]
        self.assertEqual(len(saved), 1)
        self.assertGreater(saved[0].stat().st_size, 0)
        self.assertFalse(list(self.dir.glob("*.part")))

    # -- tanpa model ---------------------------------------------------------

    def test_preview_does_not_load_engine(self):
        script = self.write("pv.txt", "[semangat] Halo dari marclabs, harga Rp15.000! [jeda 1.2s] [narator] Selesai.")
        with self.no_model():
            code, out, err = self.run_cli(str(script), "--preview")
        self.assertEqual(code, 0, err)
        self.assertIn("lima belas ribu rupiah", out)
        self.assertIn("mark labs", out)  # leksikon DATA_DIR/lexicon.json ikut dipakai
        self.assertIn("Tag tidak dikenal", out)  # [narator] tidak ada di folder suara
        self.assertEqual(self.p.engine_state()["state"], "not_loaded")
        self.assertFalse((self.dir / "pv.mp3").exists())

    def test_actions(self):
        code, out, err = self.run_cli("--action", "list_voices")
        self.assertEqual(code, 0, err)
        self.assertIn('"default"', out)
        self.assertIn('"santai"', out)
        code, out, err = self.run_cli("--action", "health")
        self.assertEqual(code, 0, err)
        self.assertIn("not_loaded", out)
        self.assertEqual(self.p.engine_state()["state"], "not_loaded")
        code, out, err = self.run_cli("--action", "warmup")
        self.assertEqual(code, 0, err)
        self.assertIn('"warm"', out)
        self.assertEqual(self.p.engine_state()["state"], "ready")

    # -- exit code -----------------------------------------------------------

    def test_usage_errors_exit_2_before_loading_model(self):
        a, b = self.write("a.txt", "Satu."), self.write("b.txt", "Dua.")
        cases = (
            ([str(self.dir / "tidak-ada.txt")], "tidak ditemukan"),
            ([str(a), str(b), "-o", str(self.dir / "x.mp3")], "--output"),
            ([str(a), "--timesteps", "99"], "inference_timesteps"),
            ([str(a), "--bitrate", "100k"], "mp3_bitrate"),
            ([str(a), "--threads", "0"], "--threads"),
            (["--preview"], "--preview"),
        )
        with self.no_model():
            for argv, needle in cases:
                with self.subTest(argv=argv):
                    code, _, err = self.run_cli(*argv)
                    self.assertEqual(code, 2, err)
                    self.assertIn(needle, err)
            code, out, _ = self.run_cli()
            self.assertEqual(code, 2)
            self.assertIn("usage", out.lower())
        self.assertFalse(list(self.dir.glob("*.mp3")))

    def test_unusable_scripts_exit_2_before_loading_model(self):
        tags_only = self.write("tag.txt", "[santai] [jeda 1s] [B-roll: kota]")
        long_text = self.write("panjang.txt", "Kalimat yang cukup panjang. " * 10)
        with self.no_model(), mock.patch.dict(os.environ, {"MAX_SCRIPT_CHARS": "100"}):
            code, _, err = self.run_cli(str(tags_only), str(long_text))
        self.assertEqual(code, 2, err)
        self.assertIn("tag.txt: Naskah kosong", err)
        self.assertIn("panjang.txt: Naskah terlalu panjang", err)
        self.assertEqual(self.p.engine_state()["state"], "not_loaded")

    def test_missing_voice_stops_before_loading_model(self):
        empty = self.dir / "tanpa-suara"
        empty.mkdir()
        os.environ["VOICES_DIR"] = str(empty)  # dipulihkan oleh mock.patch.dict di setUp
        script = self.write("x.txt", "Halo semuanya.")
        with self.no_model():
            code, out, err = self.run_cli(str(script))
        self.assertEqual(code, 1, err)
        self.assertIn("[x] GAGAL: [voice_not_found]", err)
        self.assertIn("default.wav", err)
        self.assertIn("Model tidak dimuat", err)
        self.assertNotIn("Memuat", out)
        self.assertFalse((self.dir / "x.mp3").exists())
        # Suara dari --inline-voices mencukupi: lolos cek, model dimuat, MP3 jadi.
        inline = self.dir / "inline"
        write_voice(inline, "default")
        code, out, err = self.run_cli(str(script), "--inline-voices", str(inline))
        self.assertEqual(code, 0, err)
        self.assertTrue((self.dir / "x.mp3").is_file())

    def test_partial_failure_exit_1(self):
        os.environ["FAKE_FAIL_ON"] = "gagalkan"
        good = self.write("ok.txt", "Halo semuanya.")
        bad = self.write("rusak.txt", "Tolong gagalkan kalimat ini.")
        code, out, err = self.run_cli(str(good), str(bad))
        self.assertEqual(code, 1)
        self.assertTrue((self.dir / "ok.mp3").is_file())
        self.assertFalse((self.dir / "rusak.mp3").exists())
        self.assertIn("[rusak] GAGAL: [internal_error]", err)
        self.assertIn("Selesai dengan kegagalan: rusak.txt", err)
        self.assertIn("Total: 1/2 file berhasil", out)

    def test_engine_load_failure_exit_1(self):
        os.environ["TTS_ENGINE"] = "rusak"
        script = self.write("x.txt", "Halo.")
        code, _, err = self.run_cli(str(script))
        self.assertEqual(code, 1)
        self.assertIn("Model gagal dimuat", err)
        self.assertIn("rusak", err)
        self.assertFalse((self.dir / "x.mp3").exists())

    @unittest.skipUnless(fcntl is not None, "fcntl tidak tersedia")
    def test_engine_lock_held_message(self):
        holder = self.te.EngineLock(self.data / "engine.lock")
        self.assertTrue(holder.acquire())
        try:
            os.environ["TTS_ENGINE"] = "voxcpm"
            script = self.write("x.txt", "Halo.")
            code, _, err = self.run_cli(str(script))
        finally:
            holder.release()
        self.assertEqual(code, 1)
        self.assertIn("Model sudah dimuat oleh proses lain", err)
        self.assertIn(f"PID {os.getpid()}", err)
        self.assertIn("client_local.py", err)
        self.assertNotIn("Model gagal dimuat", err)
        self.assertFalse((self.dir / "x.mp3").exists())

    # -- Ctrl+C ----------------------------------------------------------------

    def test_ctrl_c_cancels_at_chunk_boundary(self):
        os.environ["FAKE_CHUNK_DELAY"] = "0.2"
        script = self.write("panjang.txt", THREE_CHUNKS + " [jeda 0.2s] " + THREE_CHUNKS)
        other = self.write("berikut.txt", "Halo.")
        real_wait = self.cli._wait_for_worker
        calls: list[int] = []

        def fake_wait(thread):
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt
            real_wait(thread)

        with mock.patch.object(self.cli, "_wait_for_worker", side_effect=fake_wait):
            code, out, err = self.run_cli(str(script), str(other))
        self.assertEqual(code, 130)
        self.assertFalse((self.dir / "panjang.mp3").exists())
        self.assertFalse((self.dir / "berikut.mp3").exists())
        self.assertIn("Ctrl+C: membatalkan di batas chunk berikutnya", err)
        self.assertIn("[panjang] DIBATALKAN", err)
        self.assertIn("1 file berikutnya tidak diproses", err)
        self.assertFalse(self.cli._WORKER.is_alive())

    def test_echoed_pipeline_logs_filtered_only_inside_main(self):
        echo_filter = self.cli._CliEchoFilter()

        def record(level, msg, args=(), exc_info=None):
            return logging.LogRecord("tts.pipeline", level, __file__, 1, msg, args, exc_info)

        self.assertFalse(echo_filter.filter(record(logging.ERROR, "Gagal memuat engine TTS: %s", ("kunci",))))
        self.assertFalse(echo_filter.filter(record(logging.WARNING, "Job %s dihentikan: %s", ("cli-1", "batal"))))
        self.assertTrue(echo_filter.filter(record(logging.WARNING, "Env %s=%r bukan angka; memakai default %s.",
                                                  ("A", "x", 1))))
        try:
            raise RuntimeError("boom")
        except RuntimeError:
            self.assertTrue(echo_filter.filter(record(logging.ERROR, "Gagal memuat engine TTS: %s", ("boom",),
                                                      sys.exc_info())))
        pipeline_logger = logging.getLogger("tts.pipeline")
        before = list(pipeline_logger.filters)
        with self.cli._quiet_echoed_logs(False):
            self.assertEqual(len(pipeline_logger.filters), len(before) + 1)
        with self.cli._quiet_echoed_logs(True):
            self.assertEqual(pipeline_logger.filters, before)
        self.assertEqual(pipeline_logger.filters, before)
        code, _, err = self.run_cli(str(self.write("ok.txt", "Halo.")))
        self.assertEqual(code, 0, err)
        self.assertEqual(pipeline_logger.filters, before)

    def test_patched_cancel_event_stops_before_synthesis(self):
        preset = threading.Event()
        preset.set()
        a, b = self.write("a.txt", "Satu."), self.write("b.txt", "Dua.")
        with mock.patch.object(self.cli, "_new_cancel_event", return_value=preset):
            code, _, err = self.run_cli(str(a), str(b))
        self.assertEqual(code, 130)
        self.assertFalse((self.dir / "a.mp3").exists())
        self.assertIn("Job dibatalkan sebelum diproses", err)
        self.assertIn("1 file berikutnya tidak diproses", err)


if __name__ == "__main__":
    unittest.main()
