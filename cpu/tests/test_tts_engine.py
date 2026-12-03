"""Unit test tts_engine versi CPU tanpa torch/model (registry suara, helper model, RAM, thread, kunci, FakeEngine).

torch, voxcpm, dan huggingface_hub diganti modul palsu lewat ``sys.modules``; tidak ada akses jaringan.
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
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
    from script_parser import ParserConfig, parse_tagged_script

try:
    import fcntl  # noqa: F401

    HAVE_FCNTL = True
except ImportError:  # pragma: no cover - Windows
    HAVE_FCNTL = False

IS_LINUX = sys.platform.startswith("linux")
SR = 48000
_OLD_TTS_LOG_LEVEL = logging.NOTSET


def setUpModule():
    global _OLD_TTS_LOG_LEVEL
    tts_logger = logging.getLogger("tts")
    _OLD_TTS_LOG_LEVEL = tts_logger.level
    tts_logger.setLevel(logging.CRITICAL)


def tearDownModule():
    logging.getLogger("tts").setLevel(_OLD_TTS_LOG_LEVEL)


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


def meminfo_text(total_gb: float, available_gb: float, swap_total_gb: float, swap_free_gb: float | None = None) -> str:
    """Isi /proc/meminfo palsu (angka dalam GiB -> kB)."""

    def kb(gb: float) -> int:
        return int(gb * 1024 * 1024)

    swap_free = swap_total_gb if swap_free_gb is None else swap_free_gb
    return (
        f"MemTotal:       {kb(total_gb)} kB\n"
        f"MemFree:        {kb(available_gb / 2)} kB\n"
        f"MemAvailable:   {kb(available_gb)} kB\n"
        "Buffers:          123456 kB\n"
        f"SwapTotal:      {kb(swap_total_gb)} kB\n"
        f"SwapFree:       {kb(swap_free)} kB\n"
        "HugePages_Total:       0\n"
    )


def write_model_dir(folder: Path, dtype: str = "bfloat16") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "model.safetensors", "audiovae.pth", "tokenizer.json"):
        content = json.dumps({"dtype": dtype, "architecture": "voxcpm2"}) if name == "config.json" else "x"
        (folder / name).write_text(content, encoding="utf-8")
    return folder


@contextlib.contextmanager
def temp_storage(**env):
    """DATA_DIR sementara + ``te.STORAGE`` yang menunjuk ke sana (dipulihkan setelahnya)."""
    with tempfile.TemporaryDirectory() as tmp:
        values = {"DATA_DIR": tmp, "VOICES_DIR": "", "LEXICON_PATH": ""}
        values.update(env)
        old = te.STORAGE
        with mock.patch.dict(os.environ, values):
            te.STORAGE = te.configure_storage()
            try:
                yield Path(tmp)
            finally:
                te.STORAGE = old


class FakeTorch(types.ModuleType):
    """Pengganti minimal modul torch untuk VoxCPMEngine."""

    __version__ = "0.0+fake"

    def __init__(self):
        super().__init__("torch")
        self.num_threads = None
        self.seeds = []

    def set_num_threads(self, n):
        self.num_threads = int(n)

    def get_num_threads(self):
        return self.num_threads or 1

    def manual_seed(self, seed):
        self.seeds.append(int(seed))

    def inference_mode(self):
        return contextlib.nullcontext()


def make_fake_voxcpm() -> types.ModuleType:
    """Modul ``voxcpm`` palsu dengan API voxcpm 2.0.3 (VoxCPM.from_pretrained + tts_model prompt cache)."""
    module = types.ModuleType("voxcpm")
    module.calls = []
    module.models = []
    module.load_error = None

    class FakeTTSModel:
        def __init__(self, path):
            config = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
            self.config = types.SimpleNamespace(dtype=config.get("dtype"))
            self.sample_rate = SR
            self.prompt_calls = []
            self.generate_calls = []
            self.failures = []

        def build_prompt_cache(self, **kwargs):
            self.prompt_calls.append(kwargs)
            return {"mode": "fake", "kwargs": kwargs}

        def generate_with_prompt_cache(self, **kwargs):
            self.generate_calls.append(kwargs)
            if self.failures:
                raise self.failures.pop(0)
            n = int(SR * max(0.6, len(kwargs["target_text"]) / 14.0))
            t = np.arange(n) / SR
            return (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)[None, :], None, None

    class VoxCPM:
        @classmethod
        def from_pretrained(cls, hf_model_id, **kwargs):
            module.calls.append((hf_model_id, kwargs))
            if module.load_error is not None:
                raise module.load_error
            model = types.SimpleNamespace(tts_model=FakeTTSModel(hf_model_id))
            module.models.append(model)
            return model

    module.VoxCPM = VoxCPM
    return module


@unittest.skipUnless(HAVE_DEPS, "numpy/soundfile tidak tersedia")
class StorageAndHelpersTest(unittest.TestCase):
    def test_configure_storage_with_data_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {"DATA_DIR": tmp, "VOICES_DIR": "", "LEXICON_PATH": ""}
            with mock.patch.dict(os.environ, env):
                for key in ("HF_HOME", "HF_HUB_CACHE", "HF_XET_CACHE"):
                    os.environ.pop(key, None)
                paths = te.configure_storage()
                root = Path(tmp)
                self.assertEqual(paths.root, root)
                self.assertEqual(paths.data_dir, root)
                self.assertEqual(paths.voices_dir, root / "voices")
                self.assertEqual(paths.lexicon_path, root / "lexicon.json")
                self.assertEqual(paths.hf_home, root / "hf-cache")
                self.assertEqual(paths.jobs_dir, root / "jobs")
                self.assertEqual(paths.tmp_dir, root / "tmp")
                self.assertEqual(paths.lock_path, root / "engine.lock")
                self.assertEqual(os.environ["HF_HOME"], str(root / "hf-cache"))
                self.assertEqual(os.environ["HF_HUB_CACHE"], str(root / "hf-cache" / "hub"))
                self.assertEqual(os.environ["HF_XET_CACHE"], str(root / "hf-cache" / "xet"))
                self.assertFalse(paths.voices_dir.exists(), "configure_storage tidak boleh membuat folder")
                paths.ensure_dirs()
                for folder in (paths.voices_dir, paths.tmp_dir):
                    self.assertTrue(folder.is_dir(), folder)
                self.assertFalse(paths.jobs_dir.exists(), "folder jobs dibuat oleh server")
                self.assertFalse(paths.hf_home.exists(), "cache HF dibuat huggingface_hub saat mengunduh")
                self.assertEqual(set(paths.to_dict()), {"data_dir", "hf_home", "voices_dir", "lexicon_path",
                                                        "jobs_dir", "tmp_dir", "lock_path"})
                json.dumps(paths.to_dict())

                os.environ["HF_HOME"] = str(root / "hf-sendiri")
                os.environ["VOICES_DIR"] = str(root / "suara-lain")
                os.environ["LEXICON_PATH"] = str(root / "kamus.json")
                custom = te.configure_storage()
                self.assertEqual(custom.hf_home, root / "hf-sendiri")
                self.assertEqual(os.environ["HF_HOME"], str(root / "hf-sendiri"), "env pengguna tidak boleh ditimpa")
                self.assertEqual(custom.voices_dir, root / "suara-lain")
                self.assertEqual(custom.lexicon_path, root / "kamus.json")

    def test_auto_env_follows_data_dir_after_env_restore(self):
        # Setelah os.environ dipulihkan (mis. mock.patch.dict), HF_HOME hasil isian otomatis tetap dianggap
        # milik modul ini, jadi tetap mengikuti DATA_DIR baru dan tidak menunjuk ke folder data default.
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            with mock.patch.dict(os.environ, {"DATA_DIR": first}):
                te.configure_storage()
            with mock.patch.dict(os.environ, {"DATA_DIR": second}):
                paths = te.configure_storage()
                self.assertEqual(paths.hf_home, Path(second) / "hf-cache")
                self.assertEqual(os.environ["HF_HUB_CACHE"], str(Path(second) / "hf-cache" / "hub"))

    def test_default_data_dir_and_reload(self):
        default = Path(te.__file__).resolve().parent / "data"
        self.assertEqual(te.DEFAULT_DATA_DIR, default)
        existed = default.exists()
        with mock.patch.dict(os.environ, {"DATA_DIR": "", "VOICES_DIR": "", "LEXICON_PATH": ""}):
            paths = te.configure_storage()
        self.assertEqual(paths.root, default)
        self.assertEqual(default.exists(), existed)
        old = te.STORAGE
        try:
            with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"DATA_DIR": tmp}):
                self.assertEqual(te.reload_storage().root, Path(tmp))
                self.assertEqual(te.STORAGE.root, Path(tmp))
        finally:
            te.STORAGE = old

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
        self.assertEqual(te.format_prompt_text("Tunggu" + chr(0x2026)), "Tunggu...")  # normalizer: elipsis -> ...
        out = te.format_prompt_text("(Tes) harga 15.000")
        self.assertNotIn("(", out)
        self.assertIn("lima belas ribu", out)
        self.assertTrue(out.endswith("."))
        self.assertEqual(te.format_prompt_text(""), "")

    def test_resolve_cpu_dtype(self):
        self.assertEqual(te.resolve_cpu_dtype("auto"), ("bfloat16", None))
        self.assertEqual(te.resolve_cpu_dtype(""), ("bfloat16", None))
        self.assertEqual(te.resolve_cpu_dtype(None), ("bfloat16", None))
        self.assertEqual(te.resolve_cpu_dtype("BF16"), ("bfloat16", None))
        dtype, warning = te.resolve_cpu_dtype("fp32")
        self.assertEqual(dtype, "float32")
        self.assertIn("RAM", warning)
        dtype, warning = te.resolve_cpu_dtype("float16")
        self.assertEqual(dtype, "bfloat16")
        self.assertIn("float16", warning)
        with self.assertRaises(te.TTSEngineError):
            te.resolve_cpu_dtype("int4")

    def test_model_dir_helpers(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "hub" / "models--openbmb--VoxCPM2" / "snapshots" / "abc123"
            snap.mkdir(parents=True)
            self.assertFalse(te.is_complete_model_dir(snap))
            write_model_dir(snap)
            self.assertTrue(te.is_complete_model_dir(snap))
            self.assertFalse(te.is_complete_model_dir(Path(tmp) / "tidak-ada"))

            work = Path(tmp) / "work"
            self.assertEqual(te.prepare_model_dir(snap, "auto", work), snap)
            self.assertEqual(te.prepare_model_dir(snap, "bf16", work), snap)
            fp32 = te.prepare_model_dir(snap, "float32", work)
            self.assertNotEqual(fp32, snap)
            self.assertEqual(fp32.parent, work)
            self.assertEqual(json.loads((fp32 / "config.json").read_text())["dtype"], "float32")
            self.assertTrue((fp32 / "model.safetensors").is_symlink())
            self.assertTrue(te.is_complete_model_dir(fp32))
            self.assertEqual(te.prepare_model_dir(snap, "fp32", work), fp32)
            with self.assertRaises(ValueError):
                te.prepare_model_dir(snap, "int4", work)
            with temp_storage() as data:
                default_work = te.prepare_model_dir(snap, "float32")
                self.assertEqual(default_work.parent, data / "tmp" / "voxcpm-model")

            with mock.patch.dict(os.environ, {"MODEL_DIR": str(snap)}):
                self.assertEqual(te.resolve_model_dir("openbmb/VoxCPM2", None), (snap, "MODEL_DIR"))
            with mock.patch.dict(os.environ, {"MODEL_DIR": str(snap.parent)}):
                with self.assertRaises(te.TTSEngineError):
                    te.resolve_model_dir("openbmb/VoxCPM2", None)

    def test_resolve_model_dir_hf_cache_and_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap = write_model_dir(Path(tmp) / "snap")
            calls = []
            state = {"cached": True, "fail": False}

            def snapshot_download(repo_id, revision=None, local_files_only=False):
                calls.append((repo_id, revision, local_files_only))
                if local_files_only and not state["cached"]:
                    raise FileNotFoundError("LocalEntryNotFoundError")
                if not local_files_only and state["fail"]:
                    raise ConnectionError("jaringan putus")
                return str(snap)

            fake_hf = types.ModuleType("huggingface_hub")
            fake_hf.snapshot_download = snapshot_download
            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}), \
                    mock.patch.dict(os.environ, {"MODEL_DIR": ""}):
                self.assertEqual(te.resolve_model_dir("openbmb/VoxCPM2", "abc123"), (snap, "hf-cache"))
                self.assertEqual(calls[-1], ("openbmb/VoxCPM2", "abc123", True))
                state["cached"] = False
                self.assertEqual(te.resolve_model_dir("openbmb/VoxCPM2", "abc123"), (snap, "hf-download"))
                self.assertEqual(calls[-1], ("openbmb/VoxCPM2", "abc123", False))
                state["fail"] = True
                with self.assertRaises(te.TTSEngineError) as ctx:
                    te.resolve_model_dir("openbmb/VoxCPM2", None)
                self.assertIn("Gagal mengunduh", str(ctx.exception))


@unittest.skipUnless(HAVE_DEPS, "numpy/soundfile tidak tersedia")
class ThreadsTest(unittest.TestCase):
    def test_thread_env_set_at_import(self):
        self.assertTrue(os.environ.get("OMP_NUM_THREADS"))
        self.assertTrue(os.environ.get("MKL_NUM_THREADS"))

    def test_usable_cpu_count(self):
        self.assertGreaterEqual(te.usable_cpu_count(), 1)
        with mock.patch("os.sched_getaffinity", side_effect=OSError("tidak didukung"), create=True), \
                mock.patch("os.cpu_count", return_value=6):
            self.assertEqual(te.usable_cpu_count(), 6)
        with mock.patch("os.sched_getaffinity", side_effect=AttributeError, create=True), \
                mock.patch("os.cpu_count", return_value=None):
            self.assertEqual(te.usable_cpu_count(), 1)

    def test_torch_num_threads_env(self):
        default = te.usable_cpu_count()
        with mock.patch.dict(os.environ, {"TORCH_NUM_THREADS": ""}):
            self.assertEqual(te.torch_num_threads(), default)
        for raw, expected in (("3", 3), (" 2 ", 2), ("abc", default), ("0", default), ("-2", default), ("1.5", default)):
            with self.subTest(raw=raw), mock.patch.dict(os.environ, {"TORCH_NUM_THREADS": raw}):
                self.assertEqual(te.torch_num_threads(), expected)

    def test_configure_thread_env_never_overrides_user_values(self):
        with mock.patch.dict(os.environ, {}):
            os.environ.pop("OMP_NUM_THREADS", None)
            os.environ.pop("MKL_NUM_THREADS", None)
            self.assertEqual(te.configure_thread_env(5), 5)
            self.assertEqual((os.environ["OMP_NUM_THREADS"], os.environ["MKL_NUM_THREADS"]), ("5", "5"))
            te.configure_thread_env(7)  # nilai yang diisi modul sendiri boleh diperbarui
            self.assertEqual((os.environ["OMP_NUM_THREADS"], os.environ["MKL_NUM_THREADS"]), ("7", "7"))
            os.environ["OMP_NUM_THREADS"] = "999"  # nilai pengguna (tidak pernah diisi otomatis)
            te.configure_thread_env(9)
            self.assertEqual((os.environ["OMP_NUM_THREADS"], os.environ["MKL_NUM_THREADS"]), ("999", "9"))
            os.environ["TORCH_NUM_THREADS"] = "4"
            os.environ.pop("MKL_NUM_THREADS")
            self.assertEqual(te.configure_thread_env(), 4)
            self.assertEqual(os.environ["MKL_NUM_THREADS"], "4")


@unittest.skipUnless(HAVE_DEPS, "numpy/soundfile tidak tersedia")
class MemoryTest(unittest.TestCase):
    def test_read_meminfo_and_snapshot(self):
        text = meminfo_text(7.63, 7.0, 2.0)
        info = te.read_meminfo(text)
        self.assertEqual(info["SwapTotal"], 2 * 1024**3)
        self.assertEqual(info["HugePages_Total"], 0)
        snap = te.memory_snapshot(text)
        self.assertEqual(snap, {"ram_total_gb": 7.63, "ram_available_gb": 7.0, "swap_total_gb": 2.0, "swap_free_gb": 2.0})
        self.assertIsNone(te.read_meminfo(""))
        no_available = te.memory_snapshot("MemTotal: 1048576 kB\nMemFree: 524288 kB\nCached: 524288 kB\n")
        self.assertEqual(no_available["ram_available_gb"], 1.0)
        self.assertIsNone(no_available["swap_total_gb"])

    def test_check_memory_pass_fail_and_message(self):
        with mock.patch.dict(os.environ, {"MEMORY_CHECK": "", "MEMORY_REQUIRED_GB": ""}):
            self.assertEqual(te.check_memory("bfloat16", meminfo_text=meminfo_text(7.63, 7.0, 8.0)), [])
            with self.assertRaises(te.TTSEngineError) as ctx:
                te.check_memory("bfloat16", meminfo_text=meminfo_text(7.63, 6.5, 2.0))
        message = str(ctx.exception)
        for needle in ("RAM + swap tidak cukup", "8.5 GB", "11.5 GB", "sudo fallocate -l 8G /swapfile", "sudo mkswap",
                       "sudo swapon /swapfile", "/etc/fstab", ".wslconfig", "swap=8GB", "[wsl2]", "wsl --shutdown",
                       "MEMORY_CHECK=0"):
            self.assertIn(needle, message)
        self.assertNotIn("RAM fisik", message)

    def test_float32_needs_more_memory(self):
        text = meminfo_text(16.0, 14.0, 0.5)
        with mock.patch.dict(os.environ, {"MEMORY_CHECK": "", "MEMORY_REQUIRED_GB": ""}):
            self.assertEqual(te.required_memory_gb("bfloat16"), 11.5)
            self.assertEqual(te.required_memory_gb("float32"), 15.0)
            self.assertEqual(te.check_memory("bfloat16", meminfo_text=text), [])
            with self.assertRaises(te.TTSEngineError) as ctx:
                te.check_memory("float32", meminfo_text=text)
        self.assertIn("VOXCPM_DTYPE=bfloat16", str(ctx.exception))

    def test_required_override_and_bypass(self):
        low = meminfo_text(3.8, 3.0, 0.0)
        with mock.patch.dict(os.environ, {"MEMORY_CHECK": "", "MEMORY_REQUIRED_GB": "2.5"}):
            self.assertEqual(te.required_memory_gb(), 2.5)
            warnings = te.check_memory(meminfo_text=low)
            self.assertTrue(any("RAM fisik" in w for w in warnings))
        for bad in ("abc", "0", "-3", "nan"):
            with self.subTest(bad=bad), mock.patch.dict(os.environ, {"MEMORY_REQUIRED_GB": bad}):
                self.assertEqual(te.required_memory_gb(), 11.5)
        self.assertEqual(te.check_memory(enabled=False, meminfo_text=low), [])
        with mock.patch.dict(os.environ, {"MEMORY_CHECK": "0", "MEMORY_REQUIRED_GB": ""}):
            self.assertEqual(te.check_memory(meminfo_text=low), [])
        with mock.patch.dict(os.environ, {"MEMORY_CHECK": "1", "MEMORY_REQUIRED_GB": ""}):
            with self.assertRaises(te.TTSEngineError):
                te.check_memory(meminfo_text=low)
            warnings = te.check_memory(required_gb=1.0, meminfo_text=low)
            self.assertEqual(len(warnings), 1)
            self.assertIn("RAM fisik hanya 3.8 GB", warnings[0])

    def test_low_ram_warning_and_message(self):
        with mock.patch.dict(os.environ, {"MEMORY_CHECK": "", "MEMORY_REQUIRED_GB": ""}):
            warnings = te.check_memory(meminfo_text=meminfo_text(5.8, 5.0, 10.0))
            self.assertEqual(len(warnings), 1)
            self.assertIn("RAM fisik hanya 5.8 GB", warnings[0])
            self.assertIn("sangat lambat", warnings[0])
            with self.assertRaises(te.TTSEngineError) as ctx:
                te.check_memory(meminfo_text=meminfo_text(3.8, 3.0, 2.0, swap_free_gb=1.0))
        # kekurangan 11.5 - (3.0 + 1.0) = 7.5 GB; swap total 2 GB -> saran 2 + 7.5 + 1 = 10.5 -> 11 GB
        self.assertIn("RAM fisik hanya 3.8 GB", str(ctx.exception))
        self.assertIn("swap=11GB", str(ctx.exception))
        self.assertIn("fallocate -l 11G", str(ctx.exception))

    def test_skips_without_meminfo(self):
        with mock.patch.object(te, "MEMINFO_PATH", "/tidak/ada/meminfo"), \
                mock.patch.dict(os.environ, {"MEMORY_CHECK": "1"}):
            self.assertIsNone(te.read_meminfo())
            self.assertIsNone(te.memory_snapshot())
            self.assertEqual(te.check_memory("float32"), [])

    def test_is_memory_error(self):
        self.assertTrue(te.is_memory_error(MemoryError()))
        self.assertTrue(te.is_memory_error(RuntimeError("DefaultCPUAllocator: can't allocate memory: you tried")))
        self.assertTrue(te.is_memory_error(OSError(12, "Cannot allocate memory")))
        self.assertTrue(te.is_memory_error(RuntimeError("std::bad_alloc")))
        self.assertFalse(te.is_memory_error(ValueError("bukan masalah memori")))

    @unittest.skipUnless(IS_LINUX, "VmHWM/clear_refs khusus Linux")
    def test_peak_rss_and_release(self):
        if not te.reset_peak_rss():
            self.skipTest("/proc/self/clear_refs tidak didukung")
        before = te.peak_rss_mb()
        self.assertIsInstance(before, float)
        block = bytearray(120 * 1024 * 1024)
        for i in range(0, len(block), 4096):
            block[i] = 1
        peak = te.peak_rss_mb()
        self.assertGreater(peak, before + 60)
        del block
        te.release_process_memory()
        self.assertTrue(te.reset_peak_rss())
        self.assertLess(te.peak_rss_mb(), peak - 60)
        engine = te.FakeEngine(te.VoiceRegistry("/tidak/ada"))
        engine.reset_peak_memory()
        self.assertIsInstance(engine.peak_memory_mb(), float)
        engine.release_memory()

    def test_cpu_info(self):
        info = te.cpu_info()
        self.assertEqual(set(info), {"cpu_model", "cpu_bf16_native"})
        self.assertIn(info["cpu_bf16_native"], (True, False, None))
        info["cpu_model"] = "diubah"
        self.assertNotEqual(te.cpu_info()["cpu_model"], "diubah")


@unittest.skipUnless(HAVE_DEPS and HAVE_FCNTL, "numpy/soundfile/fcntl tidak tersedia")
class EngineLockTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "data" / "engine.lock"

    def tearDown(self):
        te.release_engine_lock()
        self.tmp.cleanup()

    def test_second_acquisition_fails_while_fake_engine_unaffected(self):
        first = te.EngineLock(self.path)
        self.assertTrue(first.acquire())
        self.assertTrue(first.held)
        self.assertTrue(first.acquire(), "acquire ulang pada objek yang sama = no-op")
        self.assertEqual(self.path.read_text().strip(), str(os.getpid()))
        second = te.EngineLock(self.path)
        with self.assertRaises(te.EngineLockedError) as ctx:
            second.acquire(retry_sec=0.1)
        self.assertIsInstance(ctx.exception, te.TTSEngineError)
        message = str(ctx.exception)
        self.assertTrue(message.startswith("Model sudah dimuat oleh proses lain (mis. server.py)"), message)
        self.assertIn(f"PID {os.getpid()}", message)
        self.assertFalse(second.held)
        with temp_storage(TTS_ENGINE="fake"):
            engine = te.create_engine_from_env()
        self.assertIsInstance(engine, te.FakeEngine)
        first.release()
        self.assertFalse(first.held)
        self.assertEqual(self.path.read_text(), "")
        self.assertTrue(second.acquire())
        second.release()

    def test_lock_is_visible_to_other_process(self):
        code = (
            "import fcntl, sys\n"
            "f = open(sys.argv[1], 'a+')\n"
            "try:\n"
            "    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
            "except BlockingIOError:\n"
            "    sys.exit(3)\n"
        )
        lock = te.EngineLock(self.path)
        lock.acquire()
        try:
            held = subprocess.run([sys.executable, "-c", code, str(self.path)], timeout=60)
            self.assertEqual(held.returncode, 3)
        finally:
            lock.release()
        free = subprocess.run([sys.executable, "-c", code, str(self.path)], timeout=60)
        self.assertEqual(free.returncode, 0)

    def test_process_lock_singleton(self):
        self.assertTrue(te.acquire_engine_lock(self.path))
        self.assertFalse(te.acquire_engine_lock(self.path), "proses ini sudah memegang kunci")
        with self.assertRaises(te.EngineLockedError):
            te.EngineLock(self.path).acquire(retry_sec=0)
        te.release_engine_lock()
        te.release_engine_lock()  # idempoten
        other = te.EngineLock(self.path)
        self.assertTrue(other.acquire(retry_sec=0))
        with self.assertRaises(te.EngineLockedError):
            te.acquire_engine_lock(self.path)
        other.release()


@unittest.skipUnless(HAVE_DEPS, "numpy/soundfile tidak tersedia")
class VoxCPMEngineMockTest(unittest.TestCase):
    """VoxCPMEngine dengan torch & voxcpm palsu: device cpu, bf16, thread, cek RAM, kunci, prompt cache."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.voices = root / "voices"
        write_voice(self.voices, "default")
        write_voice(self.voices, "santai", transcript=None)
        self.model_dir = write_model_dir(root / "model")
        self.lock_path = root / "engine.lock"
        self.env = mock.patch.dict(os.environ, {
            "DATA_DIR": str(root), "VOICES_DIR": "", "LEXICON_PATH": "", "MODEL_DIR": str(self.model_dir),
            "MEMORY_CHECK": "0", "MEMORY_REQUIRED_GB": "", "TORCH_NUM_THREADS": "", "VOXCPM_CLONE_MODE": "",
        })
        self.env.start()
        self.old_storage = te.STORAGE
        te.STORAGE = te.configure_storage()
        self.torch = FakeTorch()
        self.vox = make_fake_voxcpm()
        self.modules = mock.patch.dict(sys.modules, {"torch": self.torch, "voxcpm": self.vox})
        self.modules.start()

    def tearDown(self):
        te.release_engine_lock()
        self.modules.stop()
        te.STORAGE = self.old_storage
        self.env.stop()
        self.tmp.cleanup()

    def make_engine(self, **kwargs):
        options = {"dtype": "auto", "threads": 3, "memory_check": False, "lock_path": self.lock_path}
        options.update(kwargs)
        return te.VoxCPMEngine(te.VoiceRegistry(self.voices), **options)

    def assert_lock_free(self):
        if not HAVE_FCNTL:
            return
        probe = te.EngineLock(self.lock_path)
        self.assertTrue(probe.acquire(retry_sec=0))
        probe.release()

    def test_loads_on_cpu_with_bf16_threads_and_lock(self):
        engine = self.make_engine()
        self.assertEqual(self.vox.calls, [(str(self.model_dir), {"load_denoiser": False, "optimize": False, "device": "cpu"})])
        self.assertEqual((engine.device, engine.dtype, engine.optimize, engine.threads), ("cpu", "bfloat16", False, 3))
        self.assertEqual(self.torch.num_threads, 3)
        self.assertEqual(engine.sample_rate, SR)
        info = engine.info()
        json.dumps(info)
        for key, value in (("engine", "voxcpm"), ("device", "cpu"), ("dtype", "bfloat16"), ("threads", 3),
                           ("model_source", "MODEL_DIR"), ("optimize", False), ("sample_rate", SR),
                           ("torch_version", "0.0+fake"), ("model_dir", str(self.model_dir))):
            self.assertEqual(info[key], value, key)
        for key in ("ram_total_gb", "swap_total_gb", "cpu_model", "cpu_bf16_native", "load_sec", "warnings"):
            self.assertIn(key, info)
        if HAVE_FCNTL:
            with self.assertRaises(te.EngineLockedError):
                te.EngineLock(self.lock_path).acquire(retry_sec=0)

        parsed = parse_tagged_script(
            "Halo semuanya, ini kalimat pertama yang cukup panjang untuk diuji. "
            "Ini kalimat kedua yang juga cukup panjang supaya jadi dua chunk.",
            ParserConfig(max_chars_per_chunk=60),
        )
        self.assertGreaterEqual(parsed.chunk_count, 2)
        options = te.SynthesisOptions(seed=5, inference_timesteps=8, cfg_value=1.5)
        result = engine.synthesize(parsed.segments, options)
        tts = self.vox.models[0].tts_model
        self.assertEqual(len(tts.generate_calls), parsed.chunk_count)
        self.assertEqual(len(tts.prompt_calls), 1, "prompt cache dipakai ulang antar chunk")
        prompt = tts.prompt_calls[0]
        self.assertEqual(prompt["prompt_text"], "Halo, ini suara saya.")
        self.assertEqual(prompt["prompt_wav_path"], prompt["reference_wav_path"])
        call = tts.generate_calls[0]
        self.assertEqual((call["inference_timesteps"], call["cfg_value"], call["retry_badcase"]), (8, 1.5, True))
        self.assertIs(call["prompt_cache"]["kwargs"], prompt)
        self.assertIn(5, self.torch.seeds)
        self.assertEqual(result.sample_rate, SR)
        self.assertGreater(result.stats["speech_sec"], 1.0)

        reference = parse_tagged_script("[santai] Suara tanpa transkrip memakai mode reference.")
        result = engine.synthesize(reference.segments, te.SynthesisOptions())
        self.assertEqual(set(tts.prompt_calls[-1]), {"reference_wav_path"})
        self.assertTrue(any("reference" in w for w in result.warnings))

    def test_dtype_variants(self):
        engine = self.make_engine(dtype="float32")
        self.assertEqual(engine.dtype, "float32")
        self.assertNotEqual(engine.model_dir, self.model_dir)
        self.assertEqual(engine.model_dir.parent, te.STORAGE.tmp_dir / "voxcpm-model")
        self.assertEqual(json.loads((engine.model_dir / "config.json").read_text())["dtype"], "float32")
        self.assertEqual(self.vox.models[-1].tts_model.config.dtype, "float32")
        self.assertTrue(any("RAM" in w for w in engine.info()["warnings"]))
        te.release_engine_lock()

        engine = self.make_engine(dtype="float16")
        self.assertEqual(engine.dtype, "bfloat16")
        self.assertEqual(engine.model_dir, self.model_dir)
        self.assertTrue(any("float16" in w for w in engine.info()["warnings"]))
        te.release_engine_lock()

        calls = len(self.vox.calls)
        with self.assertRaises(te.TTSEngineError):
            self.make_engine(dtype="int8")
        self.assertEqual(len(self.vox.calls), calls)
        self.assert_lock_free()

    @unittest.skipUnless(IS_LINUX, "cek RAM membaca /proc/meminfo (Linux)")
    def test_memory_check_runs_before_load(self):
        meminfo = Path(self.tmp.name) / "meminfo"
        meminfo.write_text(meminfo_text(7.63, 6.0, 2.0), encoding="ascii")
        with mock.patch.object(te, "MEMINFO_PATH", str(meminfo)):
            with self.assertRaises(te.TTSEngineError) as ctx:
                self.make_engine(memory_check=True)
            self.assertIn("swapon", str(ctx.exception))
            self.assertIn("MEMORY_CHECK=0", str(ctx.exception))
            self.assertEqual(self.vox.calls, [], "model tidak boleh dimuat bila RAM kurang")
            self.assertIsNone(self.torch.num_threads, "torch belum disentuh sebelum cek RAM")
            self.assert_lock_free()

            with mock.patch.dict(os.environ, {"MEMORY_CHECK": "1"}):
                with self.assertRaises(te.TTSEngineError):
                    self.make_engine(memory_check=None)
            self.assertEqual(self.vox.calls, [])
            self.make_engine(memory_check=None)  # env MEMORY_CHECK=0 (setUp) -> dilewati
            self.assertEqual(len(self.vox.calls), 1)
            te.release_engine_lock()

            meminfo.write_text(meminfo_text(5.5, 5.0, 8.0), encoding="ascii")
            engine = self.make_engine(memory_check=True)
            self.assertTrue(any("RAM fisik" in w for w in engine.info()["warnings"]))

    @unittest.skipUnless(HAVE_FCNTL, "fcntl tidak tersedia")
    def test_lock_held_by_other_process_blocks_load_but_not_fake_engine(self):
        other = te.EngineLock(self.lock_path)
        other.acquire()
        try:
            with self.assertRaises(te.EngineLockedError) as ctx:
                self.make_engine()
            self.assertIn("Model sudah dimuat oleh proses lain", str(ctx.exception))
            self.assertEqual(self.vox.calls, [])
            with mock.patch.dict(os.environ, {"TTS_ENGINE": "fake"}):
                self.assertIsInstance(te.create_engine_from_env(), te.FakeEngine)
        finally:
            other.release()
        self.make_engine()
        self.assertEqual(len(self.vox.calls), 1)

    def test_load_failure_releases_lock(self):
        self.vox.load_error = RuntimeError("DefaultCPUAllocator: can't allocate memory: you tried to allocate 1 bytes")
        with self.assertRaises(te.TTSEngineError) as ctx:
            self.make_engine()
        message = str(ctx.exception)
        self.assertIn("Gagal memuat VoxCPM2", message)
        self.assertIn(te.MEMORY_HINT, message)
        self.assert_lock_free()
        self.vox.load_error = ValueError("config rusak")
        with self.assertRaises(te.TTSEngineError) as ctx:
            self.make_engine()
        self.assertNotIn(te.MEMORY_HINT, str(ctx.exception))
        self.assert_lock_free()

    def test_missing_torch_or_voxcpm_is_clear_error(self):
        with mock.patch.dict(sys.modules, {"torch": None}):
            with self.assertRaises(te.TTSEngineError) as ctx:
                self.make_engine()
        self.assertIn("download.pytorch.org/whl/cpu", str(ctx.exception))
        self.assert_lock_free()
        with mock.patch.dict(sys.modules, {"voxcpm": None}):
            with self.assertRaises(te.TTSEngineError) as ctx:
                self.make_engine()
        self.assertIn("voxcpm", str(ctx.exception))
        self.assert_lock_free()

    def test_generate_chunk_retries_once_on_memory_error(self):
        engine = self.make_engine()
        tts = self.vox.models[0].tts_model
        voice = engine.registry.get("default")
        options = te.SynthesisOptions()
        tts.failures = [MemoryError()]
        audio = engine.generate_chunk("Halo semuanya.", voice, options, 1, "ref_continuation")
        self.assertGreater(audio.size, 0)
        self.assertEqual(len(tts.generate_calls), 2)
        tts.failures = [MemoryError(), MemoryError()]
        with self.assertRaises(MemoryError):
            engine.generate_chunk("Halo semuanya.", voice, options, None, "ref_continuation")
        self.assertEqual(len(tts.generate_calls), 4)
        tts.failures = [RuntimeError("bentuk tensor salah")]
        with self.assertRaises(RuntimeError):
            engine.generate_chunk("Halo semuanya.", voice, options, None, "ref_continuation")
        self.assertEqual(len(tts.generate_calls), 5, "error non-memori tidak diulang")

        # Job sudah dibatalkan (atau server berhenti) saat RAM habis: generasi tidak diulang.
        def cancelled():
            raise te.JobCancelledError("Job dibatalkan setelah 0/1 chunk.")

        tts.failures = [MemoryError()]
        with self.assertRaises(te.JobCancelledError):
            engine._generate_checked("Halo semuanya.", voice, options, None, "ref_continuation", 0, lambda _m: None,
                                     cancelled)
        self.assertEqual(len(tts.generate_calls), 6, "tidak diulang setelah dibatalkan")
        self.assertIsNone(engine._cancel_check)

    def test_create_engine_from_env_passes_cpu_settings(self):
        env = {"TTS_ENGINE": "voxcpm", "VOXCPM_DTYPE": "float32", "TORCH_NUM_THREADS": "2", "MEMORY_CHECK": "0",
               "MODEL_ID": "org/model", "MODEL_REVISION": "abc", "VOXCPM_DEVICE": "cuda"}
        with mock.patch.dict(os.environ, env), mock.patch.object(te, "VoxCPMEngine") as engine_cls:
            te.create_engine_from_env()
        args, kwargs = engine_cls.call_args
        self.assertIsInstance(args[0], te.VoiceRegistry)
        self.assertEqual(args[0].voices_dir, te.STORAGE.voices_dir)
        self.assertEqual(kwargs, {"model_id": "org/model", "revision": "abc", "dtype": "float32", "threads": 2,
                                  "memory_check": False, "lock_path": te.STORAGE.lock_path})
        self.assertTrue(te.STORAGE.voices_dir.is_dir())
        self.assertTrue(te.STORAGE.tmp_dir.is_dir())
        with mock.patch.dict(os.environ, {"TTS_ENGINE": "", "VOXCPM_DTYPE": "", "MODEL_ID": "", "MODEL_REVISION": "",
                                          "MEMORY_CHECK": ""}), \
                mock.patch.object(te, "VoxCPMEngine") as engine_cls:
            te.create_engine_from_env()
        kwargs = engine_cls.call_args[1]
        self.assertEqual((kwargs["model_id"], kwargs["revision"], kwargs["dtype"], kwargs["memory_check"]),
                         (te.DEFAULT_MODEL_ID, te.DEFAULT_MODEL_REVISION, "auto", True))
        self.assertEqual(kwargs["threads"], te.usable_cpu_count())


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
            self.assertEqual(found["default"].source, "folder")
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

    def test_concurrent_scan_while_folder_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            voices = Path(tmp) / "voices"
            write_voice(voices, "default")
            registry = te.VoiceRegistry(voices)
            errors: list[BaseException] = []

            def worker(index: int) -> None:
                try:
                    for step in range(12):
                        if index == 0 and step % 4 == 0:
                            write_voice(voices, f"v{step}", seconds=6.0)
                        found = registry.scan()
                        if "default" not in found:
                            raise AssertionError("suara default hilang saat scan paralel")
                        registry.scan_warnings  # noqa: B018
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(60)
            self.assertEqual(errors, [])
            self.assertTrue({"default", "v0", "v4", "v8"} <= registry.names())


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
        self.assertEqual(calls, [(0, 3), (1, 3), (2, 3), (3, 3)])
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

    def test_failing_progress_callback_is_ignored(self):
        parsed = parse_tagged_script("Halo semuanya.")

        def broken(done, total):
            raise RuntimeError("progress rusak")

        result = self.engine.synthesize(parsed.segments, te.SynthesisOptions(), progress=broken)
        self.assertEqual(result.stats["chunks"], 1)

    def test_cancel_between_chunks(self):
        parsed = parse_tagged_script("Kalimat satu. [jeda 0.2s] Kalimat dua. [jeda 0.2s] Kalimat tiga.")
        self.assertEqual(parsed.chunk_count, 3)
        seen = []

        def progress(done, total):
            seen.append(done)

        with self.assertRaises(te.JobCancelledError) as ctx:
            self.engine.synthesize(parsed.segments, te.SynthesisOptions(), progress=progress,
                                   should_cancel=lambda: len(seen) >= 2)
        self.assertEqual(seen, [0, 1])
        self.assertIn("1/3", str(ctx.exception))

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
        with self.assertRaises(te.VoiceNotFoundError) as ctx:
            engine.synthesize(parsed.segments, te.SynthesisOptions())
        self.assertIn("default.wav", str(ctx.exception))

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

    def test_quality_retry_stops_when_cancelled(self):
        class AlwaysShort(te.FakeEngine):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.calls = 0

            def generate_chunk(self, text, voice, options, seed, clone_mode):
                self.calls += 1
                return np.full(int(0.1 * SR), 0.3, dtype=np.float32)  # terlalu pendek -> memicu ulang

        engine = AlwaysShort(te.VoiceRegistry(self.voices))
        parsed = parse_tagged_script("Ini kalimat yang cukup panjang untuk menguji ulang otomatis.")
        engine.synthesize(parsed.segments, te.SynthesisOptions(quality_retries=3))
        self.assertEqual(engine.calls, 4)  # tanpa pembatalan: 1 + 3 percobaan
        engine.calls = 0
        with self.assertRaises(te.JobCancelledError) as ctx:
            engine.synthesize(
                parsed.segments, te.SynthesisOptions(quality_retries=3), should_cancel=lambda: engine.calls >= 1
            )
        self.assertEqual(engine.calls, 1, "pembatalan dicek sebelum mengulang chunk")
        self.assertIn("0/1", str(ctx.exception))
        self.assertIsNone(engine._cancel_check)

    def test_fail_on(self):
        engine = te.FakeEngine(te.VoiceRegistry(self.voices), fail_on="RUSAK")
        parsed = parse_tagged_script("Teks RUSAK di sini.")
        with self.assertRaises(RuntimeError):
            engine.synthesize(parsed.segments, te.SynthesisOptions())

    def test_chunk_delay(self):
        engine = te.FakeEngine(te.VoiceRegistry(self.voices), chunk_delay=0.05)
        self.assertEqual(engine.chunk_delay, 0.05)
        parsed = parse_tagged_script("Kalimat satu. [jeda 0.2s] Kalimat dua. [jeda 0.2s] Kalimat tiga.")
        self.assertEqual(parsed.chunk_count, 3)
        started = time.perf_counter()
        engine.synthesize(parsed.segments, te.SynthesisOptions())
        self.assertGreaterEqual(time.perf_counter() - started, 0.15)
        info = engine.info()
        json.dumps(info)
        self.assertEqual((info["engine"], info["device"], info["chunk_delay"]), ("fake", "cpu", 0.05))
        self.assertIn("threads", info)
        self.assertEqual(te.FakeEngine(te.VoiceRegistry(self.voices), chunk_delay=-1).chunk_delay, 0.0)

    def test_create_engine_from_env(self):
        with temp_storage(TTS_ENGINE="fake", FAKE_SAMPLE_RATE="24000", FAKE_CHUNK_DELAY="0.25") as data:
            engine = te.create_engine_from_env()
            self.assertIsInstance(engine, te.FakeEngine)
            self.assertEqual(engine.sample_rate, 24000)
            self.assertEqual(engine.chunk_delay, 0.25)
            self.assertEqual(engine.registry.voices_dir, data / "voices")
            self.assertTrue((data / "voices").is_dir())
            for raw in ("abc", "-1", "nan", ""):
                with self.subTest(raw=raw), mock.patch.dict(os.environ, {"FAKE_CHUNK_DELAY": raw}):
                    self.assertEqual(te.create_engine_from_env().chunk_delay, 0.0)
            with mock.patch.dict(os.environ, {"TTS_ENGINE": "lain"}):
                with self.assertRaises(te.TTSEngineError):
                    te.create_engine_from_env()


if __name__ == "__main__":
    unittest.main()
