"""Uji integrasi ujung-ke-ujung versi CPU: server.py + client_local.py + tts_cli.py sungguhan.

server.py berjalan di thread (ServerApp, 127.0.0.1 port 0) atau sebagai proses sungguhan (seperti service
systemd), selalu dengan TTS_ENGINE=fake dan DATA_DIR sementara berisi lima suara sintetis. client_local.main()
dipakai persis seperti oleh pengguna (TTS_SERVER_URL + TTS_API_KEY) dengan contoh di examples/:
- naskah .txt + segmen .json (batch) -> MP3 valid + .meta.json, posisi antrean & progres chunk tercetak;
- --mode runsync;
- --detach, lalu perintah --fetch yang dicetak client dijalankan apa adanya; --jobs (tabel & -v JSON);
- --action list_voices / warmup dan --server-health (juga lewat prefiks /v2/<id> gaya RunPod);
- API key salah / kosong -> exit 1 dengan pesan HTTP 401 yang jelas, tanpa job masuk antrean;
- server.py sebagai proses dengan .env dari .env.example + TTS_API_KEY acak (seperti setup_vps.sh) yang juga
  dibaca client: --detach, SIGTERM (= systemctl restart), start ulang, lalu --fetch -> job yang antre tetap
  diproses, job yang sedang berjalan CANCELLED.
tts_cli.main() dijalankan pada contoh yang sama (MP3 valid, baris RTF, ringkasan total), hasilnya dibandingkan
dengan hasil lewat server, dan --action list_voices tidak memuat model.

Tanpa model/torch/jaringan luar; butuh numpy, soundfile, dan ffmpeg (FFMPEG_BIN). Folder proyek tidak
disentuh: contoh hanya dibaca, semua output ditulis ke folder sementara, dan .env proyek tidak dimuat
(--env-file selalu menunjuk file di folder sementara).
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
import os
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

CPU_DIR = Path(__file__).resolve().parents[1]
EXAMPLES = CPU_DIR / "examples"
NASKAH = EXAMPLES / "naskah_contoh.txt"
SEGMENTS = EXAMPLES / "segments_contoh.json"
sys.path.insert(0, str(CPU_DIR))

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
API_KEY = "kunci-uji-integrasi-0123456789abcdef"
VOICES = ("default", "santai", "semangat", "serius", "pelan")
NASKAH_VOICES = ("semangat", "santai", "serius", "pelan")
POLL = "0.05"
JOB_ID_RE = re.compile(r"dikirim: job (cpu-[0-9a-f]{32})")
RTF_LINE_RE = re.compile(
    r"audio (\d+\.\d) s[^|]*\| proses (\d+\.\d) s[^|]*\| RTF (\d+\.\d\d) \| puncak RAM (\d+|\?) MB"
)
READY_RE = re.compile(r"siap di (http://127\.0\.0\.1:\d+)")
# Potongan teks contoh yang TIDAK boleh muncul di log server (log hanya berisi id, jumlah, dan panjang).
SCRIPT_WORDS = ("Pernah kepikiran", "Halo semuanya")
# Env yang bisa bocor dari shell pengembang dan mengubah hasil: dikosongkan selama modul ini berjalan.
BLANK_ENV = (
    "VOICES_DIR", "LEXICON_PATH", "MODEL_DIR", "FAKE_FAIL_ON", "FAKE_SAMPLE_RATE", "MAX_OUTPUT_MB",
    "MAX_SCRIPT_CHARS", "MAX_PAUSE_SEC", "TTS_DEFAULT_EMOTION", "MP3_BITRATE", "TARGET_LUFS", "CROSSFADE_MS",
    "MAX_CHARS_PER_CHUNK", "QUALITY_RETRIES", "VOXCPM_TIMESTEPS", "VOXCPM_CFG", "VOXCPM_CLONE_MODE",
    "VOXCPM_DTYPE", "TORCH_NUM_THREADS", "TTS_HOST", "TTS_PORT", "MAX_QUEUE", "RESULT_TTL_HOURS",
    "MAX_REQUEST_MB", "TTS_MODE", "TTS_OUTPUT_DIR", "TTS_POLL_INTERVAL", "TTS_TIMEOUT", "TTS_MP3_BITRATE",
    "TTS_TARGET_LUFS", "TTS_CROSSFADE_MS", "TTS_SERVER_URL", "LOW_MEMORY", "LOW_MEMORY_SCOPE", "VOXCPM_MAX_LENGTH",
    "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY",
)

server = pipeline = tts_engine = client_local = tts_cli = None  # di-import di setUpModule
_STATE: dict = {}


def write_voice(folder: Path, name: str, seconds: float = 6.0) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * SR)) / SR
    sf.write(str(folder / f"{name}.wav"), (0.2 * np.sin(2 * np.pi * 160 * t)).astype(np.float32), SR, subtype="PCM_16")
    (folder / f"{name}.txt").write_text("Halo, ini contoh suara saya.\n", encoding="utf-8")


def decode_mp3(data: bytes):
    proc = subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(SR), "pipe:1"],
        input=data, capture_output=True, check=True,
    )
    return np.frombuffer(proc.stdout, dtype="<f4")


def setUpModule():
    global server, pipeline, tts_engine, client_local, tts_cli
    if not (HAVE_DEPS and FFMPEG):
        return
    data = Path(tempfile.mkdtemp(prefix="tts-integrasi-data-"))
    for name in VOICES:
        write_voice(data / "voices", name)
    env = mock.patch.dict(os.environ, {
        "TTS_ENGINE": "fake", "DATA_DIR": str(data), "FAKE_CHUNK_DELAY": "0", "MEMORY_CHECK": "0",
        "TTS_API_KEY": API_KEY, **dict.fromkeys(BLANK_ENV, ""),
    })
    env.start()
    try:
        import client_local as client_module
        import pipeline as pipeline_module
        import server as server_module
        import tts_cli as cli_module
        import tts_engine as engine_module
    except BaseException:
        env.stop()
        shutil.rmtree(data, ignore_errors=True)
        raise
    server, pipeline, tts_engine = server_module, pipeline_module, engine_module
    client_local, tts_cli = client_module, cli_module
    tts_logger = logging.getLogger("tts")
    _STATE.update(data=data, env=env, storage=tts_engine.STORAGE, log_level=tts_logger.level)
    tts_logger.setLevel(logging.CRITICAL)
    tts_engine.STORAGE = tts_engine.configure_storage()  # DATA_DIR sementara, bukan cpu/data
    pipeline.reset_engine()


def tearDownModule():
    if not _STATE:
        return
    pipeline.reset_engine()
    tts_engine.STORAGE = _STATE["storage"]
    logging.getLogger("tts").setLevel(_STATE["log_level"])
    _STATE["env"].stop()
    shutil.rmtree(_STATE["data"], ignore_errors=True)
    _STATE.clear()


@unittest.skipUnless(HAVE_DEPS and FFMPEG, "numpy/soundfile/ffmpeg tidak tersedia")
class IntegrationBase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="tts-integrasi-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.empty_env = self.tmp / "kosong.env"
        self.empty_env.write_text("", encoding="utf-8")

    # -- server di thread ----------------------------------------------------

    def start_server(self, chunk_delay: str = "0"):
        """server.py sungguhan (ServerApp) di 127.0.0.1 port acak; TTS_SERVER_URL client diarahkan ke sana.

        ``chunk_delay`` (FAKE_CHUNK_DELAY) > 0 membuat status IN_QUEUE / IN_PROGRESS sempat terlihat client.
        """
        pipeline.reset_engine()
        delay_env = mock.patch.dict(os.environ, {"FAKE_CHUNK_DELAY": chunk_delay})
        delay_env.start()
        self.addCleanup(delay_env.stop)
        config = server.ServerConfig(host="127.0.0.1", port=0, api_key=API_KEY)
        app = server.ServerApp(config, jobs_dir=self.tmp / "jobs")
        app.start(poll_interval=0.05)
        self.addCleanup(self.stop_server, app)
        self.wait_until(lambda: pipeline.engine_state()["state"] == "ready", "engine fake siap")
        url_env = mock.patch.dict(os.environ, {"TTS_SERVER_URL": app.url})
        url_env.start()
        self.addCleanup(url_env.stop)
        return app

    @staticmethod
    def stop_server(app):
        app.stop(timeout=15)
        worker = app.manager._worker
        if worker is not None:
            worker.join(15)

    def wait_until(self, predicate, message, timeout=15.0):
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() > deadline:
                self.fail(f"timeout menunggu {message}")
            time.sleep(0.01)

    # -- menjalankan entry point -------------------------------------------

    def run_main(self, main, *argv, env_file: Path | None = None):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main([*argv, "--env-file", str(env_file or self.empty_env)])
        return code, out.getvalue(), err.getvalue()

    def client(self, *argv, env_file: Path | None = None):
        return self.run_main(client_local.main, *argv, "--poll-interval", POLL, env_file=env_file)

    # -- pemeriksaan hasil ---------------------------------------------------

    def assert_mp3(self, path: Path, meta: dict | None = None) -> float:
        """MP3 bisa di-decode ffmpeg, tidak hening, dan (bila ada meta) durasi & ukuran cocok."""
        self.assertTrue(path.is_file(), path)
        data = path.read_bytes()
        self.assertTrue(data[:3] == b"ID3" or (data[0] == 0xFF and data[1] & 0xE0 == 0xE0), path)
        samples = decode_mp3(data)
        seconds = samples.shape[0] / SR
        self.assertGreater(seconds, 2.0, path)
        self.assertGreater(float(np.sqrt(np.mean(np.square(samples)))), 1e-3, path)
        if meta is not None:
            self.assertAlmostEqual(seconds, meta["duration_sec"], delta=0.1)
            self.assertEqual(meta["size_bytes"], len(data))
        return seconds

    def load_meta(self, path: Path, voices: tuple[str, ...]) -> dict:
        self.assertTrue(path.is_file(), path)
        meta = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(meta["status"], "success")
        self.assertNotIn("audio_base64", meta)
        self.assertEqual((meta["audio_format"], meta["mime_type"], meta["channels"]), ("mp3", "audio/mpeg", 1))
        self.assertEqual(meta["engine"]["engine"], "fake")
        self.assertEqual(meta["engine"]["device"], "cpu")
        for key in ("threads", "peak_ram_mb", "dtype"):
            self.assertIn(key, meta["engine"])
        self.assertGreater(meta["stats"]["chunks"], 1)
        self.assertGreater(meta["stats"]["rtf"], 0)
        used = meta["stats"]["voices_used"]
        self.assertTrue(set(voices) <= set(used), used)
        self.assertTrue(meta["segments"])  # timeline untuk editing (README "Referensi API server": start_sec / end_sec)
        previous_end = 0.0
        for segment in meta["segments"]:
            self.assertLessEqual(previous_end - 0.001, segment["start_sec"])
            self.assertLessEqual(segment["start_sec"], segment["end_sec"])
            previous_end = segment["end_sec"]
        self.assertLessEqual(previous_end, meta["duration_sec"] + 0.001)
        self.assertFalse([w for w in meta["warnings"] if "tidak ditemukan" in w], meta["warnings"])
        return meta

    @staticmethod
    def json_after(text: str, marker: str) -> dict:
        index = text.index(marker) + len(marker)
        return json.loads(text[index:])

    @staticmethod
    def fetch_argv(out: str) -> list[str]:
        """Argumen dari perintah ``python client_local.py --fetch ...`` yang dicetak --detach."""
        commands = [line.strip() for line in out.splitlines() if line.strip().startswith("python client_local.py --fetch")]
        if len(commands) != 1:
            raise AssertionError(f"perintah --fetch tidak tercetak tepat sekali:\n{out}")
        return shlex.split(commands[0])[2:]


class ClientServerIntegrationTest(IntegrationBase):
    """client_local.py -> server.py sungguhan (HTTP, antrean, persistensi) -> MP3 di folder output."""

    def test_examples_batch_txt_and_json_to_mp3_with_meta(self):
        app = self.start_server(chunk_delay="0.05")
        out_dir = self.tmp / "hasil"
        code, out, err = self.client(str(NASKAH), str(SEGMENTS), "--out-dir", str(out_dir), "--save-meta")
        self.assertEqual(code, 0, err + out)
        self.assertEqual(
            sorted(p.name for p in out_dir.iterdir()),
            ["naskah_contoh.meta.json", "naskah_contoh.mp3", "segments_contoh.meta.json", "segments_contoh.mp3"],
        )
        naskah = self.load_meta(out_dir / "naskah_contoh.meta.json", NASKAH_VOICES)
        segmen = self.load_meta(out_dir / "segments_contoh.meta.json", VOICES)
        self.assert_mp3(out_dir / "naskah_contoh.mp3", naskah)
        self.assert_mp3(out_dir / "segments_contoh.mp3", segmen)
        self.assertEqual(naskah["output_name"], "naskah_contoh")
        self.assertEqual(segmen["output_name"], "contoh-segmen")  # output_name dari file JSON
        self.assertEqual(segmen["stats"]["segments"], 6)
        self.assertEqual(naskah["bitrate"], "128k")
        for meta in (naskah, segmen):  # default server: loudnorm 2-pass ke -16 LUFS
            self.assertEqual(meta["loudness"]["mode"], "loudnorm_2pass")

        ids = JOB_ID_RE.findall(out)
        self.assertEqual(len(ids), 2, out)
        # Kedua job diproses server FIFO; job kedua sempat menunggu di antrean.
        first, second = (app.manager.get_record(job_id) for job_id in ids)
        self.assertEqual((first["status"], second["status"]), ("COMPLETED", "COMPLETED"))
        self.assertLessEqual(first["finished_ts"], second["started_ts"])
        self.assertRegex(out, r"\[segments_contoh\]\s+posisi antrean \d+ \| model siap")
        self.assertRegex(out, r"\[naskah_contoh\]\s+chunk \d+/\d+ \(\d+%\) \| berjalan")
        for name in ("naskah_contoh", "segments_contoh"):
            self.assertIn(f"[{name}] SELESAI -> {out_dir / (name + '.mp3')}", out)
        self.assertRegex(out, r"durasi \d+\.\d s \| 128k \| \d+\.\d\d MB \| \d+ chunk \| RTF \d+\.\d\d")
        self.assertRegex(out, r"proses \S+ \| antre \S+ \| puncak RAM \d+ MB \| \d+ thread \| float32")
        self.assertNotIn("Traceback", err)
        # Server menyimpan MP3 yang sama dengan yang diterima client.
        self.assertEqual((self.tmp / "jobs" / f"{ids[0]}.mp3").read_bytes(), (out_dir / "naskah_contoh.mp3").read_bytes())

    def test_runsync_mode_saves_mp3(self):
        self.start_server()
        out_file = self.tmp / "sync" / "segmen.mp3"
        with mock.patch.dict(os.environ, {"TTS_TARGET_LUFS": "off"}):
            code, out, err = self.client(str(SEGMENTS), "--mode", "runsync", "-o", str(out_file), "--save-meta")
        self.assertEqual(code, 0, err + out)
        # id job diketahui dulu (POST /run), lalu hasil ditunggu dengan long-poll GET /status?wait= .
        self.assertRegex(out, r"dikirim: job cpu-[0-9a-f]{32} \(IN_QUEUE\); runsync: menunggu hasil maks\. 300 s")
        self.assertIn("SELESAI ->", out)
        meta = self.load_meta(out_file.with_name("segmen.meta.json"), VOICES)
        self.assert_mp3(out_file, meta)

    def test_detach_then_printed_fetch_command_and_jobs(self):
        app = self.start_server()
        out_dir = self.tmp / "nanti"
        # TTS_TARGET_LUFS=off (bagian A .env.example) dikirim sebagai opsi job -> tanpa loudnorm (uji lebih cepat).
        with mock.patch.dict(os.environ, {"TTS_TARGET_LUFS": "off"}):
            code, out, err = self.client(str(NASKAH), str(SEGMENTS), "--detach", "--out-dir", str(out_dir))
        self.assertEqual(code, 0, err + out)
        ids = JOB_ID_RE.findall(out)
        self.assertEqual(len(ids), 2, out)
        self.assertIn("2 job dikirim tanpa menunggu (--detach)", out)
        self.assertFalse(out_dir.exists() and any(out_dir.iterdir()), "--detach tidak boleh menunggu/menyimpan")

        argv = self.fetch_argv(out)
        self.assertEqual(argv[1:3], ids)
        self.assertIn("--out-dir", argv)
        # Perintah yang dicetak dijalankan apa adanya (tanpa 'python client_local.py').
        code, out2, err2 = self.client(*argv)
        self.assertEqual(code, 0, err2 + out2)
        # --fetch menamai file dari output_name job (README 6.5): naskah -> nama file, JSON -> output_name-nya.
        self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ["contoh-segmen.mp3", "naskah_contoh.mp3"])
        self.assert_mp3(out_dir / "naskah_contoh.mp3")
        self.assert_mp3(out_dir / "contoh-segmen.mp3")
        for job_id in ids:
            self.assertIn(f"[{job_id[:12]}] SELESAI ->", out2)
            self.assertEqual(app.manager.get_record(job_id)["output"]["loudness"]["mode"], "peak")

        code, table, err3 = self.client("--jobs")
        self.assertEqual(code, 0, err3)
        header = table.splitlines()[0].split()
        self.assertEqual(header, ["ID", "STATUS", "NAMA", "DIBUAT", "SELESAI", "AUDIO", "PROSES"])
        for job_id, name in zip(ids, ("naskah_contoh", "contoh-segmen")):
            row = next(line for line in table.splitlines() if line.startswith(job_id))
            self.assertIn("COMPLETED", row)
            self.assertIn(name, row)

        code, raw, err4 = self.client("--jobs", "1", "-v")
        self.assertEqual(code, 0, err4)
        listing = json.loads(raw)
        self.assertEqual((listing["count"], listing["limit"]), (1, 1))
        self.assertEqual(listing["jobs"][0]["id"], ids[1])  # terbaru dulu
        self.assertEqual(listing["jobs"][0]["status"], "COMPLETED")

    def test_info_actions_and_server_health(self):
        app = self.start_server()
        # README "Referensi API server": semua route juga ada di bawah /v2/<id>/ (kode untuk endpoint RunPod cukup
        # ganti base URL).
        with mock.patch.dict(os.environ, {"TTS_SERVER_URL": f"{app.url}/v2/vps-01"}):
            code, out, err = self.client("--action", "list_voices")
        self.assertEqual(code, 0, err + out)
        voices = self.json_after(out, "[list_voices] SELESAI:")
        self.assertEqual(sorted(voice["name"] for voice in voices["voices"]), sorted(VOICES))

        code, out, err = self.client("--action", "warmup")
        self.assertEqual(code, 0, err + out)
        warm = self.json_after(out, "[warmup] SELESAI:")
        self.assertEqual(warm["status"], "warm")
        self.assertEqual(warm["engine"]["engine"], "fake")
        self.assertEqual(sorted(warm["voices"]), sorted(VOICES))

        code, out, err = self.client("--server-health")
        self.assertEqual(code, 0, err)
        health = json.loads(out)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["engine"]["state"], "ready")
        self.assertEqual(health["jobs"]["completed"], 2)  # list_voices + warmup tercatat sebagai job

    def test_wrong_or_missing_api_key_exits_cleanly(self):
        app = self.start_server()
        out_dir = self.tmp / "ditolak"
        for key in ("kunci-yang-salah-0123456789abcdef", ""):
            with self.subTest(key=key or "(kosong)"), mock.patch.dict(os.environ, {"TTS_API_KEY": key}):
                started = time.monotonic()
                code, out, err = self.client(str(NASKAH), "--out-dir", str(out_dir))
                self.assertEqual(code, 1, out + err)
                self.assertIn("HTTP 401", err)
                self.assertIn("Periksa TTS_API_KEY", err)
                self.assertIn("Selesai dengan kegagalan: naskah_contoh", err)
                self.assertNotIn("Traceback", err)
                self.assertFalse(out_dir.exists(), "tidak boleh ada file output")

                code, out, err = self.client("--jobs")
                self.assertEqual(code, 1, out + err)
                self.assertIn("ERROR: HTTP 401", err)
                self.assertNotIn("Traceback", err)
                self.assertLess(time.monotonic() - started, 10.0, "401 tidak boleh dicoba ulang dengan backoff")
        jobs = app.manager.health()["jobs"]
        self.assertEqual(sum(jobs.values()), 0, jobs)


@unittest.skipUnless(os.name == "posix", "butuh sinyal POSIX (SIGTERM)")
class ServerProcessRestartTest(IntegrationBase):
    """server.py sebagai proses (seperti service systemd) + client_local.py: --detach, restart, --fetch."""

    def write_setup_env(self) -> tuple[Path, str]:
        """.env seperti buatan setup_vps.sh: salinan .env.example dengan TTS_API_KEY acak."""
        template = (CPU_DIR / ".env.example").read_text(encoding="utf-8")
        self.assertRegex(template, r"(?m)^TTS_API_KEY=")  # baris yang diganti setup_vps.sh (sed)
        key = secrets.token_hex(32)
        env_file = self.tmp / ".env"
        env_file.write_text(re.sub(r"(?m)^TTS_API_KEY=.*$", f"TTS_API_KEY={key}", template), encoding="utf-8")
        return env_file, key

    def spawn_server(self, env_file: Path, env: dict, log_path: Path):
        """``python server.py --port 0 --env-file .env``; return (proses, URL dari baris log 'siap di ...')."""
        with open(log_path, "wb") as log:
            proc = subprocess.Popen(
                [sys.executable, str(CPU_DIR / "server.py"), "--port", "0", "--env-file", str(env_file)],
                cwd=str(self.tmp), env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            )
        self.addCleanup(self.kill_process, proc)
        deadline = time.monotonic() + 30.0
        while True:
            text = log_path.read_text(encoding="utf-8", errors="replace")
            match = READY_RE.search(text)
            if match:
                return proc, match.group(1)
            if proc.poll() is not None:
                self.fail(f"server.py berhenti (exit {proc.returncode}) sebelum siap:\n{text}")
            if time.monotonic() > deadline:
                self.fail(f"timeout menunggu server.py siap:\n{text}")
            time.sleep(0.05)

    @staticmethod
    def kill_process(proc):
        if proc.poll() is None:
            proc.kill()
        proc.wait(10)

    def stop_process(self, proc) -> None:
        """SIGTERM = systemctl stop/restart: server berhenti dengan rapi (exit 0)."""
        proc.send_signal(signal.SIGTERM)
        self.assertEqual(proc.wait(timeout=30), 0)

    @contextlib.contextmanager
    def client_env(self, url: str):
        """TTS_SERVER_URL dari env asli (didahulukan atas .env); TTS_API_KEY HANYA dari .env yang sama."""
        with mock.patch.dict(os.environ, {"TTS_SERVER_URL": url}):
            os.environ.pop("TTS_API_KEY", None)
            yield

    def test_detach_survives_graceful_restart_then_fetch(self):
        data = self.tmp / "data"
        for name in VOICES:
            write_voice(data / "voices", name)
        env_file, key = self.write_setup_env()
        # Seperti README "Update, pengujian, uninstall" ("Uji rantai server + client tanpa model"): engine palsu &
        # DATA_DIR lewat env asli; host, port default, dan TTS_API_KEY dari .env.
        drop = set(BLANK_ENV) | {"TTS_API_KEY", "LOG_LEVEL"}
        env = {name: value for name, value in os.environ.items() if name not in drop}
        env.update(
            TTS_ENGINE="fake", DATA_DIR=str(data), FAKE_CHUNK_DELAY="0.2", MEMORY_CHECK="0", TARGET_LUFS="off",
            LOG_LEVEL="INFO", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
        )
        logs = (self.tmp / "server1.log", self.tmp / "server2.log")
        proc, url = self.spawn_server(env_file, env, logs[0])
        with self.assertRaises(client_local.ServerError) as refused:  # key dari .env dipakai server
            client_local.ServerClient(url, "", max_retries=1).health()
        self.assertEqual(refused.exception.status, 401)

        out_dir = self.tmp / "hasil"
        with self.client_env(url):
            code, out, err = self.client(str(NASKAH), str(SEGMENTS), "--detach", "--out-dir", str(out_dir), env_file=env_file)
        self.assertEqual(code, 0, err + out)
        ids = JOB_ID_RE.findall(out)
        self.assertEqual(len(ids), 2, out)

        probe = client_local.ServerClient(url, key, max_retries=1)
        self.wait_until(lambda: (probe.status(ids[0]).get("output") or {}).get("done", 0) >= 1, "job pertama berjalan")
        queued = probe.status(ids[1])
        self.assertEqual((queued["status"], queued["queuePosition"]), ("IN_QUEUE", 1))
        self.stop_process(proc)  # = sudo systemctl restart marclabs-tts saat job pertama berjalan

        proc2, url2 = self.spawn_server(env_file, env, logs[1])
        with self.client_env(url2):
            code, out2, err2 = self.client(*self.fetch_argv(out), env_file=env_file)
        # Job antre dilanjutkan setelah restart; job yang sedang berjalan dibatalkan (CANCELLED, bukan FAILED).
        self.assertEqual(code, 1, err2 + out2)
        self.assertIn(f"[{ids[1][:12]}] SELESAI -> {out_dir / 'contoh-segmen.mp3'}", out2)
        self.assert_mp3(out_dir / "contoh-segmen.mp3")
        self.assertRegex(err2, re.escape(f"[{ids[0][:12]}] CANCELLED: [cancelled] ") + r"Job dibatalkan karena server berhenti")
        self.assertIn(f"Selesai dengan kegagalan: {ids[0][:12]}", err2)
        self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ["contoh-segmen.mp3"])

        with self.client_env(url2):
            code, table, err3 = self.client("--jobs", env_file=env_file)
        self.assertEqual(code, 0, err3)
        rows = {line.split()[0]: line for line in table.splitlines()[1:] if line.strip()}
        self.assertIn("CANCELLED", rows[ids[0]])
        self.assertIn("COMPLETED", rows[ids[1]])
        self.stop_process(proc2)

        log_text = "".join(path.read_text(encoding="utf-8", errors="replace") for path in logs)
        self.assertIn("Sinyal SIGTERM diterima", log_text)
        self.assertIn(ids[0], log_text)
        for word in SCRIPT_WORDS:
            self.assertNotIn(word, log_text)
        self.assertNotIn("Traceback", log_text)

    def test_low_memory_env_reaches_server_process(self):
        # .env seperti buatan setup_vps.sh di VPS 6 GB (LOW_MEMORY=1): baris log start, /health, dan potongan
        # default 120 karakter untuk job tanpa opsi (engine palsu; kuantisasi int8 hanya untuk model asli).
        import script_parser

        data = self.tmp / "data"
        write_voice(data / "voices", "default")
        env_file, key = self.write_setup_env()
        template = env_file.read_text(encoding="utf-8")
        self.assertRegex(template, r"(?m)^# LOW_MEMORY=0$")  # baris yang diganti setup_vps.sh
        env_file.write_text(re.sub(r"(?m)^# LOW_MEMORY=0$", "LOW_MEMORY=1", template), encoding="utf-8")
        drop = set(BLANK_ENV) | {"TTS_API_KEY", "LOG_LEVEL"}
        env = {name: value for name, value in os.environ.items() if name not in drop}
        env.update(TTS_ENGINE="fake", DATA_DIR=str(data), FAKE_CHUNK_DELAY="0", MEMORY_CHECK="0", TARGET_LUFS="off",
                   LOG_LEVEL="INFO", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
        log_path = self.tmp / "server-hemat.log"
        proc, url = self.spawn_server(env_file, env, log_path)
        probe = client_local.ServerClient(url, key, max_retries=1)
        self.wait_until(lambda: probe.health()["status"] == "ok", "engine fake siap")
        self.assertIs(probe.health()["engine"]["info"]["low_memory"], True)

        text = " ".join(f"Ini kalimat pendek nomor {n} untuk diuji." for n in range(1, 10))

        def chunk_count(max_chars: int) -> int:
            config = script_parser.ParserConfig(max_chars_per_chunk=max_chars)
            return script_parser.parse_tagged_script(text, config).chunk_count

        self.assertNotEqual(chunk_count(120), chunk_count(200))
        job_id = probe.run({"input": {"script": text, "output_name": "hemat"}})["id"]
        self.wait_until(lambda: probe.status(job_id)["status"] in ("COMPLETED", "FAILED"), "job selesai", timeout=60)
        status = probe.status(job_id)
        self.assertEqual(status["status"], "COMPLETED", status)
        output = status["output"]
        self.assertEqual(output["stats"]["chunks"], chunk_count(120), "potongan default 120 karakter")
        self.assertIs(output["engine"]["low_memory"], True)
        self.stop_process(proc)
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        self.assertIn("Mode hemat RAM aktif (LOW_MEMORY=1)", log_text)
        self.assertIn("120 karakter", log_text)
        self.assertNotIn("Traceback", log_text)


class TtsCliExamplesTest(IntegrationBase):
    """tts_cli.py langsung (tanpa HTTP) pada contoh yang sama."""

    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(pipeline, "setup_logging")  # jangan ubah konfigurasi logging global
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(setattr, tts_engine, "STORAGE", tts_engine.STORAGE)  # tts_cli memanggil reload_storage()
        pipeline.reset_engine()
        self.addCleanup(pipeline.reset_engine)

    def test_examples_to_mp3_with_rtf_line(self):
        out_dir = self.tmp / "cli"
        # tts_cli juga membaca default audio TTS_* bagian A .env.example (README / .env.example).
        with mock.patch.dict(os.environ, {"TTS_TARGET_LUFS": "off"}):
            code, out, err = self.run_main(
                tts_cli.main, str(NASKAH), str(SEGMENTS), "--out-dir", str(out_dir), "--save-meta"
            )
        self.assertEqual(code, 0, err + out)
        self.assertEqual(out.count("Model siap"), 1, out)  # model dimuat sekali untuk semua file
        self.assertIn(f"[1/2] naskah_contoh.txt -> {out_dir / 'naskah_contoh.mp3'}", out)
        self.assertIn(f"[2/2] segments_contoh.json -> {out_dir / 'segments_contoh.mp3'}", out)
        self.assertRegex(out, r"chunk \d+/\d+ \(\d+%\) \| berjalan \S+ \| sisa ~")
        self.assertIn("Total: 2/2 file berhasil", out)
        self.assertNotIn("Traceback", err)

        rtf_lines = RTF_LINE_RE.findall(out)
        self.assertEqual(len(rtf_lines), 2, out)
        for (audio, wall, rtf, _peak), stem in zip(rtf_lines, ("naskah_contoh", "segments_contoh")):
            meta = self.load_meta(out_dir / f"{stem}.meta.json", NASKAH_VOICES)
            self.assertEqual(meta["loudness"]["mode"], "peak")
            seconds = self.assert_mp3(out_dir / f"{stem}.mp3", meta)
            self.assertAlmostEqual(float(audio), meta["duration_sec"], delta=0.06)
            self.assertAlmostEqual(float(audio), seconds, delta=0.15)
            # RTF = waktu proses / durasi audio (angka yang dicetak dibulatkan).
            self.assertAlmostEqual(float(rtf), float(wall) / float(audio), delta=0.02 + 0.06 / float(audio))
        self.assertEqual(
            sorted(p.name for p in out_dir.iterdir()),
            ["naskah_contoh.meta.json", "naskah_contoh.mp3", "segments_contoh.meta.json", "segments_contoh.mp3"],
        )

    def test_cli_and_server_render_the_same_audio(self):
        app = self.start_server()
        server_dir, cli_dir = self.tmp / "server", self.tmp / "cli"
        with mock.patch.dict(os.environ, {"TTS_TARGET_LUFS": "off"}):  # opsi yang sama untuk client & CLI
            code, out, err = self.client(str(SEGMENTS), "--out-dir", str(server_dir), "--save-meta")
            self.assertEqual(code, 0, err + out)
            self.stop_server(app)
            pipeline.reset_engine()  # CLI memuat engine-nya sendiri, seperti proses terpisah
            code, out, err = self.run_main(tts_cli.main, str(SEGMENTS), "--out-dir", str(cli_dir), "--save-meta")
        self.assertEqual(code, 0, err + out)
        via_server = self.load_meta(server_dir / "segments_contoh.meta.json", VOICES)
        via_cli = self.load_meta(cli_dir / "segments_contoh.meta.json", VOICES)
        for key in ("duration_sec", "size_bytes", "bitrate", "sample_rate", "loudness"):
            self.assertEqual(via_server[key], via_cli[key], key)
        untimed = [[{k: v for k, v in seg.items() if k != "gen_sec"} for seg in meta["segments"]]
                   for meta in (via_server, via_cli)]
        self.assertEqual(untimed[0], untimed[1])  # timeline sama (kecuali waktu generate per segmen)
        for key in ("segments", "chunks", "characters", "voices_used"):
            self.assertEqual(via_server["stats"][key], via_cli["stats"][key], key)
        self.assertEqual(
            (server_dir / "segments_contoh.mp3").read_bytes(), (cli_dir / "segments_contoh.mp3").read_bytes()
        )

    def test_list_voices_action_does_not_load_model(self):
        # voices/README.md bagian 4: "tts_cli.py --action list_voices (tanpa memuat model)".
        code, out, err = self.run_main(tts_cli.main, "--action", "list_voices")
        self.assertEqual(code, 0, err + out)
        listing = self.json_after(out, "[list_voices]")
        self.assertEqual(sorted(voice["name"] for voice in listing["voices"]), sorted(VOICES))
        self.assertEqual(pipeline.engine_state()["state"], "not_loaded")
        self.assertNotIn("Memuat", out)


if __name__ == "__main__":
    unittest.main()
