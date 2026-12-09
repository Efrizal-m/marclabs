"""Uji server.py versi CPU (HTTP job server) dengan FakeEngine.

Mencakup: run/status/runsync, antrean FIFO + queuePosition, cancel, aksi info yang tidak ikut antre, auth
Bearer, penolakan host non-loopback, persistensi + pemulihan saat restart, TTL, error HTTP, alias /v2,
/jobs, /health, dan SIGTERM (subprocess). Tanpa model/torch/jaringan luar; butuh numpy, soundfile, ffmpeg.
Server selalu diikat ke 127.0.0.1 port 0 dan dihentikan di akhir setiap test.
"""

from __future__ import annotations

import base64
import codecs
import datetime
import json
import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

CPU_DIR = Path(__file__).resolve().parents[1]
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
SHORT = "Halo semua, ini uji server."
FAST = {"target_lufs": None}  # tanpa loudnorm 2-pass agar uji cepat
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED"}
SECRET_WORD = "Kalimat rahasia nomor"
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

server = pipeline = tts_engine = None  # di-import di setUpModule
_STATE: dict = {}


def multi(count: int, word: str = "Kalimat nomor") -> str:
    """Naskah ``count`` chunk (satu kalimat per segmen, dipisah tag jeda)."""
    return " [jeda 0.1s] ".join(f"{word} {index}." for index in range(1, count + 1))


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
    global server, pipeline, tts_engine
    if not (HAVE_DEPS and FFMPEG):
        return
    data = Path(tempfile.mkdtemp(prefix="tts-server-data-"))
    write_voice(data / "voices", "default")
    write_voice(data / "voices", "santai")
    blank = (
        "VOICES_DIR", "LEXICON_PATH", "FAKE_CHUNK_DELAY", "FAKE_FAIL_ON", "FAKE_SAMPLE_RATE", "MAX_OUTPUT_MB",
        "MAX_SCRIPT_CHARS", "TTS_DEFAULT_EMOTION", "MP3_BITRATE", "TARGET_LUFS", "CROSSFADE_MS",
        "MAX_CHARS_PER_CHUNK", "QUALITY_RETRIES", "VOXCPM_TIMESTEPS", "VOXCPM_CFG", "VOXCPM_CLONE_MODE",
        "TTS_API_KEY", "TTS_HOST", "TTS_PORT", "MAX_QUEUE", "RESULT_TTL_HOURS", "MAX_REQUEST_MB",
        "LOW_MEMORY", "LOW_MEMORY_SCOPE", "VOXCPM_MAX_LENGTH",
    )
    env = mock.patch.dict(os.environ, {"TTS_ENGINE": "fake", "DATA_DIR": str(data), **dict.fromkeys(blank, "")})
    env.start()
    import pipeline as pipeline_module
    import server as server_module
    import tts_engine as engine_module

    server, pipeline, tts_engine = server_module, pipeline_module, engine_module
    tts_logger = logging.getLogger("tts")
    _STATE.update(
        data=data, env=env, storage=tts_engine.STORAGE, log_level=tts_logger.level,
    )
    tts_logger.setLevel(logging.CRITICAL)
    tts_engine.STORAGE = tts_engine.configure_storage()


def tearDownModule():
    if not _STATE:
        return
    pipeline.reset_engine()
    tts_engine.STORAGE = _STATE["storage"]
    logging.getLogger("tts").setLevel(_STATE["log_level"])
    _STATE["env"].stop()
    shutil.rmtree(_STATE["data"], ignore_errors=True)
    _STATE.clear()


class Http:
    """Client HTTP kecil (tanpa proxy). Return (kode, JSON atau bytes, header)."""

    def __init__(self, base: str, api_key: str | None = None) -> None:
        self.base = base.rstrip("/")
        self.api_key = api_key

    def request(self, method, path, payload=None, *, data=None, headers=None, timeout=30.0):
        body = json.dumps(payload).encode("utf-8") if payload is not None else data
        all_headers = {"Accept": "application/json"}
        if body is not None:
            all_headers["Content-Type"] = "application/json"
        if self.api_key:
            all_headers["Authorization"] = f"Bearer {self.api_key}"
        all_headers.update(headers or {})
        request = urllib.request.Request(self.base + path, data=body, headers=all_headers, method=method)
        try:
            with _OPENER.open(request, timeout=timeout) as response:
                code, response_headers, raw = response.status, response.headers, response.read()
        except urllib.error.HTTPError as exc:
            try:
                code, response_headers, raw = exc.code, exc.headers, exc.read()
            finally:
                exc.close()
        if raw and (response_headers.get("Content-Type") or "").startswith("application/json"):
            return code, json.loads(raw.decode("utf-8")), response_headers
        return code, raw, response_headers

    def get(self, path, **kwargs):
        return self.request("GET", path, **kwargs)

    def post(self, path, payload=None, **kwargs):
        return self.request("POST", path, payload, **kwargs)


@unittest.skipUnless(HAVE_DEPS and FFMPEG, "numpy/soundfile/ffmpeg tidak tersedia")
class ServerTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="tts-server-case-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    # -- helper ----------------------------------------------------------

    def start_server(self, *, chunk_delay=0.0, jobs_dir=None, wait_ready=True, **config):
        os.environ["FAKE_CHUNK_DELAY"] = str(chunk_delay) if chunk_delay else ""
        pipeline.reset_engine()
        cfg = server.ServerConfig(host="127.0.0.1", port=0, **config)
        app = server.ServerApp(cfg, jobs_dir=jobs_dir if jobs_dir is not None else self.tmp / "jobs")
        app.start(poll_interval=0.05)
        self.addCleanup(self.stop_app, app)
        if wait_ready:
            self.wait_until(lambda: pipeline.engine_state()["state"] == "ready", message="engine siap")
        return app, Http(app.url, cfg.api_key)

    @staticmethod
    def stop_app(app):
        app.stop(timeout=15)
        worker = app.manager._worker
        if worker is not None:
            worker.join(15)

    def wait_until(self, predicate, timeout=10.0, message="kondisi"):
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() > deadline:
                self.fail(f"timeout menunggu {message}")
            time.sleep(0.01)

    def submit(self, http, job_input, path="/run"):
        code, body, _ = http.post(path, {"input": job_input})
        self.assertEqual(code, 200, body)
        return body["id"]

    def status(self, http, job_id, audio=False, prefix=""):
        code, body, _ = http.get(f"{prefix}/status/{job_id}" + ("" if audio else "?audio=0"))
        self.assertEqual(code, 200, body)
        return body

    def wait_status(self, http, job_id, statuses, timeout=20.0, prefix=""):
        deadline = time.monotonic() + timeout
        while True:
            body = self.status(http, job_id, prefix=prefix)
            if body["status"] in statuses:
                return body
            if time.monotonic() > deadline:
                self.fail(f"job {job_id} tidak mencapai {sorted(statuses)}: {body}")
            time.sleep(0.02)

    def wait_progress(self, http, job_id, min_done=1, timeout=15.0):
        deadline = time.monotonic() + timeout
        while True:
            body = self.status(http, job_id)
            if body["status"] == "IN_PROGRESS" and body["output"]["done"] >= min_done:
                return body
            if body["status"] in TERMINAL or time.monotonic() > deadline:
                self.fail(f"job {job_id} tidak sedang diproses dengan >= {min_done} chunk: {body}")
            time.sleep(0.01)

    @staticmethod
    def read_record(jobs_dir, job_id):
        return json.loads((Path(jobs_dir) / f"{job_id}.json").read_text(encoding="utf-8"))


class ServerJobFlowTest(ServerTestBase):
    def test_run_status_completed_with_valid_mp3_base64(self):
        app, http = self.start_server()
        code, body, _ = http.post("/run", {"input": {"script": SHORT, "output_name": "uji 01!"}})
        self.assertEqual(code, 200, body)
        self.assertEqual(body["status"], "IN_QUEUE")
        self.assertRegex(body["id"], r"^cpu-[0-9a-f]{32}$")
        job_id = body["id"]
        self.assertEqual(self.wait_status(http, job_id, TERMINAL)["status"], "COMPLETED")

        final = self.status(http, job_id, audio=True)
        self.assertEqual(set(final), {"id", "status", "delayTime", "executionTime", "output"})
        self.assertGreaterEqual(final["delayTime"], 0)
        self.assertGreater(final["executionTime"], 0)
        output = final["output"]
        self.assertEqual(output["status"], "success")
        self.assertEqual(output["output_name"], "uji-01")
        self.assertEqual(list(output)[-1], "audio_base64")
        mp3 = base64.b64decode(output["audio_base64"])
        self.assertEqual(len(mp3), output["size_bytes"])
        self.assertTrue(mp3[:3] == b"ID3" or mp3[0] == 0xFF)
        self.assertAlmostEqual(decode_mp3(mp3).shape[0] / SR, output["duration_sec"], delta=0.15)
        self.assertEqual(output["engine"]["engine"], "fake")

        record = self.read_record(app.manager.jobs_dir, job_id)
        self.assertEqual(record["status"], "COMPLETED")
        self.assertNotIn("input", record)
        self.assertNotIn("audio_base64", record["output"])
        self.assertEqual((app.manager.jobs_dir / f"{job_id}.mp3").read_bytes(), mp3)

    def test_audio_0_and_result_download(self):
        app, http = self.start_server()
        job_id = self.submit(http, {"script": SHORT, "output_name": "hasil-uji", "options": FAST})
        body = self.wait_status(http, job_id, TERMINAL)
        self.assertEqual(body["status"], "COMPLETED", body)
        self.assertEqual(body["output"]["audio_url"], f"/result/{job_id}.mp3")
        self.assertNotIn("audio_base64", body["output"])

        code, data, headers = http.get(f"/result/{job_id}.mp3")
        self.assertEqual(code, 200)
        self.assertEqual(headers["Content-Type"], "audio/mpeg")
        self.assertEqual(int(headers["Content-Length"]), len(data))
        self.assertIn('filename="hasil-uji.mp3"', headers["Content-Disposition"])
        full = self.status(http, job_id, audio=True)
        self.assertEqual(data, base64.b64decode(full["output"]["audio_base64"]))
        direct = app.manager.status_payload(job_id)
        self.assertEqual(base64.b64decode(direct["output"]["audio_base64"]), data)
        code, head_body, headers = http.request("HEAD", f"/result/{job_id}.mp3")
        self.assertEqual((code, head_body, int(headers["Content-Length"])), (200, b"", len(data)))
        code, head_body, headers = http.request("HEAD", f"/status/{job_id}")
        streamed_len = len(json.dumps(full).encode("ascii"))
        self.assertEqual((code, int(headers["Content-Length"])), (200, streamed_len))

        code, body, _ = http.get("/result/cpu-tidak-ada.mp3")
        self.assertEqual((code, body["error_type"]), (404, "not_found"))
        info_id = self.submit(http, {"action": "health"})
        code, body, _ = http.get(f"/result/{info_id}.mp3")
        self.assertEqual((code, body["error_type"]), (409, "not_completed"))
        self.assertEqual(http.get("/result/bad!id.mp3")[0], 400)
        self.assertEqual(http.get(f"/result/{job_id}")[0], 404)

        (app.manager.jobs_dir / f"{job_id}.mp3").unlink()
        self.assertEqual(http.get(f"/result/{job_id}.mp3")[0], 404)
        missing = self.status(http, job_id, audio=True)
        self.assertEqual(missing["status"], "COMPLETED")
        self.assertEqual(missing["output"]["error_type"], "internal_error")
        self.assertNotIn("audio_base64", missing["output"])

    def test_queue_fifo_order_and_queue_position(self):
        app, http = self.start_server(chunk_delay=0.12)
        ids = [self.submit(http, {"script": multi(count), "options": FAST}) for count in (8, 2, 2)]
        first = self.wait_progress(http, ids[0], 1)
        progress = first["output"]
        self.assertEqual(set(progress), {"stage", "done", "total", "elapsed_sec", "eta_sec"})
        self.assertEqual(progress["total"], 8)
        self.assertGreaterEqual(progress["elapsed_sec"], 0.0)
        if progress["stage"] == "tts":
            self.assertIsNotNone(progress["eta_sec"])
            self.assertGreaterEqual(progress["eta_sec"], 0.0)
        second, third = self.status(http, ids[1]), self.status(http, ids[2])
        self.assertEqual((second["status"], second["queuePosition"]), ("IN_QUEUE", 1))
        self.assertEqual((third["status"], third["queuePosition"]), ("IN_QUEUE", 2))
        self.assertEqual(second["engine_state"], "ready")
        self.assertEqual(second["executionTime"], 0)
        self.assertNotIn("output", second)

        for job_id in ids:
            self.assertEqual(self.wait_status(http, job_id, TERMINAL)["status"], "COMPLETED")
        records = [app.manager.get_record(job_id) for job_id in ids]
        started = [rec["started_ts"] for rec in records]
        self.assertEqual(started, sorted(started))
        self.assertLessEqual(records[0]["finished_ts"], records[1]["started_ts"])
        self.assertLessEqual(records[1]["finished_ts"], records[2]["started_ts"])
        code, listing, _ = http.get("/jobs?limit=2")
        self.assertEqual([job["id"] for job in listing["jobs"]], [ids[2], ids[1]])

    def test_cancel_queued_and_running(self):
        app, http = self.start_server(chunk_delay=0.15)
        jobs_dir = app.manager.jobs_dir
        running = self.submit(http, {"script": multi(8), "options": FAST})
        queued = self.submit(http, {"script": SHORT, "options": FAST})
        self.wait_progress(http, running, 1)

        code, body, _ = http.post(f"/cancel/{queued}")
        self.assertEqual((code, body), (200, {"id": queued, "status": "CANCELLED"}))
        state = self.status(http, queued)
        self.assertEqual((state["status"], state["error_type"], state["executionTime"]), ("CANCELLED", "cancelled", 0))
        self.assertTrue(state["error"])
        record = self.read_record(jobs_dir, queued)
        self.assertEqual(record["status"], "CANCELLED")
        self.assertNotIn("input", record)

        code, body, _ = http.post(f"/cancel/{running}")
        self.assertEqual((code, body), (200, {"id": running, "status": "CANCELLED"}))
        self.assertEqual(self.status(http, running)["status"], "CANCELLED")
        self.wait_until(
            lambda: app.manager.worker_state == "idle" and "chunk)" in app.manager.get_record(running)["error"],
            message="worker berhenti di batas chunk",
        )
        stopped = re.search(r"berhenti setelah (\d+)/8 chunk", app.manager.get_record(running)["error"])
        self.assertIsNotNone(stopped)
        self.assertLess(int(stopped.group(1)), 8)
        self.assertFalse((jobs_dir / f"{running}.mp3").exists())
        self.assertEqual(self.read_record(jobs_dir, running)["status"], "CANCELLED")
        self.assertIsNone(app.manager.get_record(queued)["started_ts"])

        later = self.submit(http, {"script": SHORT, "options": FAST})
        self.assertEqual(self.wait_status(http, later, TERMINAL)["status"], "COMPLETED")
        self.assertEqual(http.post(f"/cancel/{later}")[1], {"id": later, "status": "COMPLETED"})
        self.assertEqual(http.post("/cancel/cpu-tidak-ada")[0], 404)
        self.assertEqual(http.post("/cancel/bad.id")[0], 400)

    def test_runsync_waits_and_returns_status_payload(self):
        app, http = self.start_server()
        code, body, _ = http.post("/runsync?wait=30000", {"input": {"script": SHORT, "options": FAST}})
        self.assertEqual(code, 200, body)
        self.assertEqual(body["status"], "COMPLETED", body)
        self.assertRegex(body["id"], r"^cpu-")
        mp3 = base64.b64decode(body["output"]["audio_base64"])
        self.assertEqual(len(mp3), body["output"]["size_bytes"])

        code, body, _ = http.post("/runsync?wait=30000&audio=0", {"input": {"script": SHORT, "options": FAST}})
        self.assertEqual(body["output"]["audio_url"], f"/result/{body['id']}.mp3")
        code, body, _ = http.post("/runsync?wait=30000", {"input": {"action": "list_voices"}})
        self.assertEqual(body["status"], "COMPLETED")
        self.assertTrue({"default", "santai"} <= {voice["name"] for voice in body["output"]["voices"]})
        code, body, _ = http.post("/runsync", {"input": {"script": " "}})
        self.assertEqual((code, body["error_type"]), (400, "invalid_input"))

    def test_info_actions_not_queued_behind_running_tts(self):
        app, http = self.start_server(chunk_delay=0.2)
        started = time.monotonic()
        code, body, _ = http.post("/runsync?wait=150", {"input": {"script": multi(15), "options": FAST}})
        self.assertLess(time.monotonic() - started, 3.0)
        self.assertEqual(code, 200)
        self.assertIn(body["status"], ("IN_QUEUE", "IN_PROGRESS"))
        long_id = body["id"]
        self.wait_progress(http, long_id, 1)

        for action in ("health", "list_voices", "warmup"):
            started = time.monotonic()
            code, body, _ = http.post("/run", {"input": {"action": action}})
            self.assertLess(time.monotonic() - started, 2.0, action)
            self.assertEqual((code, body["status"]), (200, "COMPLETED"), body)
            output = self.status(http, body["id"])["output"]
            if action == "health":
                self.assertEqual((output["status"], output["engine"]["engine"]), ("ok", "fake"))
            elif action == "list_voices":
                self.assertTrue({"default", "santai"} <= {voice["name"] for voice in output["voices"]})
            else:
                self.assertEqual(output["status"], "warm")
            self.assertEqual(self.read_record(app.manager.jobs_dir, body["id"])["status"], "COMPLETED")

        code, health, _ = http.get("/health")
        self.assertEqual(health["status"], "ok")
        self.assertEqual((health["jobs"]["inProgress"], health["workers"]["running"]), (1, 1))
        self.assertEqual(self.status(http, long_id)["status"], "IN_PROGRESS")
        http.post(f"/cancel/{long_id}")

    def test_warmup_waits_for_engine_loading_in_helper_thread(self):
        entered, release = threading.Event(), threading.Event()
        real_create = tts_engine.create_engine_from_env

        def slow_create():
            entered.set()
            release.wait(15)
            return real_create()

        with mock.patch.object(tts_engine, "create_engine_from_env", side_effect=slow_create):
            try:
                app, http = self.start_server(wait_ready=False)
                self.assertTrue(entered.wait(10))
                code, health, _ = http.get("/health")
                self.assertEqual((health["status"], health["engine"]["state"]), ("loading", "loading"))
                self.assertEqual(health["workers"], {"idle": 0, "running": 0, "initializing": 1})

                code, warm, _ = http.post("/run", {"input": {"action": "warmup"}})
                self.assertEqual((code, warm["status"]), (200, "IN_PROGRESS"))
                waiting = self.status(http, warm["id"])
                self.assertEqual((waiting["status"], waiting["output"]["stage"]), ("IN_PROGRESS", "loading"))
                code, info, _ = http.post("/run", {"input": {"action": "health"}})
                self.assertEqual(info["status"], "COMPLETED")
                self.assertEqual(self.status(http, info["id"])["output"]["status"], "loading")
                code, voices, _ = http.post("/run", {"input": {"action": "list_voices"}})
                self.assertEqual(voices["status"], "COMPLETED")
                tts_id = self.submit(http, {"script": SHORT, "options": FAST})
                queued = self.status(http, tts_id)
                self.assertEqual(
                    (queued["status"], queued["queuePosition"], queued["engine_state"]), ("IN_QUEUE", 1, "loading")
                )
            finally:
                release.set()
        done = self.wait_status(http, warm["id"], TERMINAL)
        self.assertEqual((done["status"], done["output"]["status"]), ("COMPLETED", "warm"))
        self.assertEqual(self.wait_status(http, tts_id, TERMINAL)["status"], "COMPLETED")

    def test_queue_full_returns_429(self):
        app, http = self.start_server(max_queue=1, chunk_delay=0.15)
        running = self.submit(http, {"script": multi(10), "options": FAST})
        self.wait_status(http, running, {"IN_PROGRESS"})
        queued = self.submit(http, {"script": SHORT, "options": FAST})
        code, body, headers = http.post("/run", {"input": {"script": SHORT}})
        self.assertEqual((code, body["error_type"], headers["Retry-After"]), (429, "queue_full", "60"))
        code, body, _ = http.post("/run", {"input": {"action": "health"}})
        self.assertEqual((code, body["status"]), (200, "COMPLETED"))
        http.post(f"/cancel/{queued}")
        http.post(f"/cancel/{running}")

    def test_jobs_listing_and_health_counts(self):
        with mock.patch.dict(os.environ, {"FAKE_FAIL_ON": "GAGALKAN"}):
            app, http = self.start_server(chunk_delay=0.1)
        ok_id = self.submit(http, {"script": SHORT, "output_name": "oke", "options": FAST})
        fail_id = self.submit(http, {"script": "Kalimat ini GAGALKAN sekarang.", "options": FAST})
        cancel_id = self.submit(http, {"script": SHORT, "options": FAST})
        self.assertEqual(http.post(f"/cancel/{cancel_id}")[1]["status"], "CANCELLED")
        info_id = self.submit(http, {"action": "health"})
        self.assertEqual(self.wait_status(http, ok_id, TERMINAL)["status"], "COMPLETED")
        failed = self.wait_status(http, fail_id, TERMINAL)
        self.assertEqual((failed["status"], failed["error_type"]), ("FAILED", "internal_error"))
        self.assertTrue(failed["error"])
        self.wait_until(lambda: app.manager.worker_state == "idle", message="worker idle")

        code, health, _ = http.get("/health")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["engine"]["state"], "ready")
        self.assertEqual(health["engine"]["info"]["engine"], "fake")
        self.assertEqual(
            health["jobs"], {"inQueue": 0, "inProgress": 0, "completed": 2, "failed": 1, "cancelled": 1}
        )
        self.assertEqual(health["workers"], {"idle": 1, "running": 0, "initializing": 0})

        code, listing, _ = http.get("/jobs")
        self.assertEqual(listing["count"], 4)
        self.assertEqual([job["id"] for job in listing["jobs"]], [info_id, cancel_id, fail_id, ok_id])
        item = listing["jobs"][-1]
        for key in ("id", "status", "output_name", "created_at", "finished_at", "duration_sec"):
            self.assertIn(key, item)
        self.assertEqual((item["status"], item["action"], item["output_name"]), ("COMPLETED", "tts", "oke"))
        self.assertGreater(item["duration_sec"], 0)
        self.assertGreater(item["size_bytes"], 0)
        datetime.datetime.fromisoformat(item["created_at"])
        datetime.datetime.fromisoformat(item["finished_at"])
        self.assertIsNone(listing["jobs"][1]["duration_sec"])
        self.assertEqual(listing["jobs"][1]["status"], "CANCELLED")
        self.assertEqual([job["id"] for job in http.get("/jobs?limit=2")[1]["jobs"]], [info_id, cancel_id])
        self.assertEqual(http.get("/jobs?limit=abc")[1]["count"], 4)


class ServerSecurityAndErrorsTest(ServerTestBase):
    def test_bearer_auth_401_vs_200(self):
        key = "kunci-rahasia-uji-1234567890"
        app, http = self.start_server(api_key=key)
        anon = Http(app.url)
        code, body, headers = anon.get("/health")
        self.assertEqual((code, body["error_type"]), (401, "unauthorized"))
        self.assertIn("Bearer", headers["WWW-Authenticate"])
        self.assertEqual(Http(app.url, "kunci-salah").get("/health")[0], 401)
        self.assertEqual(anon.get("/health", headers={"Authorization": key})[0], 401)
        self.assertEqual(http.get("/health")[0], 200)
        self.assertEqual(anon.get("/health", headers={"Authorization": f"bearer {key}"})[0], 200)

        code, body, _ = anon.post("/run", {"input": {"script": SHORT}})
        self.assertEqual((code, body["error_type"]), (401, "unauthorized"))
        self.assertEqual(app.manager.list_jobs(), [])
        self.assertEqual(anon.get("/tidak-ada")[0], 401)
        self.assertEqual(anon.get("/v2/endpoint-uji/health")[0], 401)
        self.assertEqual(http.get("/v2/endpoint-uji/health")[0], 200)
        code, body, _ = http.post("/run", {"input": {"script": SHORT, "options": FAST}})
        self.assertEqual((code, body["status"]), (200, "IN_QUEUE"))

    def test_non_loopback_host_requires_api_key(self):
        for host in ("127.0.0.1", "127.0.0.2", "localhost", "::1", "[::1]"):
            self.assertTrue(server.is_loopback_host(host), host)
        for host in ("0.0.0.0", "::", "192.168.1.10", "10.0.0.5", "example.com", ""):
            self.assertFalse(server.is_loopback_host(host), host)
        self.assertIsNone(server.bind_security_error("127.0.0.1", None))
        self.assertIsNone(server.bind_security_error("0.0.0.0", "kunci-rahasia"))
        self.assertIn("TTS_API_KEY", server.bind_security_error("0.0.0.0", None))

        env_file = self.tmp / "kosong.env"
        env_file.write_text("# kosong\n", encoding="utf-8")
        self.addCleanup(setattr, tts_engine, "STORAGE", tts_engine.STORAGE)
        with mock.patch.object(pipeline, "setup_logging"), \
                mock.patch.object(server, "ServerApp") as app_cls, \
                mock.patch.dict(os.environ, {"TTS_API_KEY": "", "TTS_HOST": "", "TTS_PORT": ""}):
            self.assertEqual(server.main(["--host", "0.0.0.0", "--port", "0", "--env-file", str(env_file)]), 2)
            os.environ["TTS_HOST"] = "192.168.1.10"
            self.assertEqual(server.main(["--port", "0", "--env-file", str(env_file)]), 2)
            self.assertEqual(server.main(["--env-file", str(self.tmp / "tidak-ada.env")]), 2)
            os.environ.update({"TTS_HOST": "127.0.0.1", "TTS_PORT": "bukan-port"})
            self.assertEqual(server.main(["--env-file", str(env_file)]), 2)
        app_cls.assert_not_called()

    def test_http_errors_404_405_413_and_bad_ids(self):
        app, http = self.start_server(max_request_bytes=2000)
        code, body, _ = http.get("/tidak-ada")
        self.assertEqual((code, body["error_type"]), (404, "not_found"))
        code, body, headers = http.get("/run")
        self.assertEqual((code, body["error_type"], headers["Allow"]), (405, "method_not_allowed", "POST"))
        code, body, headers = http.post("/health", {})
        self.assertEqual(code, 405)
        self.assertIn("GET", headers["Allow"])
        self.assertEqual(http.request("DELETE", "/status/cpu-abc")[0], 405)

        code, body, _ = http.post("/run", {"input": {"script": "a" * 5000}})
        self.assertEqual((code, body["error_type"]), (413, "payload_too_large"))
        for raw in (b"{bukan json", b"[1, 2]", b'{"input": {"script": "x", "options": {"seed": NaN}}}'):
            code, body, _ = http.post("/run", data=raw)
            self.assertEqual((code, body["error_type"]), (400, "invalid_input"), raw)
        for job_input in ({"script": "  "}, {"script": "Halo.", "options": {"tidak_ada": 1}}, None):
            code, body, _ = http.post("/run", {"input": job_input} if job_input is not None else {})
            self.assertEqual((code, body["error_type"]), (400, "invalid_input"), job_input)

        for bad in ("bad.id", "a" * 65, "..%2F..%2Fetc%2Fpasswd", "cpu-%00", "%2e%2e", "abc%0A"):
            code, body, _ = http.get(f"/status/{bad}")
            self.assertEqual((code, body["error_type"]), (400, "invalid_input"), bad)
        self.assertEqual(http.get("/status/cpu-tidak-ada")[0], 404)
        self.assertEqual(http.get("/v2/bad.id/health")[0], 404)
        self.assertEqual(http.get("/v2/abc")[0], 404)

        host, port = app.address
        with socket.create_connection((host, port), timeout=5) as sock:
            sock.sendall(
                b"POST /run HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                b"Content-Length: 999999\r\nExpect: 100-continue\r\n\r\n"
            )
            response = b""
            while True:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                response += chunk
        self.assertTrue(response.startswith(b"HTTP/1.1 413"), response[:120])
        self.assertEqual(app.manager.list_jobs(), [])

    def test_v2_endpoint_aliases(self):
        app, http = self.start_server()
        prefix = "/v2/endpoint-uji_1"
        code, body, _ = http.post(f"{prefix}/run", {"input": {"script": SHORT, "options": FAST}})
        self.assertEqual(code, 200, body)
        job_id = body["id"]
        self.assertEqual(self.wait_status(http, job_id, TERMINAL, prefix=prefix)["status"], "COMPLETED")
        code, data, headers = http.get(f"/v2/abc/result/{job_id}.mp3")
        self.assertEqual((code, headers["Content-Type"]), (200, "audio/mpeg"))
        code, body, _ = http.post("/v2/abc/runsync?wait=30000", {"input": {"action": "health"}})
        self.assertEqual((code, body["status"]), (200, "COMPLETED"))
        self.assertEqual(http.get("/v2/abc/health/")[1]["status"], "ok")
        self.assertEqual(http.get("/v2/abc/jobs?limit=5")[1]["count"], 2)
        self.assertEqual(http.post(f"/v2/abc/cancel/{job_id}")[1], {"id": job_id, "status": "COMPLETED"})


class ServerHardeningTest(ServerTestBase):
    def test_browser_requests_rejected_without_api_key(self):
        app, http = self.start_server()
        port = app.address[1]
        evil = {"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"}
        code, body, _ = http.get("/health", headers=evil)
        self.assertEqual((code, body["error_type"]), (403, "forbidden"))
        # CSRF: POST 'simple' dari halaman lain (text/plain, tanpa preflight) tidak boleh masuk antrean.
        raw = json.dumps({"input": {"script": SHORT}}).encode("utf-8")
        code, body, _ = http.request("POST", "/run", data=raw,
                                     headers={**evil, "Content-Type": "text/plain;charset=UTF-8"})
        self.assertEqual((code, body["error_type"]), (403, "forbidden"))
        self.assertEqual(http.get("/health", headers={"Origin": "null"})[0], 403)
        # DNS rebinding: Host berisi nama domain penyerang.
        rebinding = (f"rebind.evil.example:{port}", "evil.example", f"192.168.1.10:{port}",
                     f"127.0.0.1.evil.example:{port}")
        for host in rebinding:
            code, body, _ = http.get("/jobs", headers={"Host": host})
            self.assertEqual((code, body["error_type"]), (403, "forbidden"), host)
        self.assertEqual(app.manager.list_jobs(), [])
        for host in (f"127.0.0.1:{port}", f"localhost:{port}", "localhost", f"[::1]:{port}"):
            self.assertEqual(http.get("/health", headers={"Host": host})[0], 200, host)
        for origin in (f"http://127.0.0.1:{port}", f"http://localhost:{port}", "http://[::1]:3000"):
            self.assertEqual(http.get("/health", headers={"Origin": origin})[0], 200, origin)
        host, _ = app.address
        with socket.create_connection((host, port), timeout=5) as sock:  # Expect: ditolak sebelum body dikirim
            sock.sendall(
                b"POST /run HTTP/1.1\r\nHost: evil.example\r\nContent-Length: 10\r\nExpect: 100-continue\r\n\r\n"
            )
            self.assertTrue(sock.recv(65536).startswith(b"HTTP/1.1 403"))

        # Dengan TTS_API_KEY: Host lain boleh (reverse proxy meneruskan Host aslinya), key tetap wajib.
        key = "kunci-rahasia-uji-1234567890"
        keyed_app, keyed = self.start_server(api_key=key, jobs_dir=self.tmp / "jobs-key")
        self.assertEqual(keyed.get("/health", headers={"Host": "tts.domainanda.com"})[0], 200)
        self.assertEqual(Http(keyed_app.url).get("/health", headers={"Host": "tts.domainanda.com"})[0], 401)

    def test_unusable_input_rejected_at_submit(self):
        app, http = self.start_server()
        for raw in (b'{"input": {"segments": [{"text": "halo", "pause_after": 1e999}]}}',
                    b'{"input": {"segments": [{"text": "halo", "x": -1e999}]}}'):
            code, body, _ = http.post("/run", data=raw)
            self.assertEqual((code, body["error_type"]), (400, "invalid_input"), raw)
            self.assertNotIn(str(app.manager.jobs_dir), body["error"])
        with self.assertRaises(pipeline.InputError):  # API Python: nilai tak hingga tidak bisa disimpan -> 400
            app.manager.submit({"segments": [{"text": "halo", "x": float("inf")}]})
        cases = (
            ({"script": "Kalimat yang cukup panjang. " * 10}, "Naskah terlalu panjang"),
            ({"segments": [{"text": "Halo."}, {"emotion": "santai"}]}, "Segmen #2: field 'text' wajib diisi"),
            ({"script": "[santai] [jeda 1s] [B-roll: kota]"}, "Naskah kosong"),
        )
        with mock.patch.dict(os.environ, {"MAX_SCRIPT_CHARS": "100"}):
            for job_input, needle in cases:
                started = time.monotonic()
                code, body, _ = http.post("/run", {"input": job_input})
                self.assertEqual((code, body["error_type"]), (400, "invalid_input"), job_input)
                self.assertIn(needle, body["error"])
                self.assertLess(time.monotonic() - started, 5.0)
        self.assertEqual(app.manager.list_jobs(), [])
        job_id = self.submit(http, {"script": SHORT, "options": FAST})
        self.assertEqual(self.wait_status(http, job_id, TERMINAL)["status"], "COMPLETED")

    def test_status_long_poll_wait(self):
        app, http = self.start_server(chunk_delay=0.1)
        job_id = self.submit(http, {"script": multi(3), "options": FAST})
        code, body, _ = http.get(f"/status/{job_id}?audio=0&wait=20000")
        self.assertEqual((code, body["status"]), (200, "COMPLETED"), body)
        started = time.monotonic()
        self.assertEqual(http.get(f"/status/{job_id}?audio=0&wait=abc")[1]["status"], "COMPLETED")
        self.assertEqual(http.get("/status/cpu-tidak-ada?wait=5000")[0], 404)
        self.assertLess(time.monotonic() - started, 2.0)
        long_id = self.submit(http, {"script": multi(30), "options": FAST})
        started = time.monotonic()
        body = http.get(f"/status/{long_id}?audio=0&wait=300")[1]
        self.assertIn(body["status"], ("IN_QUEUE", "IN_PROGRESS"))
        self.assertGreaterEqual(time.monotonic() - started, 0.25)
        http.post(f"/cancel/{long_id}")

    @staticmethod
    def write_queued(jobs, *job_ids):
        jobs.mkdir(parents=True, exist_ok=True)
        now = time.time()
        for index, job_id in enumerate(job_ids):
            record = {
                "format": 1, "id": job_id, "status": "IN_QUEUE", "action": "tts", "output_name": job_id,
                "seq": index + 1, "created_ts": now - 60 + index, "started_ts": None, "finished_ts": None,
                "has_audio": False, "output": None, "error": None, "error_type": None,
                "input": {"script": SHORT, "options": FAST},
            }
            (jobs / f"{job_id}.json").write_text(json.dumps(record), encoding="utf-8")

    def test_load_failure_keeps_queue_and_warmup_retries(self):
        jobs = self.tmp / "jobs"
        self.write_queued(jobs, "cpu-antre-1", "cpu-antre-2")
        real_create = tts_engine.create_engine_from_env
        broken = [True]

        def create():
            if broken[0]:
                raise tts_engine.TTSEngineError("RAM + swap tidak cukup untuk memuat VoxCPM2 (uji).")
            return real_create()

        with mock.patch.object(tts_engine, "create_engine_from_env", side_effect=create), \
                mock.patch.object(server, "LOAD_RETRY_DELAYS_SEC", (30.0,)):
            app, http = self.start_server(jobs_dir=jobs, wait_ready=False)
            self.wait_until(lambda: app.manager.worker_state == "error", message="model gagal dimuat")
            health = http.get("/health")[1]
            self.assertEqual((health["status"], health["engine"]["state"]), ("error", "error"))
            self.assertGreater(health["load_retry_in_sec"], 20)
            code, body, headers = http.post("/run", {"input": {"script": SHORT, "options": FAST}})
            self.assertEqual((code, body["error_type"]), (503, "tts_engine_error"), body)
            self.assertIn("Model gagal dimuat: RAM + swap tidak cukup", body["error"])
            self.assertGreater(int(headers["Retry-After"]), 20)
            time.sleep(0.3)
            for job_id in ("cpu-antre-1", "cpu-antre-2"):  # antrean tidak disentuh: tetap IN_QUEUE + input
                state = self.status(http, job_id)
                self.assertEqual((state["status"], state["engine_state"]), ("IN_QUEUE", "error"))
                self.assertIn("RAM + swap", state["engine_error"])
                self.assertEqual(self.read_record(jobs, job_id)["input"], {"script": SHORT, "options": FAST})
            self.assertEqual(len(app.manager.list_jobs()), 2)  # job yang ditolak tidak tercatat

            broken[0] = False  # penyebab diperbaiki; warmup = coba muat ulang sekarang (tanpa menunggu 30 s)
            code, warm, _ = http.post("/run", {"input": {"action": "warmup"}})
            self.assertEqual(code, 200, warm)
            done = self.wait_status(http, warm["id"], TERMINAL)
            self.assertEqual((done["status"], done["output"]["status"]), ("COMPLETED", "warm"), done)
            for job_id in ("cpu-antre-1", "cpu-antre-2"):
                self.assertEqual(self.wait_status(http, job_id, TERMINAL)["status"], "COMPLETED")
            self.assertEqual(http.get("/health")[1]["load_retry_in_sec"], None)

    def test_load_failure_retried_automatically(self):
        jobs = self.tmp / "jobs"
        self.write_queued(jobs, "cpu-antre-1")
        real_create = tts_engine.create_engine_from_env
        attempts: list[float] = []

        def create():
            attempts.append(time.monotonic())
            if len(attempts) <= 2:
                raise tts_engine.TTSEngineError("Gagal mengunduh model (uji): koneksi putus.")
            return real_create()

        with mock.patch.object(tts_engine, "create_engine_from_env", side_effect=create), \
                mock.patch.object(server, "LOAD_RETRY_DELAYS_SEC", (0.2, 0.4)):
            app, http = self.start_server(jobs_dir=jobs, wait_ready=False)
            self.assertEqual(self.wait_status(http, "cpu-antre-1", TERMINAL)["status"], "COMPLETED")
        self.assertEqual(len(attempts), 3)
        self.assertGreaterEqual(attempts[1] - attempts[0], 0.18)
        self.assertGreaterEqual(attempts[2] - attempts[1], 0.38)

    def test_graceful_stop_keeps_finished_synthesis(self):
        # Stop saat encode MP3 (semua chunk selesai) -> hasil tetap disimpan (COMPLETED), antrean tetap.
        real_encode = audio_utils.encode_mp3
        encoding = threading.Event()

        def slow_encode(*args, **kwargs):
            encoding.set()
            time.sleep(1.0)
            return real_encode(*args, **kwargs)

        jobs = self.tmp / "jobs-encode"
        app, http = self.start_server(jobs_dir=jobs, chunk_delay=0.05)
        with mock.patch.object(audio_utils, "encode_mp3", side_effect=slow_encode):
            running = self.submit(http, {"script": multi(3), "options": FAST})
            queued = self.submit(http, {"script": SHORT, "options": FAST})
            self.assertTrue(encoding.wait(15))
            self.assertTrue(app.stop(timeout=20))
        record = self.read_record(jobs, running)
        self.assertEqual((record["status"], record["has_audio"]), ("COMPLETED", True), record)
        self.assertGreater((jobs / f"{running}.mp3").stat().st_size, 0)
        self.assertEqual(self.read_record(jobs, queued)["status"], "IN_QUEUE")

        # Stop saat chunk TERAKHIR sedang dibuat -> tidak ada batas chunk lagi: hasil tetap disimpan.
        jobs = self.tmp / "jobs-last"
        app, http = self.start_server(jobs_dir=jobs, chunk_delay=0.6)
        last = self.submit(http, {"script": multi(2), "options": FAST})
        self.wait_progress(http, last, 1)
        self.assertTrue(app.stop(timeout=20))
        record = self.read_record(jobs, last)
        self.assertEqual(record["status"], "COMPLETED", record)
        self.assertTrue((jobs / f"{last}.mp3").is_file())


class ServerPersistenceTest(ServerTestBase):
    def test_restart_recovery(self):
        jobs = self.tmp / "jobs"
        jobs.mkdir()
        now = time.time()

        def write(job_id, **fields):
            record = {
                "format": 1, "id": job_id, "action": "tts", "output_name": job_id, "seq": 0,
                "created_ts": now - 60, "started_ts": None, "finished_ts": None, "has_audio": False,
                "output": None, "error": None, "error_type": None,
            }
            record.update(fields)
            (jobs / f"{job_id}.json").write_text(json.dumps(record), encoding="utf-8")

        write("cpu-antre-kedua", status="IN_QUEUE", created_ts=now - 10, seq=7,
              input={"script": "Antrean kedua.", "options": FAST})
        write("cpu-antre-pertama", status="IN_QUEUE", created_ts=now - 20, seq=8,
              input={"script": "Antrean pertama.", "options": FAST})
        write("cpu-sedang-jalan", status="IN_PROGRESS", created_ts=now - 30, started_ts=now - 25, seq=3,
              input={"script": SHORT})
        write("cpu-lama", status="COMPLETED", created_ts=now - 100 * 3600, finished_ts=now - 99 * 3600,
              has_audio=True, output={"status": "success", "duration_sec": 1.0})
        (jobs / "cpu-lama.mp3").write_bytes(b"ID3lama")
        write("cpu-baru", status="COMPLETED", created_ts=now - 7200, started_ts=now - 7190, finished_ts=now - 7180,
              has_audio=True, output={"status": "success", "output_name": "baru", "duration_sec": 1.5, "size_bytes": 9})
        (jobs / "cpu-baru.mp3").write_bytes(b"ID3baru!!")
        write("cpu-tanpa-meta", status="COMPLETED", created_ts=now - 600, finished_ts=now - 590, has_audio=True,
              output={})
        (jobs / "cpu-tanpa-meta.mp3").write_bytes(b"ID3x")
        (jobs / "cpu-rusak.json").write_text("{bukan json", encoding="utf-8")
        (jobs / "cpu-yatim.mp3").write_bytes(b"ID3")
        (jobs / ".cpu-x.json.abc.tmp").write_bytes(b"{}")

        app, http = self.start_server(jobs_dir=jobs, result_ttl_sec=72 * 3600)
        interrupted = self.status(http, "cpu-sedang-jalan")
        self.assertEqual(
            (interrupted["status"], interrupted["error"], interrupted["error_type"]),
            ("FAILED", server.RESTART_ERROR, "internal_error"),
        )
        self.assertNotIn("input", self.read_record(jobs, "cpu-sedang-jalan"))
        self.assertEqual(http.get("/status/cpu-lama")[0], 404)
        self.assertFalse((jobs / "cpu-lama.json").exists() or (jobs / "cpu-lama.mp3").exists())
        fresh = self.status(http, "cpu-baru", audio=True)
        self.assertEqual(fresh["status"], "COMPLETED")
        self.assertEqual(base64.b64decode(fresh["output"]["audio_base64"]), b"ID3baru!!")
        self.assertEqual(http.get("/result/cpu-baru.mp3")[1], b"ID3baru!!")
        bare = self.status(http, "cpu-tanpa-meta", audio=True)
        self.assertEqual(bare["output"], {"audio_base64": base64.b64encode(b"ID3x").decode("ascii")})
        self.assertTrue((jobs / "cpu-rusak.json.bad").exists())
        self.assertFalse((jobs / "cpu-rusak.json").exists())
        self.assertFalse((jobs / "cpu-yatim.mp3").exists())
        self.assertFalse((jobs / ".cpu-x.json.abc.tmp").exists())

        for job_id in ("cpu-antre-pertama", "cpu-antre-kedua"):
            self.assertEqual(self.wait_status(http, job_id, TERMINAL)["status"], "COMPLETED")
            self.assertNotIn("input", self.read_record(jobs, job_id))
        first, second = app.manager.get_record("cpu-antre-pertama"), app.manager.get_record("cpu-antre-kedua")
        self.assertLess(first["started_ts"], second["started_ts"])
        new_id = self.submit(http, {"action": "health"})
        self.assertEqual(app.manager.get_record(new_id)["seq"], 9)

    def test_graceful_stop_keeps_queue_for_next_start(self):
        jobs = self.tmp / "jobs"
        app, http = self.start_server(jobs_dir=jobs, chunk_delay=0.15)
        running = self.submit(http, {"script": multi(10), "options": FAST})
        queued = self.submit(http, {"script": SHORT, "options": FAST})
        self.wait_progress(http, running, 1)
        rival = server.ServerApp(server.ServerConfig(host="127.0.0.1", port=0), jobs_dir=jobs)
        with self.assertRaisesRegex(server.StorageError, "dipakai server lain"):
            rival.start()
        self.assertTrue(app.stop(timeout=10))
        stopped = self.read_record(jobs, running)
        self.assertEqual(stopped["status"], "CANCELLED")
        self.assertIn("server berhenti", stopped["error"])
        self.assertNotIn("input", stopped)
        kept = self.read_record(jobs, queued)
        self.assertEqual(kept["status"], "IN_QUEUE")
        self.assertEqual(kept["input"], {"script": SHORT, "options": FAST})
        with self.assertRaises(server.ShuttingDownError):
            app.manager.submit({"script": SHORT})

        app2, http2 = self.start_server(jobs_dir=jobs)
        self.assertEqual(self.wait_status(http2, queued, TERMINAL)["status"], "COMPLETED")
        self.assertEqual(self.status(http2, running)["status"], "CANCELLED")

    def test_ttl_cleanup(self):
        app, http = self.start_server(result_ttl_sec=3600)
        jobs = app.manager.jobs_dir
        tts_id = self.submit(http, {"script": SHORT, "options": FAST})
        self.assertEqual(self.wait_status(http, tts_id, TERMINAL)["status"], "COMPLETED")
        info_id = self.submit(http, {"action": "health"})
        self.assertEqual(app.manager.cleanup_expired(now=time.time() + 1800), 0)
        self.assertEqual(app.manager.cleanup_expired(now=time.time() + 3600 + 5), 2)
        for job_id in (tts_id, info_id):
            self.assertEqual(http.get(f"/status/{job_id}")[0], 404)
            self.assertFalse((jobs / f"{job_id}.json").exists())
        self.assertFalse((jobs / f"{tts_id}.mp3").exists())
        self.assertTrue(app.stop(timeout=10))

        app2, http2 = self.start_server(jobs_dir=self.tmp / "jobs2", result_ttl_sec=0.3, cleanup_interval_sec=0.1)
        periodic_id = self.submit(http2, {"action": "health"})
        self.wait_until(lambda: http2.get(f"/status/{periodic_id}")[0] == 404, timeout=5, message="pembersihan TTL")
        self.assertFalse((self.tmp / "jobs2" / f"{periodic_id}.json").exists())


@unittest.skipUnless(HAVE_DEPS and FFMPEG, "numpy/soundfile/ffmpeg tidak tersedia")
class EnvAndConfigTest(unittest.TestCase):
    def test_parse_env_text(self):
        text = "\n".join([
            "# komentar", "", "export A=1", 'B = "dua # bukan komentar"', "C='tiga'", "D=empat # komentar",
            "E=", "BARIS TANPA SAMA DENGAN", "1X=tidak", 'F="tanpa penutup', "G=a=b", "  H = spasi  ",
        ])
        self.assertEqual(
            server.parse_env_text(text),
            {"A": "1", "B": "dua # bukan komentar", "C": "tiga", "D": "empat", "E": "", "F": "tanpa penutup",
             "G": "a=b", "H": "spasi"},
        )

    def test_client_and_server_parse_env_the_same_way(self):
        import client_local

        tab = chr(9)
        text = "\n".join([
            "# komentar", f"DATA_DIR=/srv/tts-data{tab}# data di disk kedua", f"TORCH_NUM_THREADS=3{tab}{tab}# 1 core",
            f"export{tab}VOXCPM_TIMESTEPS=8", "export MODEL_DIR = /model ", "1X=tidak", "A-B=tidak", "=kosong",
            "URL=http://x/#bukan", "Q='a # b'  # komentar", 'R="tanpa penutup', "TANPA_SAMA_DENGAN",
        ])
        expected = server.parse_env_text(text)
        self.assertEqual(expected["DATA_DIR"], "/srv/tts-data")
        self.assertEqual(expected["VOXCPM_TIMESTEPS"], "8")
        self.assertEqual(client_local.parse_env_text(text), expected)

    def test_load_env_file_bom_utf16_and_no_override(self):
        folder = Path(tempfile.mkdtemp(prefix="tts-server-env-"))
        self.addCleanup(shutil.rmtree, folder, True)
        path = folder / ".env"
        path.write_bytes(codecs.BOM_UTF8 + b"TTS_UJI_X=baru\nTTS_UJI_Y=ada\n")
        with mock.patch.dict(os.environ, {"TTS_UJI_Y": "lama"}):
            os.environ.pop("TTS_UJI_X", None)
            self.assertEqual(server.apply_env(server.load_env_file(path)), ["TTS_UJI_X"])
            self.assertEqual((os.environ["TTS_UJI_X"], os.environ["TTS_UJI_Y"]), ("baru", "lama"))
        path.write_bytes("TTS_UJI_Z=enam\n".encode("utf-16"))
        self.assertEqual(server.load_env_file(path), {"TTS_UJI_Z": "enam"})

    def test_env_file_argument_read_before_import(self):
        self.assertEqual(server._env_file_arg(["--port", "0", "--env-file", "a.env"]), "a.env")
        self.assertEqual(server._env_file_arg(["--env-file=b.env", "--host", "x"]), "b.env")
        self.assertIsNone(server._env_file_arg(["--env-file"]))
        self.assertIsNone(server._env_file_arg(["--", "--env-file", "c.env"]))
        self.assertIsNone(server._env_file_arg([]))
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            server.build_arg_parser().parse_args(["--env", "a.env"])  # tanpa singkatan

    def test_config_from_env(self):
        values = {"TTS_HOST": "", "TTS_PORT": "9001", "TTS_API_KEY": "  kunci  ", "MAX_QUEUE": "5",
                  "RESULT_TTL_HOURS": "0.5", "MAX_REQUEST_MB": "2"}
        with mock.patch.dict(os.environ, values):
            cfg = server.ServerConfig.from_env()
            self.assertEqual(
                (cfg.host, cfg.port, cfg.api_key, cfg.max_queue, cfg.result_ttl_sec, cfg.max_request_bytes),
                ("127.0.0.1", 9001, "kunci", 5, 1800.0, 2_000_000),
            )
            override = server.ServerConfig.from_env(host="0.0.0.0", port=0)
            self.assertEqual((override.host, override.port), ("0.0.0.0", 0))
        invalid = {"TTS_HOST": "", "TTS_PORT": "", "TTS_API_KEY": "", "MAX_QUEUE": "x",
                   "RESULT_TTL_HOURS": "-1", "MAX_REQUEST_MB": "0"}
        with mock.patch.dict(os.environ, invalid):
            cfg = server.ServerConfig.from_env()
            self.assertEqual(
                (cfg.port, cfg.api_key, cfg.max_queue, cfg.result_ttl_sec, cfg.max_request_bytes),
                (8000, None, 20, 72 * 3600.0, 64_000_000),
            )
        with mock.patch.dict(os.environ, {"TTS_PORT": "70000"}), self.assertRaises(server.ConfigError):
            server.ServerConfig.from_env()


@unittest.skipUnless(os.name == "posix", "butuh sinyal POSIX")
class ServerProcessTest(ServerTestBase):
    def wait_for_port(self, log_path, proc, timeout=30.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
            match = re.search(r"http://127\.0\.0\.1:(\d+)", text)
            if match:
                return int(match.group(1))
            if proc.poll() is not None:
                self.fail(f"server keluar lebih awal (exit {proc.returncode}):\n{text[-3000:]}")
            time.sleep(0.05)
        self.fail("server tidak mencetak alamatnya")

    @staticmethod
    def kill(proc):
        if proc.poll() is None:
            proc.kill()
            proc.wait(10)

    def test_sigterm_cancels_running_job_and_keeps_queue(self):
        data = self.tmp / "data"
        write_voice(data / "voices", "default")
        hf_home = self.tmp / "hf-khusus"
        env_file = self.tmp / "server.env"
        env_file.write_text(
            f"TTS_ENGINE=fake\nFAKE_CHUNK_DELAY=0.25\nDATA_DIR={data}\nHF_HOME={hf_home}\nMAX_QUEUE=7\n",
            encoding="utf-8",
        )
        drop = {
            "TTS_ENGINE", "FAKE_CHUNK_DELAY", "DATA_DIR", "HF_HOME", "HF_HUB_CACHE", "HF_XET_CACHE",
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "TTS_API_KEY", "TTS_HOST", "TTS_PORT", "MAX_QUEUE",
        }
        env = {key: value for key, value in os.environ.items() if key not in drop}
        env.update(LOG_LEVEL="DEBUG", PYTHONUNBUFFERED="1")
        log_path = self.tmp / "server.log"
        with open(log_path, "wb") as log:
            proc = subprocess.Popen(
                [sys.executable, str(CPU_DIR / "server.py"), "--port", "0", "--env-file", str(env_file)],
                cwd=str(self.tmp), env=env, stdout=log, stderr=subprocess.STDOUT,
            )
        self.addCleanup(self.kill, proc)
        http = Http(f"http://127.0.0.1:{self.wait_for_port(log_path, proc)}")
        self.wait_until(lambda: http.get("/health")[1]["status"] == "ok", timeout=20, message="engine siap")
        health = http.get("/health")[1]
        self.assertEqual((health["max_queue"], health["engine"]["info"]["chunk_delay"]), (7, 0.25))
        code, warm, _ = http.post("/runsync?wait=20000", {"input": {"action": "warmup"}})
        self.assertEqual(warm["status"], "COMPLETED", warm)
        # .env dimuat SEBELUM tts_engine di-import: HF_HOME dari .env tidak tertimpa nilai otomatis.
        self.assertEqual(warm["output"]["storage"]["hf_home"], str(hf_home))
        self.assertEqual(warm["output"]["storage"]["data_dir"], str(data))

        running = self.submit(http, {"script": multi(12, SECRET_WORD), "options": FAST})
        queued = self.submit(http, {"script": SHORT, "options": FAST})
        self.wait_progress(http, running, 1)
        proc.send_signal(signal.SIGTERM)
        self.assertEqual(proc.wait(timeout=30), 0)

        jobs = data / "jobs"
        stopped = self.read_record(jobs, running)
        self.assertEqual(stopped["status"], "CANCELLED")
        self.assertIn("server berhenti", stopped["error"])
        kept = self.read_record(jobs, queued)
        self.assertEqual((kept["status"], kept["input"]), ("IN_QUEUE", {"script": SHORT, "options": FAST}))
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        self.assertIn(running, log_text)
        self.assertNotIn(SECRET_WORD, log_text)
        self.assertNotIn("audio_base64", log_text)


if __name__ == "__main__":
    unittest.main()
