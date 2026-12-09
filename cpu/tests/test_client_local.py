"""Uji client_local.py versi CPU dengan server.py tiruan sesuai kontrak HTTP (stdlib only).

Server tiruan: /run, /runsync, /status/<id>, /cancel/<id>, /health, /jobs, /result/<id>.mp3 (di root dan di
bawah /v2/<endpoint_id>/), Bearer token, IN_QUEUE + queuePosition + engine_state, IN_PROGRESS + stage/done/total/
elapsed_sec/eta_sec, COMPLETED dengan audio_base64 (atau audio_url), FAILED dengan error + error_type.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import datetime
import importlib.util
import io
import json
import os
import re
import socket
import sys
import tempfile
import threading
import unittest
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import client_local as cl  # noqa: E402

HAVE_PARSER = importlib.util.find_spec("script_parser") is not None
FAKE_MP3 = b"ID3\x04\x00fake-mp3-bytes-for-test"
API_KEY = "test-key"
PREFIX_RE = re.compile(r"^/v2/[A-Za-z0-9_-]{1,64}(?=/)")
TERMINAL = ("COMPLETED", "FAILED", "CANCELLED")


def closed_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class MockServer:
    """Server tiruan kontrak server.py. Urutan status per job ditentukan oleh output_name."""

    def __init__(self, api_key: str = API_KEY) -> None:
        self.api_key = api_key
        self.requests: list[dict] = []
        self.jobs: dict[str, list[dict]] = {}
        self.names: dict[str, str] = {}
        self.order: list[str] = []
        self.cancelled: list[str] = []
        self.lock = threading.Lock()
        mock_server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # noqa: D401 - senyapkan log
                pass

            def send_body(self, code: int, body, content_type: str = "application/json") -> None:
                data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _handle(self, method: str) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                body = json.loads(raw) if raw else {}
                parsed = urllib.parse.urlsplit(self.path)
                query = urllib.parse.parse_qs(parsed.query)
                with mock_server.lock:
                    mock_server.requests.append({
                        "method": method, "path": parsed.path, "query": query, "body": body,
                        "auth": self.headers.get("Authorization"),
                    })
                if mock_server.api_key and self.headers.get("Authorization") != f"Bearer {mock_server.api_key}":
                    return self.send_body(401, {"error": "API key salah atau tidak ada.", "error_type": "unauthorized"})
                mock_server.route(self, method, PREFIX_RE.sub("", parsed.path), query, body)

            def do_GET(self):  # noqa: N802
                self._handle("GET")

            def do_POST(self):  # noqa: N802
                self._handle("POST")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"

    # -- skenario ------------------------------------------------------------

    def completed(self, job_id: str, name: str, via_url: bool = False) -> dict:
        output = {
            "status": "success", "output_name": name, "audio_format": "mp3", "mime_type": "audio/mpeg",
            "bitrate": "128k", "sample_rate": 48000, "channels": 1, "duration_sec": 5.0,
            "size_bytes": len(FAKE_MP3), "stats": {"chunks": 2, "rtf": 12.5}, "warnings": ["contoh peringatan"],
            "engine": {"engine": "fake", "dtype": "bfloat16", "device": "cpu", "threads": 4, "load_sec": 95.2,
                       "peak_ram_mb": 7012.0},
            "worker": {"hostname": "vps", "cold_start": True, "jobs_handled": 1},
        }
        if via_url:
            output["audio_url"] = f"/result/{job_id}.mp3"
        else:
            output["audio_base64"] = base64.b64encode(FAKE_MP3).decode("ascii")
        return {"id": job_id, "status": "COMPLETED", "delayTime": 65000, "executionTime": 125000, "output": output}

    def new_job(self, job_input: dict) -> str:
        job_id = "cpu-" + uuid.uuid4().hex
        action = job_input.get("action")
        name = action or job_input.get("output_name", "x")
        queued = {"id": job_id, "status": "IN_QUEUE", "delayTime": 1000, "executionTime": 0}

        def progress(done: int, total: int, elapsed: float, eta, stage: str = "tts") -> dict:
            return {"id": job_id, "status": "IN_PROGRESS", "delayTime": 65000, "executionTime": int(elapsed * 1000),
                    "output": {"stage": stage, "done": done, "total": total, "elapsed_sec": elapsed, "eta_sec": eta}}

        if action:
            sequence = [{"id": job_id, "status": "COMPLETED", "delayTime": 0, "executionTime": 500,
                         "output": {"status": "warm", "message": "Model sudah dimuat.", "engine": {"engine": "fake"}}}]
        elif name == "fail":
            sequence = [dict(queued, queuePosition=1, engine_state="ready"),
                        {"id": job_id, "status": "FAILED", "delayTime": 500, "executionTime": 100,
                         "error": "boom: naskah rusak", "error_type": "invalid_input"}]
        elif name == "stuck":
            sequence = [dict(queued, queuePosition=3, engine_state="ready")]
        elif name == "modelrusak":
            sequence = [dict(queued, queuePosition=2, engine_state="error",
                             engine_error="RAM + swap tidak cukup untuk memuat VoxCPM2", load_retry_in_sec=42.0)]
        elif name == "antre":
            sequence = [dict(queued, queuePosition=position, engine_state={"state": "ready"})
                        for position in range(30, 0, -1)]
            sequence += [progress(1, 2, 60.0, 60.0), self.completed(job_id, name)]
        elif name == "lama":
            sequence = [progress(1, 10, 600.0, 5400.0)]
        else:
            sequence = [
                dict(queued, queuePosition=2, engine_state="loading"),
                dict(queued, queuePosition=1, engine_state="ready"),
                progress(0, 2, 0.5, None),
                progress(1, 2, 60.0, 60.0),
                progress(2, 2, 121.0, 0.0, stage="encode"),
                self.completed(job_id, name, via_url=(name == "viaurl")),
            ]
        with self.lock:
            self.jobs[job_id] = sequence
            self.names[job_id] = name
            self.order.append(job_id)
        return job_id

    # -- routing -------------------------------------------------------------

    def route(self, handler, method: str, path: str, query: dict, body: dict) -> None:
        if method == "POST" and path in ("/run", "/runsync"):
            job_input = body.get("input")
            if not isinstance(job_input, dict):
                return handler.send_body(400, {"error": "Field 'input' wajib diisi.", "error_type": "invalid_input"})
            if job_input.get("output_name") == "invalid":
                return handler.send_body(400, {"error": "Opsi 'inference_timesteps' harus bilangan bulat 4-30.",
                                               "error_type": "invalid_input"})
            if job_input.get("output_name") == "penuh":
                return handler.send_body(429, {"error": "Antrean penuh (MAX_QUEUE=20).", "error_type": "queue_full"})
            job_id = self.new_job(job_input)
            if path == "/run":
                return handler.send_body(200, {"id": job_id, "status": "IN_QUEUE"})
            if job_input.get("output_name") == "slow":
                return handler.send_body(200, {"id": job_id, "status": "IN_PROGRESS", "delayTime": 0,
                                               "executionTime": 300000})
            with self.lock:
                final = self.jobs[job_id][-1]
                self.jobs[job_id] = [final]
            return handler.send_body(200, final)
        match = re.fullmatch(r"/status/([A-Za-z0-9_-]{1,64})", path)
        if method == "GET" and match:
            with self.lock:
                queue = self.jobs.get(match.group(1))
                status = (queue.pop(0) if len(queue) > 1 else queue[0]) if queue else None
            if status is None:
                return handler.send_body(404, {"error": "Job tidak ditemukan.", "error_type": "not_found"})
            return handler.send_body(200, status)
        match = re.fullmatch(r"/cancel/([A-Za-z0-9_-]{1,64})", path)
        if method == "POST" and match:
            job_id = match.group(1)
            with self.lock:
                queue = self.jobs.get(job_id)
                if not queue:
                    return handler.send_body(404, {"error": "Job tidak ditemukan.", "error_type": "not_found"})
                current = queue[0]
                if current["status"] in TERMINAL and len(queue) == 1:
                    return handler.send_body(200, {"id": job_id, "status": current["status"]})
                self.cancelled.append(job_id)
                self.jobs[job_id] = [{"id": job_id, "status": "CANCELLED", "error": "Dibatalkan oleh client."}]
            return handler.send_body(200, {"id": job_id, "status": "CANCELLED"})
        match = re.fullmatch(r"/result/([A-Za-z0-9_-]{1,64})\.mp3", path)
        if method == "GET" and match:
            with self.lock:
                queue = self.jobs.get(match.group(1))
            if not queue:
                return handler.send_body(404, {"error": "Job tidak ditemukan."})
            return handler.send_body(200, FAKE_MP3, content_type="audio/mpeg")
        if method == "GET" and path == "/health":
            return handler.send_body(200, {
                "status": "ok", "engine": {"state": "ready", "error": None, "load_sec": 95.2, "info": {"engine": "fake"}},
                "jobs": {"inQueue": 0, "inProgress": 0, "completed": 1, "failed": 0, "cancelled": 0},
                "workers": {"idle": 1, "running": 0},
            })
        if method == "GET" and path == "/jobs":
            limit = int((query.get("limit") or ["20"])[0])
            with self.lock:
                items = []
                for index, job_id in enumerate(self.order):
                    current = self.jobs[job_id][0]
                    item = {"id": job_id, "status": current["status"], "action": "tts",
                            "output_name": self.names[job_id], "created_at": f"2026-12-02T13:45:{index:02d}+07:00",
                            "started_at": None, "finished_at": None, "duration_sec": None, "size_bytes": None,
                            "execution_sec": 0.0, "error_type": current.get("error_type")}
                    if current["status"] == "IN_QUEUE":
                        item["queuePosition"] = current.get("queuePosition")
                    items.append(item)
            items.reverse()
            return handler.send_body(200, {"jobs": items[:limit], "count": len(items[:limit]), "limit": limit})
        return handler.send_body(404, {"error": "unknown route"})

    def paths(self, method: str | None = None) -> list[str]:
        with self.lock:
            return [r["path"] for r in self.requests if method is None or r["method"] == method]

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


class ClientTest(unittest.TestCase):
    def setUp(self):
        self.mock = MockServer()
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.env = mock.patch.dict(os.environ, {
            "TTS_SERVER_URL": self.mock.base_url, "TTS_API_KEY": API_KEY,
            "TTS_MODE": "", "TTS_OUTPUT_DIR": "", "TTS_DEFAULT_EMOTION": "", "TTS_MP3_BITRATE": "",
            "TTS_TARGET_LUFS": "", "TTS_CROSSFADE_MS": "", "TTS_TIMEOUT": "", "TTS_POLL_INTERVAL": "",
        })
        self.env.start()
        self.empty_env = self.dir / "empty.env"
        self.empty_env.write_text("", encoding="utf-8")

    def tearDown(self):
        self.env.stop()
        self.mock.close()
        self.tmp.cleanup()

    def write(self, name: str, content: str) -> Path:
        path = self.dir / name
        path.write_text(content, encoding="utf-8")
        return path

    def run_main(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cl.main([*argv, "--env-file", str(self.empty_env), "--poll-interval", "0"])
        return code, out.getvalue(), err.getvalue()

    def client(self, **kwargs) -> cl.ServerClient:
        return cl.ServerClient(self.mock.base_url, API_KEY, **kwargs)

    @staticmethod
    def args(**overrides) -> argparse.Namespace:
        values = {"timeout": 60, "poll_interval": 0, "verbose": False, "save_meta": False, "output": None, "out_dir": None}
        values.update(overrides)
        return argparse.Namespace(**values)

    # -- alur utama -----------------------------------------------------------

    def test_env_file_parsing(self):
        env = self.write(".env", "# komentar\nexport A=1\nB = \"dua tiga\"\nC='x # y'\nD=nilai # komentar\n\nRUSAK\n=kosong\n")
        self.assertEqual(cl.load_env_file(env), {"A": "1", "B": "dua tiga", "C": "x # y", "D": "nilai"})
        self.assertEqual(cl.load_env_file(self.dir / "tidak-ada.env"), {})
        # Aturan yang sama dengan server.py: komentar setelah TAB, 'export<TAB>', nama variabel tidak valid dilewati.
        tab = chr(9)
        text = (f"DATA_DIR=/srv/tts-data{tab}# data di disk kedua\nTORCH_NUM_THREADS=3{tab}{tab}# sisakan 1 core\n"
                f"export{tab}VOXCPM_TIMESTEPS=8\n1X=tidak\nA-B=tidak\nURL=http://x/#bukan-komentar\n")
        self.assertEqual(
            cl.parse_env_text(text),
            {"DATA_DIR": "/srv/tts-data", "TORCH_NUM_THREADS": "3", "VOXCPM_TIMESTEPS": "8",
             "URL": "http://x/#bukan-komentar"},
        )
        self.assertEqual(cl.load_env_file(self.write("tab.env", text)), cl.parse_env_text(text))

    def test_run_flow_writes_mp3_with_queue_and_eta(self):
        script = self.write("video01.txt", "[semangat] Halo semuanya! [jeda 1s] Mulai.")
        code, out, err = self.run_main(str(script), "--out-dir", str(self.dir / "hasil"))
        self.assertEqual(code, 0, err)
        self.assertEqual((self.dir / "hasil" / "video01.mp3").read_bytes(), FAKE_MP3)
        for text in (
            "posisi antrean 2 | model sedang dimuat", "posisi antrean 1 | model siap", "IN_PROGRESS (antre 1m05s)",
            "chunk 0/2 (0%) | berjalan 0s | sisa: menghitung...", "chunk 1/2 (50%) | berjalan 1m00s | sisa ~1m00s",
            "encode MP3", "SELESAI", "puncak RAM 7012 MB", "4 thread", "RTF 25.00", "contoh peringatan",
            "job pertama sejak server dimulai",
        ):
            self.assertIn(text, out)
        self.assertNotIn("$", out)  # tidak ada estimasi harga GPU
        first = self.mock.requests[0]
        self.assertEqual((first["method"], first["path"]), ("POST", "/run"))
        self.assertEqual(first["auth"], f"Bearer {API_KEY}")
        job_input = first["body"]["input"]
        self.assertEqual(job_input["output_name"], "video01")
        self.assertNotIn("max_output_mb", job_input["options"])
        self.assertIn("[semangat]", job_input["script"])
        self.assertFalse(self.mock.cancelled)

    def test_multiple_files_submitted_before_polling(self):
        a = self.write("a.txt", "Satu.")
        b = self.write("b.txt", "Dua.")
        code, _, err = self.run_main(str(a), str(b))
        self.assertEqual(code, 0, err)
        kinds = ["run" if p.endswith("/run") else "status" for p in self.mock.paths()]
        self.assertEqual(kinds[:2], ["run", "run"])
        self.assertTrue((self.dir / "a.mp3").is_file() and (self.dir / "b.mp3").is_file())

    def test_failed_job_and_rejected_submissions(self):
        script = self.write("fail.txt", "Halo.")
        code, _, err = self.run_main(str(script))
        self.assertEqual(code, 1)
        self.assertIn("[invalid_input] boom: naskah rusak", err)
        self.assertFalse((self.dir / "fail.mp3").exists())
        invalid = self.write("invalid.txt", "Halo.")
        full = self.write("penuh.txt", "Halo.")
        with mock.patch.object(cl, "_sleep") as fake_sleep:
            code, _, err = self.run_main(str(invalid), str(full))
        self.assertEqual(code, 1)
        self.assertIn("HTTP 400", err)
        self.assertIn("[invalid_input]", err)
        self.assertIn("HTTP 429", err)
        self.assertIn("MAX_QUEUE", err)
        self.assertTrue(fake_sleep.called)  # 429 dicoba ulang dulu
        self.assertIn("Selesai dengan kegagalan: invalid, penuh", err)

    def test_runsync_direct_and_fallback(self):
        # --mode runsync: POST /run dulu (id job langsung diketahui), lalu long-poll GET /status/<id>?wait=.
        quick = self.write("cepat.txt", "Halo.")
        code, out, err = self.run_main(str(quick), "--mode", "runsync")
        self.assertEqual(code, 0, err)
        self.assertTrue((self.dir / "cepat.mp3").is_file())
        first = self.mock.requests[0]
        self.assertEqual((first["method"], first["path"]), ("POST", "/run"))
        self.assertNotIn("max_output_mb", first["body"]["input"]["options"])
        job_id = self.mock.order[0]
        self.assertIn(f"dikirim: job {job_id}", out)
        waits = [r["query"].get("wait") for r in self.mock.requests if r["path"] == f"/status/{job_id}"]
        self.assertEqual(waits[0], ["300000"])
        self.assertTrue(all(w is None for w in waits[1:]), waits)  # sisanya polling biasa
        self.assertFalse(any(r["path"] == "/runsync" for r in self.mock.requests))
        slow = self.write("slow.txt", "Halo lambat.")
        code, _, err = self.run_main(str(slow), "--mode", "runsync", "--timeout", "120")
        self.assertEqual(code, 0, err)
        self.assertTrue((self.dir / "slow.mp3").is_file())
        slow_id = self.mock.order[-1]
        waits = [r["query"].get("wait") for r in self.mock.requests if r["path"] == f"/status/{slow_id}"]
        self.assertEqual(waits[0], ["120000"])

    def test_runsync_keeps_job_id_on_disconnect_and_ctrl_c(self):
        class FlakyWait(cl.ServerClient):
            """Long-poll /status?wait= gagal (tunnel putus) atau Ctrl+C; polling biasa tetap jalan."""

            failure: BaseException = cl.ServerError("Timeout/putus koneksi ke server: Remote end closed connection")
            wait_retries: list = []

            def status(self, job_id, *, wait_ms=0, retries=None):
                if wait_ms:
                    self.wait_retries.append(retries)
                    raise self.failure
                return super().status(job_id, wait_ms=wait_ms, retries=retries)

        client = FlakyWait(self.mock.base_url, API_KEY, sleep=lambda _s: None)
        jobs = [{"name": "putus", "out": self.dir / "putus.mp3",
                 "payload": {"input": {"script": "Halo.", "output_name": "putus"}}}]
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            cl.run_sync(client, jobs, self.args(timeout=600))
        self.assertTrue(jobs[0]["ok"], err.getvalue())  # id sudah diketahui -> lanjut polling sampai selesai
        self.assertEqual((self.dir / "putus.mp3").read_bytes(), FAKE_MP3)
        self.assertIn("lanjut polling", err.getvalue())
        # Long-poll gagal tidak diulang (bisa 330 s per percobaan); loop polling yang mengambil alih.
        self.assertEqual(client.wait_retries, [1])

        FlakyWait.failure = KeyboardInterrupt()
        jobs = [{"name": "batal", "out": self.dir / "batal.mp3",
                 "payload": {"input": {"script": "Halo.", "output_name": "batal"}}}]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                cl.run_sync(client, jobs, self.args(timeout=600))
        self.assertEqual(self.mock.cancelled, [jobs[0]["id"]])  # Ctrl+C membatalkan job seperti mode biasa

    def test_payload_size_guard(self):
        huge = self.write("besar.txt", "a" * 5000)
        with mock.patch.object(cl, "REQUEST_PAYLOAD_LIMIT", 2000):
            code, _, err = self.run_main(str(huge))
        self.assertEqual(code, 1)
        self.assertIn("melebihi batas", err)
        self.assertIn("MAX_REQUEST_MB", err)
        self.assertFalse(any(p.endswith("/run") for p in self.mock.paths()))

    def test_json_segments_and_save_meta(self):
        seg = self.write("seg.json", json.dumps({"segments": [{"text": "Halo.", "emotion": "santai"}],
                                                   "options": {"mp3_bitrate": "64k"}}))
        code, _, err = self.run_main(str(seg), "--save-meta")
        self.assertEqual(code, 0, err)
        body = self.mock.requests[0]["body"]["input"]
        self.assertEqual(body["segments"][0]["emotion"], "santai")
        self.assertEqual(body["options"]["mp3_bitrate"], "64k")
        meta = json.loads((self.dir / "seg.meta.json").read_text(encoding="utf-8"))
        self.assertNotIn("audio_base64", meta)
        self.assertEqual(meta["engine"]["peak_ram_mb"], 7012.0)
        self.assertTrue((self.dir / "seg.json").is_file())
        self.assertFalse(list(self.dir.glob("*.part")))
        listed = self.write("list.json", json.dumps([{"text": "Satu."}]))
        code, _, err = self.run_main(str(listed))
        self.assertEqual(code, 0, err)

    def test_option_precedence(self):
        path = self.write("p.json", json.dumps({"script": "Halo.", "options": {"mp3_bitrate": "64k", "crossfade_ms": 20}}))
        args = cl.build_arg_parser().parse_args([str(path), "--bitrate", "48k", "--lufs", "off", "--option", "seed=5",
                                                 "--option", "clone_mode=reference", "--timesteps", "8"])
        with mock.patch.dict(os.environ, {"TTS_MP3_BITRATE": "96k", "TTS_CROSSFADE_MS": "40"}):
            job_input = cl.build_job_input(path, args)
        options = job_input["options"]
        self.assertEqual(options["mp3_bitrate"], "48k")
        self.assertEqual(options["crossfade_ms"], 20)
        self.assertIsNone(options["target_lufs"])
        self.assertEqual(options["seed"], 5)
        self.assertEqual(options["clone_mode"], "reference")
        self.assertEqual(options["inference_timesteps"], 8)
        self.assertNotIn("max_output_mb", options)
        args = cl.build_arg_parser().parse_args([str(path), "--timesteps", "8", "--option", "inference_timesteps=6"])
        self.assertEqual(cl.build_job_input(path, args)["options"]["inference_timesteps"], 6)

    # -- Ctrl+C, timeout, antrean --------------------------------------------

    def test_keyboard_interrupt_cancels(self):
        client = self.client()
        job_id = client.run({"input": {"script": "Halo.", "output_name": "x"}})["id"]
        jobs = [{"name": "x", "id": job_id, "out": self.dir / "x.mp3"}]

        def interrupt(_seconds):
            raise KeyboardInterrupt

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                cl.poll_jobs(client, jobs, self.args(), sleep=interrupt)
        self.assertEqual(self.mock.cancelled, [job_id])

    def test_ctrl_c_in_main_cancels_and_exits_130(self):
        script = self.write("x.txt", "Halo.")
        with mock.patch.object(cl, "_sleep", side_effect=KeyboardInterrupt):
            code, _, err = self.run_main(str(script))
        self.assertEqual(code, 130)
        self.assertEqual(len(self.mock.cancelled), 1)
        self.assertIn("--detach", err)
        self.assertFalse((self.dir / "x.mp3").exists())

    def test_ctrl_c_during_submission_cancels_sent_jobs(self):
        class InterruptingClient(cl.ServerClient):
            calls = 0

            def run(self, payload):
                InterruptingClient.calls += 1
                if InterruptingClient.calls == 2:
                    raise KeyboardInterrupt
                return super().run(payload)

        client = InterruptingClient(self.mock.base_url, API_KEY)
        jobs = [
            {"name": "a", "out": self.dir / "a.mp3", "payload": {"input": {"script": "Satu.", "output_name": "a"}}},
            {"name": "b", "out": self.dir / "b.mp3", "payload": {"input": {"script": "Dua.", "output_name": "b"}}},
        ]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                cl.run_async(client, jobs, self.args())
        self.assertEqual(self.mock.cancelled, [jobs[0]["id"]])

    def test_long_queue_wait_is_not_cancelled(self):
        client = self.client()
        job_id = client.run({"input": {"script": "x", "output_name": "antre"}})["id"]
        jobs = [{"name": "antre", "id": job_id, "out": self.dir / "antre.mp3"}]
        ticks = [0.0]

        def clock():
            ticks[0] += 60.0  # 30 polling x 60 s = 30 menit antre, jauh melebihi timeout 5 s
            return ticks[0]

        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            cl.poll_jobs(client, jobs, self.args(timeout=5), sleep=lambda _s: None, clock=clock)
        self.assertTrue(jobs[0]["ok"])
        self.assertEqual((self.dir / "antre.mp3").read_bytes(), FAKE_MP3)
        self.assertEqual(self.mock.cancelled, [])
        self.assertIn("posisi antrean 30 | model siap", out.getvalue())
        self.assertIn("posisi antrean 1 | model siap", out.getvalue())

    def test_timeout_counts_from_in_progress(self):
        client = self.client()
        job_id = client.run({"input": {"script": "x", "output_name": "lama"}})["id"]
        jobs = [{"name": "lama", "id": job_id, "out": self.dir / "lama.mp3"}]
        ticks = [0.0]

        def clock():
            ticks[0] += 1.0
            return ticks[0]

        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            cl.poll_jobs(client, jobs, self.args(timeout=5), sleep=lambda _s: None, clock=clock)
        self.assertTrue(jobs[0]["done"])
        self.assertFalse(jobs[0].get("ok"))
        self.assertEqual(self.mock.cancelled, [job_id])
        self.assertIn("melebihi batas", err.getvalue())

        # --fetch: batas waktu hanya menghentikan penantian, job di server tidak dibatalkan.
        other = client.run({"input": {"script": "x", "output_name": "lama"}})["id"]
        jobs = [{"name": "lama2", "id": other, "out": None}]
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            cl.poll_jobs(client, jobs, self.args(timeout=5), sleep=lambda _s: None, clock=clock, cancel_on_stop=False)
        self.assertTrue(jobs[0]["done"])
        self.assertFalse(jobs[0].get("ok"))
        self.assertNotIn(other, self.mock.cancelled)
        self.assertIn(f"--cancel {other}", err.getvalue())

    def test_unreachable_server_stops_waiting_without_cancel(self):
        client = cl.ServerClient(f"http://127.0.0.1:{closed_port()}", API_KEY, max_retries=1, sleep=lambda _s: None)
        jobs = [{"name": "x", "id": "cpu-abc123", "out": self.dir / "x.mp3"}]
        ticks = [0.0]

        def clock():
            ticks[0] += 1.0
            return ticks[0]

        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            cl.poll_jobs(client, jobs, self.args(timeout=5), sleep=lambda _s: None, clock=clock)
        self.assertTrue(jobs[0]["done"])
        self.assertFalse(jobs[0].get("ok"))
        self.assertIn("TIDAK dibatalkan", err.getvalue())
        self.assertIn("--fetch cpu-abc123", err.getvalue())
        self.assertIn("tunnel SSH", err.getvalue())

        with mock.patch.dict(os.environ, {"TTS_SERVER_URL": f"http://127.0.0.1:{closed_port()}"}):
            with mock.patch.object(cl, "_sleep") as fake_sleep:
                code, _, err_text = self.run_main("--server-health")
        self.assertEqual(code, 1)
        self.assertIn("server.py berjalan", err_text)
        self.assertEqual(fake_sleep.call_count, 5)  # 6 percobaan, jeda di-patch

    def test_unreachable_give_up_is_bounded_per_status_call(self):
        # Satu cek status = 1 percobaan HTTP (loop polling yang mengulang); koneksi gagal -> job lain tidak dicek
        # lagi di putaran itu. Jadi batas "berhenti menunggu" tidak dikali 6 percobaan x jumlah job.
        backoff: list[float] = []
        client = cl.ServerClient(f"http://127.0.0.1:{closed_port()}", API_KEY, max_retries=6, sleep=backoff.append)
        calls: list[str] = []
        real_status = client.status

        def counting_status(job_id, **kwargs):
            calls.append(job_id)
            return real_status(job_id, **kwargs)

        client.status = counting_status
        jobs = [{"name": f"j{i}", "id": f"cpu-{i}", "out": self.dir / f"j{i}.mp3"} for i in range(3)]
        ticks = [0.0]

        def clock():
            ticks[0] += 1.0
            return ticks[0]

        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            cl.poll_jobs(client, jobs, self.args(timeout=5), sleep=lambda _s: None, clock=clock)
        self.assertTrue(all(job["done"] and not job.get("ok") for job in jobs))
        self.assertEqual(backoff, [])  # tidak ada backoff di dalam satu cek status
        self.assertEqual(calls, ["cpu-0"] * 3)  # 3 putaran, masing-masing hanya 1 request
        self.assertEqual(err.getvalue().count("gagal cek status"), 1)
        self.assertIn("--fetch cpu-0 cpu-1 cpu-2", err.getvalue())
        self.assertIn("TIDAK dibatalkan", err.getvalue())

    def test_model_load_failure_stops_waiting_without_cancel(self):
        script = self.write("modelrusak.txt", "Halo.")
        code, out, err = self.run_main(str(script))
        self.assertEqual(code, 1, out + err)
        job_id = self.mock.order[0]
        self.assertIn("posisi antrean 2 | model GAGAL dimuat", out)
        self.assertIn("RAM + swap tidak cukup untuk memuat VoxCPM2", err)
        self.assertIn(f"Job {job_id} TIDAK dibatalkan", err)
        self.assertIn(f"--fetch {job_id}", err)
        self.assertEqual(self.mock.cancelled, [])
        self.assertFalse((self.dir / "modelrusak.mp3").exists())

    # -- --detach / --fetch / --jobs / --cancel -------------------------------

    def test_detach_then_fetch(self):
        a = self.write("ep01.txt", "Satu.")
        b = self.write("ep02.txt", "Dua.")
        code, out, err = self.run_main(str(a), str(b), "--detach")
        self.assertEqual(code, 0, err)
        ids = list(self.mock.order)
        self.assertEqual(len(ids), 2)
        self.assertFalse(any(p.startswith("/status/") for p in self.mock.paths()))
        for job_id in ids:
            self.assertIn(job_id, out)
        self.assertIn(f"--fetch {ids[0]} {ids[1]}", out)
        self.assertIn("--out-dir", out)  # naskah ada di folder lain dari folder kerja
        self.assertFalse((self.dir / "ep01.mp3").exists())

        target = self.dir / "unduhan"
        code, out, err = self.run_main("--fetch", *ids, "--out-dir", str(target))
        self.assertEqual(code, 0, err)
        self.assertEqual((target / "ep01.mp3").read_bytes(), FAKE_MP3)
        self.assertEqual((target / "ep02.mp3").read_bytes(), FAKE_MP3)
        self.assertIn("chunk 1/2", out)
        self.assertEqual(self.mock.cancelled, [])

    def test_fetch_ctrl_c_stops_waiting_without_cancel(self):
        job_id = self.client().run({"input": {"script": "x", "output_name": "lama"}})["id"]
        with mock.patch.object(cl, "_sleep", side_effect=KeyboardInterrupt):
            code, _, err = self.run_main("--fetch", job_id, "--out-dir", str(self.dir))
        self.assertEqual(code, 130)
        self.assertEqual(self.mock.cancelled, [])
        self.assertIn("TIDAK dibatalkan", err)
        self.assertIn(f"--fetch {job_id} --out-dir {self.dir.resolve()}", err)

    def test_fetch_output_names(self):
        client = self.client()
        first = client.run({"input": {"script": "x", "output_name": "sama"}})["id"]
        second = client.run({"input": {"script": "x", "output_name": "sama"}})["id"]
        code, _, err = self.run_main("--fetch", f"{first},{second}", "--out-dir", str(self.dir / "f"))
        self.assertEqual(code, 0, err)
        self.assertEqual((self.dir / "f" / "sama.mp3").read_bytes(), FAKE_MP3)
        self.assertEqual((self.dir / "f" / f"sama-{second[4:12]}.mp3").read_bytes(), FAKE_MP3)

        third = client.run({"input": {"script": "x", "output_name": "satu"}})["id"]
        target = self.dir / "khusus" / "nama-baru.mp3"
        code, _, err = self.run_main("--fetch", third, "-o", str(target), "--save-meta")
        self.assertEqual(code, 0, err)
        self.assertEqual(target.read_bytes(), FAKE_MP3)
        self.assertTrue((self.dir / "khusus" / "nama-baru.meta.json").is_file())

        code, _, err = self.run_main("--fetch", "cpu-tidakada", "--out-dir", str(self.dir))
        self.assertEqual(code, 1)
        self.assertIn("404", err)
        before = len(self.mock.requests)
        code, _, err = self.run_main("--fetch", "../rahasia")
        self.assertEqual(code, 2)
        self.assertEqual(len(self.mock.requests), before)

    def test_jobs_listing_and_cancel(self):
        client = self.client()
        first = client.run({"input": {"script": "x", "output_name": "ep01"}})["id"]
        second = client.run({"input": {"script": "x", "output_name": "stuck"}})["id"]
        code, out, err = self.run_main("--jobs")
        self.assertEqual(code, 0, err)
        self.assertIn("STATUS", out)
        self.assertIn(first, out)
        self.assertIn(second, out)
        self.assertIn("ep01", out)
        self.assertIn("IN_QUEUE #2", out)  # posisi antrean dari server
        local = datetime.datetime(2026, 12, 2, 6, 45, 0, tzinfo=datetime.timezone.utc).astimezone()
        self.assertIn(local.strftime("%Y-%m-%d %H:%M:%S"), out)  # waktu server -> zona waktu lokal
        code, out, err = self.run_main("--jobs", "1")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.mock.requests[-1]["query"]["limit"], ["1"])
        self.assertIn(second, out)
        self.assertNotIn(first, out)

        code, out, err = self.run_main("--cancel", second)
        self.assertEqual(code, 0, err)
        self.assertIn("CANCELLED", out)
        self.assertEqual(self.mock.cancelled, [second])
        code, _, err = self.run_main("--cancel", "cpu-tidakada")
        self.assertEqual(code, 1)
        self.assertIn("404", err)

    def test_audio_url_download(self):
        script = self.write("viaurl.txt", "Halo.")
        code, out, err = self.run_main(str(script))
        self.assertEqual(code, 0, err)
        self.assertEqual((self.dir / "viaurl.mp3").read_bytes(), FAKE_MP3)
        self.assertTrue(any(re.fullmatch(r"/result/cpu-[0-9a-f]+\.mp3", p) for p in self.mock.paths("GET")))

    def test_v2_prefix_base_url(self):
        script = self.write("pref.txt", "Halo.")
        with mock.patch.dict(os.environ, {"TTS_SERVER_URL": self.mock.base_url + "/v2/ep123/"}):
            code, _, err = self.run_main(str(script))
        self.assertEqual(code, 0, err)
        self.assertEqual(self.mock.requests[0]["path"], "/v2/ep123/run")
        self.assertTrue((self.dir / "pref.mp3").is_file())

    # -- aksi, auth, kesalahan pemakaian --------------------------------------

    def test_action_health_and_auth(self):
        code, out, err = self.run_main("--action", "warmup")
        self.assertEqual(code, 0, err)
        self.assertIn("warm", out)
        code, out, _ = self.run_main("--server-health")
        self.assertEqual(code, 0)
        self.assertIn("workers", out)
        code, out, _ = self.run_main("--endpoint-health")
        self.assertEqual(code, 0)
        self.assertIn("inQueue", out)
        with mock.patch.dict(os.environ, {"TTS_API_KEY": "salah"}):
            script = self.write("auth.txt", "Halo.")
            code, _, err = self.run_main(str(script))
        self.assertEqual(code, 1)
        self.assertIn("401", err)
        self.assertIn("TTS_API_KEY", err)

    def test_forbidden_host_hint_points_to_server_url(self):
        # server.py tanpa TTS_API_KEY menolak Host bukan loopback dengan 403 [forbidden]: petunjuknya soal URL,
        # bukan "key salah" (key salah = 401).
        class ForbiddenServer(MockServer):
            def route(self, handler, method, path, query, body):
                handler.send_body(403, {"error": "Host 'tts.lan:8000' ditolak.", "error_type": "forbidden"})

        forbidden = ForbiddenServer(api_key="")
        self.addCleanup(forbidden.close)
        script = self.write("dilarang.txt", "Halo.")
        with mock.patch.dict(os.environ, {"TTS_SERVER_URL": forbidden.base_url, "TTS_API_KEY": ""}):
            code, _, err = self.run_main(str(script))
        self.assertEqual(code, 1)
        self.assertIn("HTTP 403", err)
        self.assertIn("[forbidden]", err)
        self.assertIn("TTS_SERVER_URL=http://127.0.0.1:8000", err)

    def test_server_without_api_key(self):
        open_server = MockServer(api_key="")
        try:
            script = self.write("bebas.txt", "Halo.")
            with mock.patch.dict(os.environ, {"TTS_SERVER_URL": open_server.base_url, "TTS_API_KEY": ""}):
                code, _, err = self.run_main(str(script))
            self.assertEqual(code, 0, err)
            self.assertTrue(open_server.requests)
            self.assertTrue(all(r["auth"] is None for r in open_server.requests))
        finally:
            open_server.close()

    def test_usage_errors(self):
        script = self.write("x.txt", "Halo.")
        with mock.patch.dict(os.environ, {"TTS_SERVER_URL": "ftp://contoh"}):
            code, _, err = self.run_main(str(script))
        self.assertEqual(code, 2)
        self.assertIn("TTS_SERVER_URL", err)
        a, b = self.write("a1.txt", "a"), self.write("b1.txt", "b")
        for argv, needle in (
            ([str(a), str(b), "-o", str(self.dir / "x.mp3")], "--output"),
            ([str(a), "--fetch", "cpu-1"], "--fetch tidak bisa digabung"),
            (["--cancel", "cpu-1", "--action", "health"], "--cancel"),
            ([str(a), "--detach", "--mode", "runsync"], "--detach"),
            (["--detach"], "--detach"),
            (["--jobs", "0"], "--jobs"),
            ([str(a), "--timeout", "0"], "Timeout"),
        ):
            with self.subTest(argv=argv):
                code, _, err = self.run_main(*argv)
                self.assertEqual(code, 2, err)
                self.assertIn(needle, err)
        self.assertEqual(self.mock.requests, [])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cl.main(["--env-file", str(self.empty_env)]), 2)

    def test_utf16_scripts_and_env_parsing(self):
        script = self.dir / "utf16.txt"
        script.write_bytes("[semangat] Halo semuanya, ini tes.".encode("utf-16"))
        code, _, err = self.run_main(str(script))
        self.assertEqual(code, 0, err)
        self.assertEqual(self.mock.requests[0]["body"]["input"]["script"], "[semangat] Halo semuanya, ini tes.")
        no_bom = self.dir / "nobom.txt"
        no_bom.write_bytes("Halo.".encode("utf-16-le"))
        code, _, err = self.run_main(str(no_bom))
        self.assertEqual(code, 2)
        self.assertIn("UTF-16", err)
        env = self.write("quoted.env", 'TTS_SERVER_URL="http://127.0.0.1:8000" # tunnel\nX=\'a b\'  # komentar\n')
        self.assertEqual(cl.load_env_file(env), {"TTS_SERVER_URL": "http://127.0.0.1:8000", "X": "a b"})
        with mock.patch.dict(os.environ, {"TTS_TIMEOUT": "30m"}):
            code, _, err = self.run_main(str(self.write("t.txt", "Halo.")))
        self.assertEqual(code, 2)
        self.assertIn("TTS_TIMEOUT", err)

    def test_env_file_supplies_server_settings(self):
        env = self.write("client.env", f"TTS_SERVER_URL={self.mock.base_url}\nTTS_API_KEY={API_KEY}\n")
        script = self.write("dariEnv.txt", "Halo.")
        with mock.patch.dict(os.environ, {"TTS_SERVER_URL": "", "TTS_API_KEY": ""}):
            del os.environ["TTS_SERVER_URL"], os.environ["TTS_API_KEY"]
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cl.main([str(script), "--env-file", str(env), "--poll-interval", "0"])
        self.assertEqual(code, 0, err.getvalue())
        self.assertTrue((self.dir / "dariEnv.mp3").is_file())

    def test_duplicate_outputs_rejected(self):
        (self.dir / "a").mkdir()
        (self.dir / "b").mkdir()
        first = self.write("a/ep01.txt", "Satu.")
        second = self.write("b/ep01.txt", "Dua.")
        code, _, err = self.run_main(str(first), str(second), "--out-dir", str(self.dir / "hasil"))
        self.assertEqual(code, 2)
        self.assertIn("bentrok", err)
        self.assertEqual(self.mock.requests, [])

    def test_save_failure_uses_fallback_name(self):
        script = self.write("locked.txt", "Halo.")
        (self.dir / "locked.mp3").mkdir()
        code, _, err = self.run_main(str(script))
        self.assertEqual(code, 0, err)
        job_id = self.mock.order[0]
        self.assertEqual((self.dir / f"locked-{job_id[4:12]}.mp3").read_bytes(), FAKE_MP3)
        self.assertFalse(list(self.dir.glob("*.part")))

    # -- utilitas --------------------------------------------------------------

    def test_format_helpers_and_url_warning(self):
        self.assertEqual(cl.fmt_duration(45), "45s")
        self.assertEqual(cl.fmt_duration(125), "2m05s")
        self.assertEqual(cl.fmt_duration(3725), "1j02m")
        self.assertEqual(cl.fmt_duration(None), "?")
        self.assertEqual(cl.format_progress(0, 4), "chunk 0/4 (0%) | sisa: menghitung...")
        self.assertEqual(cl.format_progress(1, 4, 60.0), "chunk 1/4 (25%) | berjalan 1m00s | sisa ~3m00s")
        self.assertEqual(cl.format_progress(2, 4, 100.0, 30.0), "chunk 2/4 (50%) | berjalan 1m40s | sisa ~30s")
        self.assertEqual(cl.format_progress(4, 4, 240.0, 0.0), "chunk 4/4 (100%) | berjalan 4m00s")
        self.assertEqual(cl.ServerClient("127.0.0.1:8000/").base, "http://127.0.0.1:8000")
        self.assertEqual(cl.ServerClient("").base, cl.DEFAULT_SERVER_URL)
        for bad in ("ftp://contoh", "http://", "http://host:abc", "http://host/?x=1"):
            with self.assertRaises(cl.UsageError, msg=bad):
                cl.ServerClient(bad)
        self.assertIsNone(cl.insecure_url_warning("http://127.0.0.1:8000"))
        self.assertIsNone(cl.insecure_url_warning("http://localhost:8000"))
        self.assertIsNone(cl.insecure_url_warning("http://[::1]:8000"))
        self.assertIsNone(cl.insecure_url_warning("https://tts.contoh.id"))
        self.assertIn("tunnel SSH", cl.insecure_url_warning("http://203.0.113.5:8000"))
        self.assertEqual(
            cl.describe_error({"status": "FAILED", "error": "RAM habis", "error_type": "internal_error"}),
            "[internal_error] RAM habis",
        )
        self.assertEqual(cl.describe_error({"status": "CANCELLED"}), "status CANCELLED")

    @unittest.skipUnless(HAVE_PARSER, "script_parser tidak tersedia")
    def test_preview(self):
        script = self.write("pv.txt", "[semangat] Harga Rp15.000! [jeda 1.2s] [serius] Selesai.")
        code, out, err = self.run_main(str(script), "--preview")
        self.assertEqual(code, 0, err)
        self.assertIn("semangat", out)
        self.assertIn("lima belas ribu rupiah", out)
        self.assertEqual(self.mock.requests, [])

    @unittest.skipUnless(HAVE_PARSER, "script_parser tidak tersedia")
    def test_preview_chunk_length_follows_server_env_rule(self):
        # Sama dengan server (pipeline.default_max_chars_per_chunk): MAX_CHARS_PER_CHUNK (60-600), lalu 120 bila
        # LOW_MEMORY aktif, lalu 200. Laptop: client dan server berbagi .env, jadi pratinjau = hasil server.
        import script_parser

        text = " ".join(f"Ini kalimat pendek nomor {n} untuk diuji." for n in range(1, 10))
        script = self.write("hemat.txt", text)

        def expected(max_chars: int) -> int:
            config = script_parser.ParserConfig(max_chars_per_chunk=max_chars)
            return script_parser.parse_tagged_script(text, config).chunk_count

        def preview_chunks(*extra: str, **env: str) -> int:
            with mock.patch.dict(os.environ, {"LOW_MEMORY": "", "MAX_CHARS_PER_CHUNK": "", **env}):
                code, out, err = self.run_main(str(script), "--preview", *extra)
            self.assertEqual(code, 0, err)
            return int(re.search(r"Total: \d+ segmen, (\d+) chunk", out).group(1))

        self.assertNotEqual(expected(120), expected(200), "teks uji harus membedakan 120 dan 200")
        self.assertEqual(preview_chunks(), expected(200))
        self.assertEqual(preview_chunks(LOW_MEMORY="1"), expected(120))
        self.assertEqual(preview_chunks(LOW_MEMORY="yes", MAX_CHARS_PER_CHUNK="150"), expected(150))
        self.assertEqual(preview_chunks(LOW_MEMORY="1", MAX_CHARS_PER_CHUNK="abc"), expected(120))
        self.assertEqual(preview_chunks("--option", "max_chars_per_chunk=200", LOW_MEMORY="1"), expected(200))
        self.assertEqual(self.mock.requests, [])
        for env, value in (({}, 200), ({"LOW_MEMORY": "on"}, 120), ({"LOW_MEMORY": "0"}, 200),
                           ({"LOW_MEMORY": "1", "MAX_CHARS_PER_CHUNK": "100.7"}, 100),
                           ({"MAX_CHARS_PER_CHUNK": "59"}, 200), ({"MAX_CHARS_PER_CHUNK": "601"}, 200),
                           ({"LOW_MEMORY": "1", "MAX_CHARS_PER_CHUNK": "inf"}, 120)):
            values = {"LOW_MEMORY": "", "MAX_CHARS_PER_CHUNK": "", **env}
            with self.subTest(env=env), mock.patch.dict(os.environ, values):
                self.assertEqual(cl.preview_max_chars(), value)


if __name__ == "__main__":
    unittest.main()
