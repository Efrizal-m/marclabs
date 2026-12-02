"""Uji client_local.py dengan server RunPod tiruan (stdlib only)."""

from __future__ import annotations

import argparse
import base64
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import client_local as cl  # noqa: E402

HAVE_PARSER = importlib.util.find_spec("script_parser") is not None
FAKE_MP3 = b"ID3\x04\x00fake-mp3-bytes-for-test"
API_KEY = "test-key"
ENDPOINT = "ep123"


class MockRunPod:
    """Server tiruan: /run -> IN_QUEUE, /status -> IN_PROGRESS -> COMPLETED/FAILED."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, dict]] = []
        self.jobs: dict[str, list[dict]] = {}
        self.counter = 0
        self.lock = threading.Lock()
        mock_server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # noqa: D401 - senyapkan log
                pass

            def _send(self, code: int, body: dict) -> None:
                data = json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _handle(self, method: str) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length)) if length else {}
                parsed = urllib.parse.urlparse(self.path)
                with mock_server.lock:
                    mock_server.requests.append((method, parsed.path, body))
                if self.headers.get("Authorization") != f"Bearer {API_KEY}":
                    return self._send(401, {"error": "unauthorized"})
                prefix = f"/v2/{ENDPOINT}"
                path = parsed.path[len(prefix):] if parsed.path.startswith(prefix) else parsed.path
                if method == "POST" and path == "/run":
                    job_id = mock_server.new_job(body)
                    return self._send(200, {"id": job_id, "status": "IN_QUEUE"})
                if method == "POST" and path == "/runsync":
                    job_id = mock_server.new_job(body)
                    name = body["input"].get("output_name")
                    if name == "slow":
                        return self._send(200, {"id": job_id, "status": "IN_PROGRESS"})
                    return self._send(200, mock_server.jobs[job_id][-1])
                if method == "GET" and path.startswith("/status/"):
                    job_id = path.split("/")[-1]
                    queue = mock_server.jobs.get(job_id)
                    if not queue:
                        return self._send(404, {"error": "not found"})
                    status = queue.pop(0) if len(queue) > 1 else queue[0]
                    return self._send(200, status)
                if method == "POST" and path.startswith("/cancel/"):
                    return self._send(200, {"id": path.split("/")[-1], "status": "CANCELLED"})
                if method == "GET" and path == "/health":
                    return self._send(200, {"jobs": {"inQueue": 0}, "workers": {"idle": 0, "running": 0}})
                return self._send(404, {"error": "unknown route"})

            def do_GET(self):  # noqa: N802
                self._handle("GET")

            def do_POST(self):  # noqa: N802
                self._handle("POST")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}/v2"

    def new_job(self, body: dict) -> str:
        with self.lock:
            self.counter += 1
            job_id = f"job-{self.counter}"
        job_input = body.get("input", {})
        name = job_input.get("output_name", "x")
        if name == "stuck":
            self.jobs[job_id] = [{"id": job_id, "status": "IN_QUEUE"}]
            return job_id
        if job_input.get("action"):
            final = {"id": job_id, "status": "COMPLETED", "executionTime": 500,
                     "output": {"status": "warm", "engine": {"engine": "fake"}}}
        elif name == "fail":
            final = {"id": job_id, "status": "FAILED", "executionTime": 100,
                     "error": json.dumps({"error_type": "<class 'RuntimeError'>", "error_message": "boom"})}
        else:
            final = {
                "id": job_id, "status": "COMPLETED", "delayTime": 1500, "executionTime": 12000,
                "output": {"status": "success", "audio_base64": base64.b64encode(FAKE_MP3).decode(),
                           "duration_sec": 5.0, "bitrate": "128k", "size_bytes": len(FAKE_MP3),
                           "stats": {"chunks": 2, "rtf": 0.4}, "warnings": ["contoh peringatan"],
                           "engine": {"load_sec": 20.0}, "worker": {"cold_start": True}},
            }
        self.jobs[job_id] = [
            {"id": job_id, "status": "IN_QUEUE"},
            {"id": job_id, "status": "IN_PROGRESS", "delayTime": 1500, "output": {"stage": "tts", "done": 1, "total": 2}},
            final,
        ]
        return job_id

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class ClientTest(unittest.TestCase):
    def setUp(self):
        self.mock = MockRunPod()
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.env = mock.patch.dict(os.environ, {
            "RUNPOD_API_KEY": API_KEY, "RUNPOD_ENDPOINT_ID": ENDPOINT, "RUNPOD_API_BASE": self.mock.base_url,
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

    def test_env_file_parsing(self):
        env = self.write(".env", "# komentar\nexport A=1\nB = \"dua tiga\"\nC='x # y'\nD=nilai # komentar\n\nRUSAK\n=kosong\n")
        self.assertEqual(cl.load_env_file(env), {"A": "1", "B": "dua tiga", "C": "x # y", "D": "nilai"})
        self.assertEqual(cl.load_env_file(self.dir / "tidak-ada.env"), {})

    def test_run_flow_writes_mp3(self):
        script = self.write("video01.txt", "[semangat] Halo semuanya! [jeda 1s] Mulai.")
        code, out, err = self.run_main(str(script), "--out-dir", str(self.dir / "hasil"))
        self.assertEqual(code, 0, err)
        self.assertEqual((self.dir / "hasil" / "video01.mp3").read_bytes(), FAKE_MP3)
        self.assertIn("SELESAI", out)
        self.assertIn("progres chunk 1/2", out)
        self.assertIn("contoh peringatan", out)
        methods = [(m, p.split("/")[-1] if "status" in p else p.rsplit("/", 1)[-1]) for m, p, _ in self.mock.requests]
        self.assertEqual(methods[0], ("POST", "run"))
        body = self.mock.requests[0][2]
        self.assertEqual(body["input"]["output_name"], "video01")
        self.assertEqual(body["input"]["options"]["max_output_mb"], 9.5)
        self.assertIn("[semangat]", body["input"]["script"])

    def test_multiple_files_submitted_before_polling(self):
        a = self.write("a.txt", "Satu.")
        b = self.write("b.txt", "Dua.")
        code, _, err = self.run_main(str(a), str(b))
        self.assertEqual(code, 0, err)
        kinds = ["run" if p.endswith("/run") else "status" for _, p, _ in self.mock.requests]
        self.assertEqual(kinds[:2], ["run", "run"])
        self.assertTrue((self.dir / "a.mp3").is_file() and (self.dir / "b.mp3").is_file())

    def test_failed_job(self):
        script = self.write("fail.txt", "Halo.")
        code, _, err = self.run_main(str(script))
        self.assertEqual(code, 1)
        self.assertIn("boom", err)
        self.assertFalse((self.dir / "fail.mp3").exists())

    def test_runsync_direct_and_fallback(self):
        quick = self.write("cepat.txt", "Halo.")
        code, _, err = self.run_main(str(quick), "--mode", "runsync")
        self.assertEqual(code, 0, err)
        self.assertTrue((self.dir / "cepat.mp3").is_file())
        run_body = next(b for m, p, b in self.mock.requests if p.endswith("/runsync"))
        self.assertEqual(run_body["input"]["options"]["max_output_mb"], 19.0)
        slow = self.write("slow.txt", "Halo lambat.")
        code, _, err = self.run_main(str(slow), "--mode", "runsync")
        self.assertEqual(code, 0, err)
        self.assertTrue((self.dir / "slow.mp3").is_file())
        self.assertTrue(any("/status/" in p for _, p, _ in self.mock.requests))

    def test_payload_size_guard(self):
        huge = self.write("besar.txt", "a" * (11 * 1024 * 1024))
        code, _, err = self.run_main(str(huge))
        self.assertEqual(code, 1)
        self.assertIn("melebihi batas", err)
        self.assertFalse(any(p.endswith("/run") for _, p, _ in self.mock.requests))

    def test_json_segments_and_save_meta(self):
        seg = self.write("seg.json", json.dumps({"segments": [{"text": "Halo.", "emotion": "santai"}],
                                                   "options": {"mp3_bitrate": "64k"}}))
        code, _, err = self.run_main(str(seg), "--save-meta")
        self.assertEqual(code, 0, err)
        body = self.mock.requests[0][2]["input"]
        self.assertEqual(body["segments"][0]["emotion"], "santai")
        self.assertEqual(body["options"]["mp3_bitrate"], "64k")
        meta = json.loads((self.dir / "seg.meta.json").read_text(encoding="utf-8"))
        self.assertNotIn("audio_base64", meta)
        self.assertTrue((self.dir / "seg.json").is_file())
        listed = self.write("list.json", json.dumps([{"text": "Satu."}]))
        code, _, err = self.run_main(str(listed))
        self.assertEqual(code, 0, err)

    def test_option_precedence(self):
        path = self.write("p.json", json.dumps({"script": "Halo.", "options": {"mp3_bitrate": "64k", "crossfade_ms": 20}}))
        args = cl.build_arg_parser().parse_args([str(path), "--bitrate", "48k", "--lufs", "off", "--option", "seed=5",
                                                 "--option", "clone_mode=reference"])
        args.mode = "run"
        with mock.patch.dict(os.environ, {"TTS_MP3_BITRATE": "96k", "TTS_CROSSFADE_MS": "40"}):
            job_input = cl.build_job_input(path, args)
        options = job_input["options"]
        self.assertEqual(options["mp3_bitrate"], "48k")
        self.assertEqual(options["crossfade_ms"], 20)
        self.assertIsNone(options["target_lufs"])
        self.assertEqual(options["seed"], 5)
        self.assertEqual(options["clone_mode"], "reference")

    def test_keyboard_interrupt_cancels(self):
        client = cl.RunPodClient(API_KEY, ENDPOINT, self.mock.base_url)
        job_id = client.run({"input": {"script": "Halo.", "output_name": "x"}})["id"]
        jobs = [{"name": "x", "id": job_id, "out": self.dir / "x.mp3"}]
        args = argparse.Namespace(timeout=60, poll_interval=0, verbose=False, save_meta=False)

        def interrupt(_seconds):
            raise KeyboardInterrupt

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                cl.poll_jobs(client, jobs, args, sleep=interrupt)
        self.assertTrue(any(p.endswith(f"/cancel/{job_id}") for _, p, _ in self.mock.requests))

    def test_action_health_and_auth(self):
        code, out, err = self.run_main("--action", "warmup")
        self.assertEqual(code, 0, err)
        self.assertIn("warm", out)
        code, out, _ = self.run_main("--endpoint-health")
        self.assertEqual(code, 0)
        self.assertIn("workers", out)
        with mock.patch.dict(os.environ, {"RUNPOD_API_KEY": "salah"}):
            script = self.write("auth.txt", "Halo.")
            code, _, err = self.run_main(str(script))
        self.assertEqual(code, 1)
        self.assertIn("401", err)

    def test_usage_errors(self):
        with mock.patch.dict(os.environ, {"RUNPOD_API_KEY": "", "RUNPOD_ENDPOINT_ID": ""}):
            script = self.write("x.txt", "Halo.")
            code, _, err = self.run_main(str(script))
        self.assertEqual(code, 2)
        self.assertIn("RUNPOD_API_KEY", err)
        a, b = self.write("a1.txt", "a"), self.write("b1.txt", "b")
        code, _, _ = self.run_main(str(a), str(b), "-o", str(self.dir / "x.mp3"))
        self.assertEqual(code, 2)

    def test_utf16_scripts_and_env_parsing(self):
        script = self.dir / "utf16.txt"
        script.write_bytes("[semangat] Halo semuanya, ini tes.".encode("utf-16"))
        code, _, err = self.run_main(str(script))
        self.assertEqual(code, 0, err)
        self.assertEqual(self.mock.requests[0][2]["input"]["script"], "[semangat] Halo semuanya, ini tes.")
        no_bom = self.dir / "nobom.txt"
        no_bom.write_bytes("Halo.".encode("utf-16-le"))
        code, _, err = self.run_main(str(no_bom))
        self.assertEqual(code, 2)
        self.assertIn("UTF-16", err)
        env = self.write("quoted.env", 'RUNPOD_ENDPOINT_ID="abc123" # endpoint saya\nX=\'a b\'  # komentar\n')
        self.assertEqual(cl.load_env_file(env), {"RUNPOD_ENDPOINT_ID": "abc123", "X": "a b"})
        with mock.patch.dict(os.environ, {"TTS_TIMEOUT": "30m"}):
            code, _, err = self.run_main(str(self.write("t.txt", "Halo.")))
        self.assertEqual(code, 2)
        self.assertIn("TTS_TIMEOUT", err)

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
        self.assertEqual((self.dir / "locked-job-1.mp3").read_bytes(), FAKE_MP3)

    def test_ctrl_c_during_submission_cancels_sent_jobs(self):
        class InterruptingClient(cl.RunPodClient):
            calls = 0

            def run(self, payload):
                InterruptingClient.calls += 1
                if InterruptingClient.calls == 2:
                    raise KeyboardInterrupt
                return super().run(payload)

        client = InterruptingClient(API_KEY, ENDPOINT, self.mock.base_url)
        jobs = [
            {"name": "a", "out": self.dir / "a.mp3", "payload": {"input": {"script": "Satu.", "output_name": "a"}}},
            {"name": "b", "out": self.dir / "b.mp3", "payload": {"input": {"script": "Dua.", "output_name": "b"}}},
        ]
        args = argparse.Namespace(timeout=60, poll_interval=0, verbose=False, save_meta=False)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                cl.run_async(client, jobs, args)
        self.assertTrue(any(p.endswith("/cancel/job-1") for _, p, _ in self.mock.requests))

    def test_stalled_queue_is_cancelled(self):
        client = cl.RunPodClient(API_KEY, ENDPOINT, self.mock.base_url)
        job_id = client.run({"input": {"script": "x", "output_name": "stuck"}})["id"]
        jobs = [{"name": "stuck", "id": job_id, "out": self.dir / "stuck.mp3"}]
        args = argparse.Namespace(timeout=5, poll_interval=0, verbose=False, save_meta=False)
        ticks = [0.0]

        def clock():
            ticks[0] += 1.0
            return ticks[0]

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            cl.poll_jobs(client, jobs, args, sleep=lambda _s: None, clock=clock)
        self.assertTrue(jobs[0]["done"])
        self.assertFalse(jobs[0].get("ok"))
        self.assertTrue(any(p.endswith(f"/cancel/{job_id}") for _, p, _ in self.mock.requests))

    @unittest.skipUnless(HAVE_PARSER, "script_parser tidak tersedia")
    def test_preview(self):
        script = self.write("pv.txt", "[semangat] Harga Rp15.000! [jeda 1.2s] [serius] Selesai.")
        code, out, err = self.run_main(str(script), "--preview")
        self.assertEqual(code, 0, err)
        self.assertIn("semangat", out)
        self.assertIn("lima belas ribu rupiah", out)
        self.assertEqual(self.mock.requests, [])


if __name__ == "__main__":
    unittest.main()
