"""Tes layer MCP dengan Runpod palsu (tanpa GPU, tanpa biaya). Jalankan: pytest -q (dari folder handler/)."""

from __future__ import annotations

import asyncio
import base64
import errno
import json
import re
import sqlite3
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest

from marclabs_mcp import jobs as jobs_module
from marclabs_mcp.config import ConfigError, load_config
from marclabs_mcp.jobs import OPTION_SPECS, JobService
from marclabs_mcp.runpod_client import RunpodClient, RunpodError
from marclabs_mcp.server import create_app

TOKEN = "t" * 40
SECRET = "w" * 32
FAKE_MP3 = b"ID3" + b"\x03\x00\x00\x00\x00\x00\x00" + b"\xff\xfb\x90\x00" * 64
HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
INIT = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "pytest", "version": "0"}}


class FakeRunpod:
    """Meniru api.runpod.ai/v2/<endpoint>/... secukupnya."""

    def __init__(self, run_delay: float = 0.0) -> None:
        self.calls: list[tuple[str, str, Any]] = []
        self.counter = 0
        self.run_delay = run_delay
        self.status_payloads: dict[str, dict[str, Any]] = {}
        self.status_codes: dict[str, int] = {}
        self.run_errors: dict[int, Exception] = {}       # nomor panggilan /run -> exception
        self.status_failures: dict[str, int] = {}        # job_id -> jumlah balasan 503 sebelum normal

    async def handler(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer rpa_test_key_0000000000000000"
        path = request.url.path
        body = json.loads(request.content) if request.content else None
        self.calls.append((request.method, path, body))
        if path.endswith("/run"):
            if self.run_delay:
                await asyncio.sleep(self.run_delay)
            self.counter += 1
            if self.counter in self.run_errors:
                raise self.run_errors[self.counter]
            return httpx.Response(200, json={"id": f"job-{self.counter:04d}", "status": "IN_QUEUE"})
        if "/status/" in path:
            job_id = path.rsplit("/", 1)[-1]
            if self.status_failures.get(job_id, 0) > 0:
                self.status_failures[job_id] -= 1
                return httpx.Response(503, json={"error": "sibuk"})
            if job_id in self.status_codes:
                return httpx.Response(self.status_codes[job_id], json={"error": "not found"})
            return httpx.Response(200, json=self.status_payloads.get(job_id, {"id": job_id, "status": "IN_QUEUE"}))
        if "/cancel/" in path:
            return httpx.Response(200, json={"id": path.rsplit("/", 1)[-1], "status": "CANCELLED"})
        if path.endswith("/health"):
            return httpx.Response(200, json={"jobs": {"inQueue": 0}, "workers": {"running": 0}})
        return httpx.Response(404, json={"error": "unknown"})

    def runs(self) -> list[Any]:
        return [body for method, path, body in self.calls if path.endswith("/run")]

    def status_calls(self, job_id: str) -> int:
        return sum(1 for method, path, body in self.calls if path.endswith(f"/status/{job_id}"))


def completed_payload(job_id: str, name: str = "ep01") -> dict[str, Any]:
    return {
        "id": job_id,
        "status": "COMPLETED",
        "delayTime": 1500,
        "executionTime": 12000,
        "output": {
            "status": "success",
            "output_name": name,
            "audio_base64": base64.b64encode(FAKE_MP3).decode(),
            "duration_sec": 3.2,
            "bitrate": "128k",
            "warnings": [],
            "stats": {"voices_used": ["default"]},
            "segments": [{"index": 0, "emotion": "default", "voice": "default", "start_sec": 0, "end_sec": 3.2,
                          "text": "Halo semuanya."}],
        },
    }


def make_env(tmp_path: Path, **extra: str) -> dict[str, str]:
    env = {
        "RUNPOD_API_KEY": "rpa_test_key_0000000000000000",
        "RUNPOD_ENDPOINT_ID": "bz6nkxluehwer0",
        "MCP_AUTH_TOKEN": TOKEN,
        "PUBLIC_BASE_URL": "https://tts.example.com",
        "WEBHOOK_SECRET": SECRET,
        "DATA_DIR": str(tmp_path / "data"),
        "POLL_INTERVAL_SEC": "600",
    }
    env.update(extra)
    return env


@asynccontextmanager
async def make_ctx(tmp_path: Path, run_delay: float = 0.0, **extra: str):
    """Lifespan dibuka & ditutup di task yang sama (syarat task group anyio milik SDK MCP)."""
    fake = FakeRunpod(run_delay)
    cfg = load_config(make_env(tmp_path, **extra))
    service = JobService(cfg, runpod=RunpodClient(cfg, transport=httpx.MockTransport(fake.handler)))
    service.webhook_retry_delays = (0, 0.01, 0.01)
    app = create_app(cfg, service)
    async with app.starlette_app.router.lifespan_context(app.starlette_app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://tts.example.com") as c:
            yield c, fake, service, cfg


async def rpc(client: httpx.AsyncClient, method: str, params: dict[str, Any] | None = None,
              path: str = "/mcp", auth: bool = True) -> httpx.Response:
    headers = dict(HEADERS)
    if auth:
        headers["Authorization"] = f"Bearer {TOKEN}"
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
    return await client.post(path, headers=headers, json=body)


async def call_tool(client: httpx.AsyncClient, name: str, arguments: dict[str, Any]) -> tuple[bool, Any]:
    resp = await rpc(client, "tools/call", {"name": name, "arguments": arguments})
    assert resp.status_code == 200, resp.text
    result = resp.json()["result"]
    text = result["content"][0]["text"]
    try:
        data = json.loads(text)
    except ValueError:
        data = text
    return bool(result.get("isError")), data


# ----------------------------------------------------------------------------- auth & protokol
async def test_auth_header_path_and_rejections(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, *_):
        denied = await rpc(client, "initialize", INIT, auth=False)
        assert denied.status_code == 401 and "www-authenticate" not in denied.headers  # jangan picu OAuth
        for path in ("/.well-known/oauth-protected-resource", "/.well-known/oauth-protected-resource/mcp",
                     "/.well-known/oauth-authorization-server", "/.well-known/oauth-authorization-server/mcp",
                     "/.well-known/openid-configuration"):
            assert (await client.get(path)).status_code == 404
        ok = await rpc(client, "initialize", INIT)
        assert ok.status_code == 200 and ok.json()["result"]["serverInfo"]["name"] == "marclabs-tts"
        assert (await rpc(client, "initialize", INIT, path="/mcp/")).status_code == 200  # tanpa redirect
        assert (await rpc(client, "initialize", INIT, path=f"/mcp/{TOKEN}", auth=False)).status_code == 200
        assert (await rpc(client, "initialize", INIT, path="/mcp/salah-token", auth=False)).status_code == 404
        for header in ("X-API-Key", "X-Auth-Token"):
            alt = await client.post("/mcp", headers={**HEADERS, header: TOKEN},
                                    json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": INIT})
            assert alt.status_code == 200, header
        health = await client.get("/healthz")
        assert health.status_code == 200 and health.json()["ok"] is True


async def test_tools_list_and_preview_is_free(tmp_path: Path):
    async with make_ctx(tmp_path, KNOWN_VOICES="default,santai,semangat,serius") as (client, fake, *_):
        resp = await rpc(client, "tools/list")
        tools = {tool["name"]: tool for tool in resp.json()["result"]["tools"]}
        assert {"preview_script", "generate_voiceover", "generate_voiceover_batch", "get_voiceover",
                "list_voiceovers", "cancel_voiceover", "endpoint_status", "list_voices", "refresh_voices"} <= set(tools)
        assert tools["list_voices"]["annotations"]["readOnlyHint"] is True
        assert tools["refresh_voices"]["annotations"]["readOnlyHint"] is False  # memicu GPU
        assert all(re.fullmatch(r"[a-z0-9_-]{1,64}", name) for name in tools)
        is_error, data = await call_tool(client, "preview_script", {
            "script": "[semangat] Harga GPU 16GB cuma Rp15.000 per jam! [jeda 1s] [pelan] Tenang dulu.",
        })
        assert not is_error and data["jumlah_segmen"] >= 2
        spoken = " ".join(" ".join(seg["teks_tts"]) for seg in data["segmen"])
        assert "lima belas ribu rupiah" in spoken and "ji pi yu" in spoken  # normalisasi + leksikon lokal
        assert any("pelan" in w for w in data["peringatan"])  # pelan tidak ada di KNOWN_VOICES tes ini
        assert fake.calls == []  # preview tidak menyentuh Runpod


async def test_list_voices_is_local_and_includes_pelan(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, *_):
        _, voices = await call_tool(client, "list_voices", {})
        assert voices["suara"] == ["default", "santai", "semangat", "serius", "pelan"]
        assert fake.calls == []


# ----------------------------------------------------------------------------- alur utama
async def test_generate_webhook_download_flow(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, service, cfg):
        is_error, sent = await call_tool(client, "generate_voiceover", {"script": "Halo semuanya.", "output_name": "ep 01!"})
        assert not is_error and sent["job_id"] == "job-0001" and sent["output_name"] == "ep-01"
        method, path, body = fake.calls[0]
        assert body["webhook"] == f"https://tts.example.com/runpod/webhook/{SECRET}"
        assert body["input"] == {"script": "Halo semuanya.", "output_name": "ep-01", "options": {"max_output_mb": 9.5}}
        assert body["policy"] == {"executionTimeout": 600_000}  # naskah pendek: tetap 600 s

        assert (await client.post("/runpod/webhook/salah", json=completed_payload("job-0001"))).status_code == 404
        fake.status_codes["job-9999"] = 404
        unknown = await client.post(f"/runpod/webhook/{SECRET}", json={"id": "job-9999", "status": "COMPLETED"})
        assert unknown.status_code == 200 and unknown.json()["result"] == "checking"
        await service.drain()
        assert service.store.get("job-9999") is None  # bukan milik endpoint ini -> tidak dicatat

        # Webhook hanya pemicu: hasil resmi diambil dari GET /status Runpod.
        fake.status_payloads["job-0001"] = completed_payload("job-0001", "ep-01")
        hook = await client.post(f"/runpod/webhook/{SECRET}", json={"id": "job-0001", "status": "COMPLETED"})
        assert hook.status_code == 200 and hook.json()["result"] == "accepted"
        await service.drain()
        assert service.store.get("job-0001")["source"] == "webhook"
        again = await client.post(f"/runpod/webhook/{SECRET}", json={"id": "job-0001", "status": "COMPLETED"})
        assert again.json()["result"] == "done"  # idempoten

        is_error, info = await call_tool(client, "get_voiceover", {"job_id": "job-0001", "wait_seconds": 0,
                                                                  "include_timeline": True})
        assert not is_error and info["status"] == "COMPLETED"
        assert info["download_url"].startswith("https://tts.example.com/files/") and info["download_url"].endswith("/ep-01.mp3")
        assert info["timeline"][0]["teks"] == "Halo semuanya."
        assert info["biaya_eksekusi_gpu_usd"] == round(12 * cfg.gpu_price_per_sec, 4)

        download = await client.get(info["download_url"].replace("https://tts.example.com", ""))
        assert download.status_code == 200 and download.content == FAKE_MP3
        assert download.headers["content-type"] == "audio/mpeg"
        assert download.headers["content-disposition"].startswith("attachment")
        inline = await client.get(info["play_url"].replace("https://tts.example.com", ""))
        assert inline.headers["content-disposition"].startswith("inline")
        token = info["download_url"].split("/files/")[1].split("/")[0]
        assert (await client.get(f"/files/{token}/lain.mp3")).status_code == 404
        assert (await client.get("/files/../../etc/passwd")).status_code == 404

        _, listing = await call_tool(client, "list_voiceovers", {"limit": 5})
        assert listing["jobs"][0]["download_url"] == info["download_url"]


async def test_large_webhook_body_and_fallback_parse(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, service, cfg):
        _, sent = await call_tool(client, "generate_voiceover", {"script": "Besar."})
        job_id = sent["job_id"]
        fake.status_payloads[job_id] = completed_payload(job_id, sent["output_name"])
        # Bentuk asli Runpod (kunci urut alfabet) dengan output besar: id dibaca tanpa parse penuh.
        big = ('{"delayTime":1,"executionTime":2,"id":"%s","input":{"script":"x"},"output":{"audio_base64":"%s"},'
               '"status":"COMPLETED","webhook":"x"}' % (job_id, "A" * 3_000_000))
        resp = await client.post(f"/runpod/webhook/{SECRET}", content=big, headers={"Content-Type": "application/json"})
        assert resp.json()["result"] == "accepted"
        await service.drain()
        assert service.store.get(job_id)["status"] == "COMPLETED"
        # id tidak di awal body -> jatuh ke parse JSON biasa
        _, other = await call_tool(client, "generate_voiceover", {"script": "Lain."})
        padded = json.dumps({"pad": "y" * 70_000, "id": other["job_id"], "status": "IN_PROGRESS"})
        resp = await client.post(f"/runpod/webhook/{SECRET}", content=padded)
        assert resp.json()["result"] == "accepted"
        assert (await client.post(f"/runpod/webhook/{SECRET}", content=b"bukan json")).status_code == 400
        too_big = b"{" + b" " * (16 * 1024 * 1024 + 10) + b"}"
        assert (await client.post(f"/runpod/webhook/{SECRET}", content=too_big)).status_code == 413


async def test_poll_fallback_and_failed_job(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, *_):
        _, a = await call_tool(client, "generate_voiceover", {"script": "Satu."})
        _, b = await call_tool(client, "generate_voiceover", {"script": "Dua."})
        fake.status_payloads[a["job_id"]] = completed_payload(a["job_id"], a["output_name"])
        fake.status_payloads[b["job_id"]] = {"id": b["job_id"], "status": "TIMED_OUT", "error": "executionTimeout exceeded"}
        _, done = await call_tool(client, "get_voiceover", {"job_id": a["job_id"], "wait_seconds": 1})
        assert done["status"] == "COMPLETED" and "download_url" in done
        _, failed = await call_tool(client, "get_voiceover", {"job_id": b["job_id"], "wait_seconds": 1})
        assert failed["status"] == "TIMED_OUT" and "executionTimeout" in failed["error"]
        is_error, unknown = await call_tool(client, "get_voiceover", {"job_id": "tidak-ada"})
        assert is_error and "tidak dikenal" in unknown


async def test_batch_validates_everything_first(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, *_):
        is_error, msg = await call_tool(client, "generate_voiceover_batch", {"items": [
            {"script": "Valid.", "output_name": "a"}, {"script": "   ", "output_name": "b"},
        ]})
        assert is_error and "#2" in msg and fake.runs() == []
        is_error, data = await call_tool(client, "generate_voiceover_batch", {"items": [
            {"script": "Satu.", "output_name": "a"}, {"script": "Dua."}, {"script": "Tiga.", "output_name": "c"},
        ]})
        assert not is_error and data["terkirim"] == 3 and len(fake.runs()) == 3
        assert data["jobs"][1]["output_name"].startswith("voiceover-")


async def test_options_checked_before_spending(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, *_):
        bad_options = [
            ({"speed": 2}, "speed"),
            ({"mp3_bitrate": "320k"}, "mp3_bitrate"),
            ({"cfg_value": 5}, "cfg_value"),
            ({"inference_timesteps": 99}, "inference_timesteps"),
            ({"seed": -3}, "seed"),
            ({"trim_silence": "ya"}, "trim_silence"),
            ({"clone_mode": "nonsense"}, "clone_mode"),
            ({"output_sample_rate": 12345}, "output_sample_rate"),
            ({"max_output_mb": 19.5}, "/run"),
            ({"lexicon": {f"k{i}": "v" for i in range(201)}}, "200 entri"),
            ({"lexicon": {"zq": "x" * 300}}, "256"),
        ]
        for options, expected in bad_options:
            is_error, msg = await call_tool(client, "generate_voiceover", {"script": "Halo.", "options": options})
            assert is_error and expected in msg, (options, msg)
        is_error, msg = await call_tool(client, "preview_script", {"script": "Halo.", "options": {"cfg_value": 9}})
        assert is_error and "cfg_value" in msg
        is_error, msg = await call_tool(client, "generate_voiceover", {"script": "x" * 20001})
        assert is_error and "20000" in msg
        assert fake.runs() == []
        _, long_job = await call_tool(client, "generate_voiceover", {"script": "Kalimat panjang sekali. " * 250})
        assert 600_000 < fake.runs()[-1]["policy"]["executionTimeout"] <= 1_800_000  # naskah panjang: dinaikkan
        fake.calls.clear()
        is_error, _ = await call_tool(client, "generate_voiceover", {"script": "Halo.",
                                                                    "options": {"mp3_bitrate": "64K", "seed": 7}})
        assert not is_error and fake.runs()[0]["input"]["options"] == {"mp3_bitrate": "64k", "seed": 7, "max_output_mb": 9.5}


async def test_worker_limits_after_normalisation(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, *_):
        numbers = "Saldo Rp1.234.567.890 naik 87,5% pada 17/08/2025. " * 330  # pendek, tapi panjang setelah dieja
        assert len(numbers) < 20000
        is_error, msg = await call_tool(client, "generate_voiceover", {"script": numbers})
        assert is_error and "normalisasi" in msg
        is_error, msg = await call_tool(client, "preview_script", {"script": numbers})
        assert is_error and "normalisasi" in msg
        prose = "Kalimat panjang sekali. " * 800  # < 20.000 karakter, tetapi audio melewati batas output 9,5 MB
        is_error, msg = await call_tool(client, "generate_voiceover", {"script": prose})
        assert is_error and "terlalu panjang" in msg
        is_error, preview = await call_tool(client, "preview_script", {"script": prose})
        assert not is_error and any("AKAN DITOLAK" in w for w in preview["peringatan"])
        assert fake.runs() == []


async def test_pending_cap_holds_under_concurrency(tmp_path: Path):
    async with make_ctx(tmp_path, run_delay=0.05, MAX_PENDING_JOBS="3") as (client, fake, service, cfg):
        results = await asyncio.gather(*[
            call_tool(client, "generate_voiceover", {"script": f"Naskah {i}."}) for i in range(10)
        ])
        accepted = [r for is_error, r in results if not is_error]
        assert len(accepted) == 3 and len(fake.runs()) == 3
        is_error, msg = await call_tool(client, "generate_voiceover_batch", {"items": [{"script": "a."}]})
        assert is_error and "Batas 3" in msg
        is_error, msg = await call_tool(client, "refresh_voices", {})
        assert is_error and "Batas 3" in msg


async def test_refresh_voices_reuses_the_same_job(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(jobs_module, "VOICES_REFRESH_BUDGET_SEC", 1.5)
    async with make_ctx(tmp_path) as (client, fake, service, cfg):
        _, first = await call_tool(client, "refresh_voices", {})
        _, second = await call_tool(client, "refresh_voices", {})
        assert first["job_id"] == second["job_id"] and len(fake.runs()) == 1
        assert fake.runs()[0] == {"input": {"action": "list_voices"}}
        fake.status_payloads[first["job_id"]] = {
            "id": first["job_id"], "status": "COMPLETED",
            "output": {"status": "ok", "voices": [{"name": "default", "duration_sec": 11.99, "has_transcript": True,
                                                    "transcript": "Halo.", "warnings": []}], "warnings": []},
        }
        _, third = await call_tool(client, "refresh_voices", {})
        assert third["suara"][0]["nama"] == "default" and len(fake.runs()) == 1
        assert service._reserved == 0  # reservasi dilepas


async def test_storage_error_keeps_job_pending(tmp_path: Path, monkeypatch):
    async with make_ctx(tmp_path) as (client, fake, service, cfg):
        _, sent = await call_tool(client, "generate_voiceover", {"script": "Disk penuh."})
        job_id = sent["job_id"]
        fake.status_payloads[job_id] = completed_payload(job_id, sent["output_name"])
        original = Path.write_bytes

        def no_space(self, data):  # simulasikan disk penuh di tengah penulisan
            original(self, data[: len(data) // 2])
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(Path, "write_bytes", no_space)
        is_error, info = await call_tool(client, "get_voiceover", {"job_id": job_id, "wait_seconds": 0})
        assert not is_error and info["status"] in ("IN_QUEUE", "IN_PROGRESS")  # tetap tertunda, bukan FAILED
        assert "disk" in info["error"]
        assert list(cfg.audio_dir.iterdir()) == []  # tidak ada folder yatim
        monkeypatch.setattr(Path, "write_bytes", original)
        _, info = await call_tool(client, "get_voiceover", {"job_id": job_id, "wait_seconds": 0})
        assert info["status"] == "COMPLETED" and "download_url" in info


async def test_orphaned_job_is_adopted_from_webhook(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, service, cfg):
        orphan = "abcd1234-orphan-e2"
        payload = completed_payload(orphan, "ep-hilang")
        payload["input"] = {"script": "Respons hilang.", "output_name": "ep-hilang"}
        fake.status_payloads[orphan] = payload
        resp = await client.post(f"/runpod/webhook/{SECRET}", json={"id": orphan, "status": "COMPLETED"})
        assert resp.json()["result"] == "checking"
        await service.drain()
        row = service.store.get(orphan)
        assert row and row["status"] == "COMPLETED" and row["output_name"] == "ep-hilang"
        again = await client.post(f"/runpod/webhook/{SECRET}", json={"id": orphan, "status": "COMPLETED"})
        assert again.json()["result"] == "done"


async def test_cancel_and_health(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, *_):
        _, sent = await call_tool(client, "generate_voiceover", {"script": "Batal saja."})
        _, cancelled = await call_tool(client, "cancel_voiceover", {"job_id": sent["job_id"]})
        assert cancelled["status"] == "CANCELLED"
        _, health = await call_tool(client, "endpoint_status", {})
        assert health["runpod"]["workers"]["running"] == 0


async def test_expired_result_and_cleanup(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, service, cfg):
        _, sent = await call_tool(client, "generate_voiceover", {"script": "Lama sekali."})
        job_id = sent["job_id"]
        service.store._db.execute("UPDATE jobs SET created_at = ? WHERE job_id = ?", (time.time() - 3600, job_id))
        fake.status_codes[job_id] = 404
        _, info = await call_tool(client, "get_voiceover", {"job_id": job_id, "wait_seconds": 0})
        assert info["status"] == "EXPIRED"

        _, other = await call_tool(client, "generate_voiceover", {"script": "Simpan."})
        fake.status_payloads[other["job_id"]] = completed_payload(other["job_id"], other["output_name"])
        await client.post(f"/runpod/webhook/{SECRET}", json={"id": other["job_id"], "status": "COMPLETED"})
        await service.drain()
        row = service.store.get(other["job_id"])
        folder = cfg.audio_dir / row["file_token"]
        assert folder.is_dir()
        assert service.cleanup_files(now=time.time() + 15 * 86400) == 1
        assert not folder.exists()
        _, after = await call_tool(client, "get_voiceover", {"job_id": other["job_id"], "wait_seconds": 0})
        assert "download_url" not in after and "dihapus" in after["catatan"]


async def test_completed_without_audio_becomes_failed(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, service, cfg):
        _, sent = await call_tool(client, "generate_voiceover", {"script": "Tanpa audio."})
        bad = {"id": sent["job_id"], "status": "COMPLETED", "output": {"status": "success", "audio_base64": "!!bukan"}}
        fake.status_payloads[sent["job_id"]] = bad
        await client.post(f"/runpod/webhook/{SECRET}", json={"id": sent["job_id"], "status": "COMPLETED"})
        await service.drain()
        assert service.store.get(sent["job_id"])["status"] == "FAILED"


async def test_forged_webhook_is_not_trusted(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, service, cfg):
        _, sent = await call_tool(client, "generate_voiceover", {"script": "Asli."})
        job_id = sent["job_id"]
        fake.status_payloads[job_id] = {"id": job_id, "status": "IN_PROGRESS"}
        forged = completed_payload(job_id, "palsu")
        forged["output"]["audio_base64"] = base64.b64encode(b"ID3" + b"\x00" * 32 + b"isi-palsu").decode()
        resp = await client.post(f"/runpod/webhook/{SECRET}", json=forged)
        assert resp.json()["result"] == "accepted"
        await service.drain()
        row = service.store.get(job_id)
        assert row["status"] == "IN_PROGRESS" and row["file_token"] is None  # isi webhook tidak dipakai
        fake.status_payloads[job_id] = completed_payload(job_id, sent["output_name"])
        _, info = await call_tool(client, "get_voiceover", {"job_id": job_id, "wait_seconds": 1})
        assert info["status"] == "COMPLETED"
        audio = await client.get(info["download_url"].replace("https://tts.example.com", ""))
        assert audio.content == FAKE_MP3  # yang tersimpan adalah hasil resmi dari /status


async def test_status_retries_respect_deadline(tmp_path: Path):
    calls = []

    def always_timeout(request: httpx.Request) -> httpx.Response:
        calls.append(time.monotonic())
        raise httpx.ReadTimeout("lambat", request=request)

    cfg = load_config(make_env(tmp_path))
    client = RunpodClient(cfg, transport=httpx.MockTransport(always_timeout))
    start = time.monotonic()
    with pytest.raises(RunpodError) as info:
        await client.status("job-0001", deadline=start + 2.5)
    assert time.monotonic() - start < 2.5 and "Batas waktu" in str(info.value)
    await client.aclose()


# ----------------------------------------------------------------------------- konfigurasi & sinkronisasi
def test_config_validation(tmp_path: Path):
    with pytest.raises(ConfigError):
        load_config(make_env(tmp_path, MCP_AUTH_TOKEN="pendek"))
    with pytest.raises(ConfigError):
        load_config(make_env(tmp_path, PUBLIC_BASE_URL="http://203.0.113.7"))
    with pytest.raises(ConfigError):
        load_config(make_env(tmp_path, WEBHOOK_SECRET=""))
    cfg = load_config(make_env(tmp_path, USE_WEBHOOK="false", WEBHOOK_SECRET=""))
    assert cfg.webhook_url is None
    local = load_config(make_env(tmp_path, PUBLIC_BASE_URL="http://127.0.0.1:8787"))
    assert local.use_webhook is False


WORKER = Path(__file__).resolve().parents[2] / "gpu"


def test_vendored_parser_matches_worker():
    worker = WORKER / "script_parser.py"
    if not worker.is_file():
        pytest.skip("folder gpu/ tidak ada (mis. di VPS)")
    here = Path(__file__).resolve().parents[1]
    assert (here / "marclabs_mcp" / "script_parser.py").read_bytes() == worker.read_bytes(), (
        "Salin ulang gpu/script_parser.py ke handler/marclabs_mcp/script_parser.py"
    )


def test_option_specs_match_worker():
    handler = WORKER / "handler.py"
    if not handler.is_file():
        pytest.skip("folder gpu/ tidak ada (mis. di VPS)")
    source = handler.read_text(encoding="utf-8")
    body = source[source.index("def _option_specs"):source.index("def _is_int")]
    worker_specs = dict(re.findall(r'"(\w+)": \("(\w+)"', body))
    assert set(worker_specs) == set(OPTION_SPECS), "Opsi worker berubah: perbarui OPTION_SPECS di jobs.py"
    assert {k: v[0] for k, v in OPTION_SPECS.items()} == worker_specs
    for key, low, high in re.findall(r'"(\w+)": \("(?:int|int_or_null|number|number_or_null)", ([^,]+), ([^,]+),', body):
        if key == "max_output_mb":
            continue  # sengaja dibatasi 9,5 di server ini (/run)
        assert (OPTION_SPECS[key][1], OPTION_SPECS[key][2]) == (eval(low), eval(high)), key  # noqa: S307


# ----------------------------------------------------------------------------- perbaikan putaran kedua
async def test_refresh_voices_concurrent_calls_share_one_job(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(jobs_module, "VOICES_REFRESH_BUDGET_SEC", 1.5)
    async with make_ctx(tmp_path, run_delay=0.1) as (client, fake, service, cfg):
        results = await asyncio.gather(*[call_tool(client, "refresh_voices", {}) for _ in range(3)])
        ids = {r[1]["job_id"] for r in results}
        assert len(ids) == 1 and len(fake.runs()) == 1 and service._reserved == 1
        job_id = ids.pop()
        fake.status_payloads[job_id] = {"id": job_id, "status": "COMPLETED", "output": {"voices": [], "warnings": []}}
        await call_tool(client, "refresh_voices", {})
        assert service._reserved == 0


async def test_duplicate_webhooks_are_coalesced(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, service, cfg):
        service.webhook_retry_delays = (0, 0.05, 0.05)
        _, sent = await call_tool(client, "generate_voiceover", {"script": "Dobel."})
        job_id = sent["job_id"]
        fake.status_payloads[job_id] = {"id": job_id, "status": "IN_PROGRESS"}
        for _ in range(50):
            await client.post(f"/runpod/webhook/{SECRET}", json={"id": job_id, "status": "COMPLETED"})
        await service.drain()
        assert fake.status_calls(job_id) <= 6  # satu rangkaian pengecekan, bukan 50


async def test_large_results_stay_under_claude_limit(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, service, cfg):
        script = ("[jeda 0.1s] kata " * 1300)[:19900]
        resp = await rpc(client, "tools/call", {"name": "preview_script", "arguments": {"script": script}})
        text = resp.json()["result"]["content"][0]["text"]
        data = json.loads(text)
        assert len(text) < 150_000 and data["segmen_terpotong"] > 0
        # list_voiceovers dengan banyak error panjang tetap ringkas
        for i in range(30):
            _, sent = await call_tool(client, "generate_voiceover", {"script": f"Gagal {i}."})
            fake.status_payloads[sent["job_id"]] = {"id": sent["job_id"], "status": "FAILED", "error": "x" * 2000}
            await call_tool(client, "get_voiceover", {"job_id": sent["job_id"], "wait_seconds": 0})
        resp = await rpc(client, "tools/call", {"name": "list_voiceovers", "arguments": {"limit": 100}})
        assert len(resp.json()["result"]["content"][0]["text"]) < 30_000


async def test_batch_with_uncertain_submission(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, service, cfg):
        fake.run_errors[2] = httpx.ReadTimeout("putus")
        is_error, data = await call_tool(client, "generate_voiceover_batch", {"items": [
            {"script": "Satu.", "output_name": "a"}, {"script": "Dua.", "output_name": "b"},
            {"script": "Tiga.", "output_name": "c"},
        ]})
        assert not is_error and data["terkirim"] == 1
        assert data["status_tidak_pasti"] == "b" and data["belum_dikirim"] == ["c"]
        assert service._reserved == 0


async def test_adoption_retries_after_transient_error(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, service, cfg):
        orphan = "abcd1234-retry-e2"
        payload = completed_payload(orphan, "ep-retry")
        fake.status_payloads[orphan] = payload
        fake.status_failures[orphan] = 4  # semua retry GET pertama gagal 503
        await client.post(f"/runpod/webhook/{SECRET}", json={"id": orphan, "status": "COMPLETED"})
        await service.drain()
        assert service.store.get(orphan) is None
        resp = await client.post(f"/runpod/webhook/{SECRET}", json={"id": orphan, "status": "COMPLETED"})
        assert resp.json()["result"] == "checking"  # retry webhook Runpod boleh mencoba lagi
        await service.drain()
        assert service.store.get(orphan)["status"] == "COMPLETED"


async def test_webhook_without_early_id_over_1mib_is_rejected(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, *_):
        body = json.dumps({"pad": "z" * (2 * 1024 * 1024), "id": "job-0001"})
        assert (await client.post(f"/runpod/webhook/{SECRET}", content=body)).status_code == 400


async def test_database_failure_after_save_leaves_no_orphan(tmp_path: Path, monkeypatch):
    async with make_ctx(tmp_path) as (client, fake, service, cfg):
        _, sent = await call_tool(client, "generate_voiceover", {"script": "DB penuh."})
        job_id = sent["job_id"]
        fake.status_payloads[job_id] = completed_payload(job_id, sent["output_name"])
        original = service.store.update

        def failing_update(jid, **fields):
            if "file_token" in fields:
                raise sqlite3.OperationalError("database or disk is full")
            return original(jid, **fields)

        monkeypatch.setattr(service.store, "update", failing_update)
        is_error, msg = await call_tool(client, "get_voiceover", {"job_id": job_id, "wait_seconds": 0})
        assert is_error and "disk" in msg
        assert list(cfg.audio_dir.iterdir()) == []
        monkeypatch.setattr(service.store, "update", original)
        _, info = await call_tool(client, "get_voiceover", {"job_id": job_id, "wait_seconds": 0})
        assert info["status"] == "COMPLETED"
