"""Tes katalog pembicara (voice_id) di layer MCP, dengan Runpod palsu (tanpa GPU, tanpa biaya)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from marclabs_mcp import jobs as jobs_module
from marclabs_mcp.config import ConfigError, load_config
from marclabs_mcp.store import JobStore
from test_server import SECRET, call_tool, completed_payload, make_ctx, make_env, rpc

EFRIZAL_ID = "kPqRzXaB"
FANDI_ID = "TmWzLcQe"
WORKER_CATALOG_OUTPUT: dict[str, Any] = {
    "status": "ok",
    "voice_id": EFRIZAL_ID,
    "voice_name": "efrizal1",
    "voices": [{"name": n, "duration_sec": 8.0, "has_transcript": True, "transcript": "Halo.", "warnings": []}
               for n in ("default", "santai", "semangat", "serius", "pelan")],
    "warnings": [],
    "default_voice_id": EFRIZAL_ID,
    "catalog_mode": "catalog",
    "catalog": [
        {"id": EFRIZAL_ID, "name": "efrizal1", "label": "Efrizal", "default": True,
         "styles": ["default", "pelan", "santai", "semangat", "serius"], "warnings": []},
        {"id": FANDI_ID, "name": "fandi2", "label": "Fandi", "default": False, "styles": ["default"], "warnings": []},
    ],
    "catalog_warnings": [],
    "catalog_error": None,
}


async def refresh_with(client, fake, output: dict[str, Any]) -> dict[str, Any]:
    """Jalankan refresh_voices dua kali: kirim job, lalu selesaikan dengan output worker yang diberikan."""
    _, first = await call_tool(client, "refresh_voices", {})
    job_id = first["job_id"]
    fake.status_payloads[job_id] = {"id": job_id, "status": "COMPLETED", "output": output}
    is_error, done = await call_tool(client, "refresh_voices", {})
    assert not is_error, done
    return done


@pytest.fixture(autouse=True)
def short_refresh_budget(monkeypatch):
    monkeypatch.setattr(jobs_module, "VOICES_REFRESH_BUDGET_SEC", 1.5)


async def test_seed_catalog_before_refresh(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, service, cfg):
        _, voices = await call_tool(client, "list_voices", {})
        assert voices["mode_katalog"] == "bawaan"
        # voice_id asli belum diketahui sebelum refresh: nama dipakai sebagai id sementara.
        assert voices["pembicara_default"] == {"voice_id": "efrizal1", "nama": "efrizal1", "label": None}
        assert "voice_id asli pembicara default juga belum diketahui" in voices["catatan"]
        assert voices["katalog"][0]["gaya"] == ["default", "santai", "semangat", "serius", "pelan"]
        # Tanpa voice_id -> body persis seperti v1.0.0 (worker memakai default katalognya sendiri).
        _, sent = await call_tool(client, "generate_voiceover", {"script": "Halo semuanya."})
        assert "voice_id" not in fake.runs()[0]["input"]
        assert sent["pembicara"] == {"voice_id": "efrizal1", "nama": "efrizal1"}
        for value in ("efrizal1", " EFRIZAL1 "):
            is_error, _ = await call_tool(client, "generate_voiceover", {"script": "Halo.", "voice_id": value})
            assert not is_error
            # Sebelum refresh hanya pembicara default yang dikenal: voice_id tidak dikirim (worker tanpa katalog
            # akan menolaknya setelah cold start; worker dengan katalog memakai default yang sama).
            assert "voice_id" not in fake.runs()[-1]["input"]
        is_error, msg = await call_tool(client, "generate_voiceover", {"script": "Halo.", "voice_id": EFRIZAL_ID})
        assert is_error and "refresh_voices" in msg
        is_error, msg = await call_tool(client, "generate_voiceover", {"script": "[suara: efrizal1] Halo."})
        assert is_error and "refresh_voices" in msg  # tag pembicara butuh katalog dari worker
        assert len(fake.runs()) == 3


async def test_seed_with_configured_generated_id(tmp_path: Path):
    async with make_ctx(tmp_path, DEFAULT_VOICE_ID=EFRIZAL_ID) as (client, fake, service, cfg):
        _, voices = await call_tool(client, "list_voices", {})
        assert voices["pembicara_default"]["voice_id"] == EFRIZAL_ID
        assert "voice_id asli pembicara default juga belum diketahui" not in voices["catatan"]
        is_error, _ = await call_tool(client, "generate_voiceover", {"script": "Halo.", "voice_id": EFRIZAL_ID.lower()})
        assert not is_error and "voice_id" not in fake.runs()[-1]["input"]


async def test_refresh_updates_and_persists_catalog(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, service, cfg):
        done = await refresh_with(client, fake, WORKER_CATALOG_OUTPUT)
        assert done["mode_katalog"] == "katalog"
        assert [(k["voice_id"], k["nama"], k["default"]) for k in done["katalog"]] == [
            (EFRIZAL_ID, "efrizal1", True), (FANDI_ID, "fandi2", False)]
        assert done["suara"][0]["nama"] == "default"
        saved = json.loads((cfg.data_dir / "voices_catalog.json").read_text(encoding="utf-8"))
        assert saved["mode"] == "katalog" and [s["name"] for s in saved["speakers"]] == ["efrizal1", "fandi2"]
    # Restart server: katalog tetap ada tanpa refresh baru.
    async with make_ctx(tmp_path) as (client, fake, service, cfg):
        _, voices = await call_tool(client, "list_voices", {})
        assert voices["mode_katalog"] == "katalog"
        assert voices["katalog"][1] == {"voice_id": FANDI_ID, "nama": "fandi2", "label": "Fandi", "default": False,
                                        "gaya": ["default"]}
        assert fake.calls == []


async def test_unknown_speakers_are_rejected_for_free(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, service, cfg):
        only_efrizal = json.loads(json.dumps(WORKER_CATALOG_OUTPUT))
        only_efrizal["catalog"] = only_efrizal["catalog"][:1]
        await refresh_with(client, fake, only_efrizal)
        calls_before = len(fake.calls)
        is_error, msg = await call_tool(client, "generate_voiceover", {"script": "Halo.", "voice_id": FANDI_ID})
        assert is_error and FANDI_ID in msg and "refresh_voices" in msg and f"{EFRIZAL_ID} (efrizal1)" in msg
        is_error, msg = await call_tool(client, "generate_voiceover", {"script": "Halo. [suara: fandi2] Hai."})
        assert is_error and "fandi2" in msg
        is_error, msg = await call_tool(client, "generate_voiceover", {"script": "Halo.", "voice_id": "a b"})
        assert is_error
        is_error, msg = await call_tool(client, "preview_script", {"script": "Halo.", "voice_id": 12345})
        assert is_error and "12345" in msg
        # preview tetap menampilkan naskah, dengan peringatan bahwa worker akan menolak.
        is_error, preview = await call_tool(client, "preview_script", {"script": "Halo. [suara: fandi2] Hai."})
        assert not is_error and any(w.startswith("AKAN DITOLAK") and "fandi2" in w for w in preview["peringatan"])
        is_error, msg = await call_tool(client, "generate_voiceover_batch", {
            "items": [{"script": "Satu."}, {"script": "Dua.", "voice_id": "hantu"}]})
        assert is_error and "Naskah #2" in msg and "hantu" in msg
        # "K" di bawah ini adalah KELVIN SIGN (U+212A): .lower() menjadi "k" ASCII, tetapi worker menolaknya.
        is_error, msg = await call_tool(client, "generate_voiceover", {"script": "Halo.", "voice_id": "\u212a" + EFRIZAL_ID[1:]})
        assert is_error and "tidak valid" in msg
        assert len(fake.calls) == calls_before  # tidak ada satu pun job Runpod


async def test_dialogue_preview_and_generate_after_refresh(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, service, cfg):
        await refresh_with(client, fake, WORKER_CATALOG_OUTPUT)
        script = "[santai] Halo Fandi. [suara: fandi2] [semangat] Hai juga! [/suara] Lanjut ya."
        is_error, preview = await call_tool(client, "preview_script", {"script": script})
        assert not is_error, preview
        rows = [(s["pembicara"], s["emosi"], s["suara"]) for s in preview["segmen"]]
        assert rows == [("efrizal1", "santai", "santai"), ("fandi2", "semangat", "default"),
                        ("efrizal1", "semangat", "semangat")]
        assert preview["pembicara_dipakai"] == ["efrizal1", "fandi2"]
        assert any("fandi2" in w and "semangat" in w for w in preview["peringatan"])
        is_error, sent = await call_tool(client, "generate_voiceover", {"script": script, "output_name": "dialog"})
        assert not is_error, sent
        body = fake.runs()[-1]["input"]
        assert body["script"] == script and "voice_id" not in body
        is_error, sent2 = await call_tool(client, "generate_voiceover", {"script": "Halo.", "voice_id": "fandi2"})
        assert not is_error and fake.runs()[-1]["input"]["voice_id"] == "fandi2"
        assert sent2["pembicara"] == {"voice_id": FANDI_ID, "nama": "fandi2"}
        # id dengan kapitalisasi berbeda tetap cocok di server ini; diteruskan apa adanya ke worker.
        is_error, _ = await call_tool(client, "generate_voiceover", {"script": "Halo.", "voice_id": FANDI_ID.upper()})
        assert not is_error and fake.runs()[-1]["input"]["voice_id"] == FANDI_ID.upper()
        is_error, preview = await call_tool(client, "preview_script", {
            "script": f"Halo. [suara: {FANDI_ID.lower()}] Hai."})
        assert not is_error and preview["pembicara_dipakai"] == ["efrizal1", "fandi2"]

        # Hasil worker: pembicara & timeline per segmen terbaca di get_voiceover / list_voiceovers.
        payload = completed_payload(sent["job_id"], "dialog")
        payload["output"].update(voice_id=EFRIZAL_ID, voice_name="efrizal1")
        payload["output"]["stats"]["speakers_used"] = ["efrizal1", "fandi2"]
        payload["output"]["segments"] = [
            {"index": 0, "emotion": "santai", "voice": "santai", "speaker": "efrizal1", "voice_id": EFRIZAL_ID,
             "start_sec": 0, "end_sec": 1, "text": "Halo Fandi."},
            {"index": 1, "emotion": "semangat", "voice": "default", "speaker": "fandi2", "voice_id": FANDI_ID,
             "start_sec": 1.3, "end_sec": 2, "text": "Hai juga!"},
        ]
        fake.status_payloads[sent["job_id"]] = payload
        await client.post(f"/runpod/webhook/{SECRET}", json={"id": sent["job_id"], "status": "COMPLETED"})
        await service.drain()
        _, info = await call_tool(client, "get_voiceover", {"job_id": sent["job_id"], "wait_seconds": 0,
                                                           "include_timeline": True})
        assert info["pembicara"] == {"voice_id": EFRIZAL_ID, "nama": "efrizal1"}
        assert info["pembicara_dipakai"] == ["efrizal1", "fandi2"]
        assert [t["pembicara"] for t in info["timeline"]] == ["efrizal1", "fandi2"]
        _, listing = await call_tool(client, "list_voiceovers", {"limit": 5})
        names = {job["job_id"]: job.get("pembicara") for job in listing["jobs"]}
        assert names[sent["job_id"]] == "efrizal1" and names[sent2["job_id"]] == "fandi2"


async def test_batch_voice_id_per_item_overrides_batch(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, service, cfg):
        await refresh_with(client, fake, WORKER_CATALOG_OUTPUT)
        is_error, data = await call_tool(client, "generate_voiceover_batch", {
            "voice_id": FANDI_ID,
            "items": [{"script": "Satu.", "output_name": "a"}, {"script": "Dua.", "output_name": "b", "voice_id": "efrizal1"}],
        })
        assert not is_error and data["terkirim"] == 2
        runs = [run["input"] for run in fake.runs() if "script" in run["input"]]
        assert [run["voice_id"] for run in runs] == [FANDI_ID, "efrizal1"]
        is_error, data = await call_tool(client, "generate_voiceover_batch", {"items": [{"script": "Tiga."}]})
        assert not is_error
        assert "voice_id" not in fake.runs()[-1]["input"]


async def test_legacy_worker_and_broken_catalog(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, service, cfg):
        legacy = {"status": "ok", "voices": [{"name": "default"}, {"name": "santai"}], "warnings": []}
        done = await refresh_with(client, fake, legacy)
        assert done["mode_katalog"] == "lama" and done["katalog"][0]["gaya"] == ["default", "santai"]
        # Worker tanpa katalog: voice_id bawaan diterima tapi tidak dikirim; tag [suara: ...] ditolak gratis.
        is_error, _ = await call_tool(client, "generate_voiceover", {"script": "Halo.", "voice_id": "efrizal1"})
        assert not is_error and "voice_id" not in fake.runs()[-1]["input"]
        runs_before = len(fake.runs())
        is_error, msg = await call_tool(client, "generate_voiceover", {"script": "[suara: efrizal1] Halo."})
        assert is_error and "catalog.json" in msg and len(fake.runs()) == runs_before

        await refresh_with(client, fake, WORKER_CATALOG_OUTPUT)
        broken = {"status": "ok", "voices": [], "warnings": [], "catalog_mode": "error", "catalog": [],
                  "default_voice_id": None, "catalog_error": "Katalog suara catalog.json tidak valid: rusak."}
        done = await refresh_with(client, fake, broken)
        assert "tidak valid" in done["katalog_error"]
        assert done["mode_katalog"] == "katalog" and len(done["katalog"]) == 2  # salinan lama dipertahankan


async def test_corrupt_cache_file_falls_back_to_seed(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "voices_catalog.json").write_text("{rusak", encoding="utf-8")
    async with make_ctx(tmp_path, DEFAULT_VOICE_ID="AbCdEfGh", DEFAULT_VOICE_NAME="Budi", DEFAULT_VOICE_LABEL="Budi") as (
        client, fake, service, cfg
    ):
        _, voices = await call_tool(client, "list_voices", {})
        assert voices["mode_katalog"] == "bawaan"
        assert voices["pembicara_default"] == {"voice_id": "AbCdEfGh", "nama": "budi", "label": "Budi"}


def test_default_voice_config_validation(tmp_path: Path):
    with pytest.raises(ConfigError):
        load_config(make_env(tmp_path, DEFAULT_VOICE_ID="kPq RzXaB"))
    with pytest.raises(ConfigError):
        load_config(make_env(tmp_path, DEFAULT_VOICE_NAME="nama/salah"))
    cfg = load_config(make_env(tmp_path))
    assert (cfg.default_voice_id, cfg.default_voice_name, cfg.default_voice_label) == ("", "efrizal1", None)
    cfg = load_config(make_env(tmp_path, DEFAULT_VOICE_ID=" kPqRzXaB "))
    assert cfg.default_voice_id == "kPqRzXaB"  # kapitalisasi dipertahankan


def test_old_database_is_migrated(tmp_path: Path):
    path = tmp_path / "jobs.sqlite3"
    db = sqlite3.connect(str(path))
    db.executescript(
        "CREATE TABLE jobs (job_id TEXT PRIMARY KEY, output_name TEXT NOT NULL, status TEXT NOT NULL, "
        "created_at REAL NOT NULL, updated_at REAL NOT NULL, finished_at REAL, script_chars INTEGER, "
        "estimated_sec REAL, file_token TEXT UNIQUE, file_name TEXT, size_bytes INTEGER, duration_sec REAL, "
        "bitrate TEXT, delay_ms INTEGER, execution_ms INTEGER, error TEXT, result_json TEXT, source TEXT, "
        "file_deleted_at REAL);"
        "INSERT INTO jobs (job_id, output_name, status, created_at, updated_at) VALUES ('lama-0001', 'ep', 'COMPLETED', 1, 1);"
    )
    db.commit()
    db.close()
    store = JobStore(path)
    try:
        old = store.get("lama-0001")
        assert old["voice_id"] is None and old["voice_name"] is None
        store.insert("baru-0001", "ep2", "IN_QUEUE", 5, 1.0, voice_id=FANDI_ID, voice_name="fandi2")
        assert store.get("baru-0001")["voice_name"] == "fandi2"
        store.update("lama-0001", voice_id=EFRIZAL_ID, voice_name="efrizal1")
        assert store.get("lama-0001")["voice_name"] == "efrizal1"
    finally:
        store.close()
    JobStore(path).close()  # membuka ulang tidak menambah kolom dua kali


async def test_tools_expose_voice_id(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, service, cfg):
        resp = await rpc(client, "tools/list")
        tools = {tool["name"]: tool for tool in resp.json()["result"]["tools"]}
        for name in ("preview_script", "generate_voiceover", "generate_voiceover_batch"):
            assert "voice_id" in tools[name]["inputSchema"]["properties"], name
        item_schema = json.dumps(tools["generate_voiceover_batch"]["inputSchema"])
        assert item_schema.count("voice_id") >= 2  # di batch dan di tiap item
        init = await rpc(client, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                                "clientInfo": {"name": "pytest", "version": "0"}})
        instructions = init.json()["result"]["instructions"]
        assert "[suara: fandi2]" in instructions and "voice_id" in instructions


async def test_worker_output_ids_keep_case_and_clashes_are_dropped(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, service, cfg):
        output = json.loads(json.dumps(WORKER_CATALOG_OUTPUT))
        output["catalog"].append({"id": FANDI_ID.lower(), "name": "kembar", "styles": ["default"]})
        output["catalog"].append({"id": "Bad Id", "name": "rusak", "styles": ["default"]})
        output["default_voice_id"] = EFRIZAL_ID.upper()
        done = await refresh_with(client, fake, output)
        assert [(k["voice_id"], k["nama"], k["default"]) for k in done["katalog"]] == [
            (EFRIZAL_ID, "efrizal1", True), (FANDI_ID, "fandi2", False)]
        saved = json.loads((cfg.data_dir / "voices_catalog.json").read_text(encoding="utf-8"))
        assert saved["speakers"][0]["id"] == EFRIZAL_ID


async def test_name_still_works_after_regen_id_before_refresh(tmp_path: Path):
    """Regresi review: setelah regen-id di volume tetapi sebelum refresh_voices, salinan katalog server masih
    memuat id lama. voice_id berupa nama harus diteruskan sebagai nama, bukan id lama yang sudah ditolak worker."""
    async with make_ctx(tmp_path) as (client, fake, service, cfg):
        old = json.loads(json.dumps(WORKER_CATALOG_OUTPUT))
        old["catalog"][0]["id"] = old["default_voice_id"] = "12345"
        await refresh_with(client, fake, old)
        is_error, sent = await call_tool(client, "generate_voiceover", {"script": "Halo.", "voice_id": "efrizal1"})
        assert not is_error and fake.runs()[-1]["input"]["voice_id"] == "efrizal1"
        # id baru (sudah di volume, belum di salinan server) ditolak gratis dengan petunjuk refresh_voices.
        runs_before = len(fake.runs())
        is_error, msg = await call_tool(client, "generate_voiceover", {"script": "Halo.", "voice_id": EFRIZAL_ID})
        assert is_error and "refresh_voices" in msg and len(fake.runs()) == runs_before


async def test_same_unknown_speaker_in_two_spellings_reported_once(tmp_path: Path):
    async with make_ctx(tmp_path) as (client, fake, service, cfg):
        await refresh_with(client, fake, WORKER_CATALOG_OUTPUT)
        is_error, msg = await call_tool(client, "generate_voiceover", {
            "script": "Halo. [suara: Hantu] Satu. [/suara] Dua. [suara: hantu] Tiga."})
        assert is_error and msg.lower().count("tidak ada di katalog") == 1
