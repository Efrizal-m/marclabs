"""Uji cepat server MCP marclabs dengan client MCP resmi (bisa dari PC lokal atau dari VPS).

Tanpa biaya (hanya preview + status endpoint):
    python scripts/smoke_test.py --url https://HOST/mcp --token MCP_AUTH_TOKEN

Ditambah generate sungguhan (GPU, ±$0,01-0,02; MP3 diunduh dan dicek):
    python scripts/smoke_test.py --url https://HOST/mcp --token MCP_AUTH_TOKEN --generate

Token juga bisa dari env MCP_AUTH_TOKEN (lebih aman daripada argumen yang tersimpan di history shell).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx2
from mcp import Client, ClientSession
from mcp.client.streamable_http import streamable_http_client

SAMPLE = (
    "[santai] Halo, ini tes singkat dari server MCP. [jeda 0.3s] "
    "[semangat] Kalau suara ini terdengar, berarti semua jalur sudah tersambung!"
)


def _text(result: Any) -> str:
    content = getattr(result, "content", None) or []
    return getattr(content[0], "text", "") if content else ""


def _json(result: Any) -> Any:
    if getattr(result, "is_error", False):
        raise SystemExit(f"Tool mengembalikan error: {_text(result)}")
    text = _text(result)
    try:
        return json.loads(text)
    except ValueError:
        return text


async def _generate(session: ClientSession, args: argparse.Namespace) -> int:
    sent = _json(await session.call_tool("generate_voiceover", {"script": SAMPLE, "output_name": "smoke-test"}))
    print(f"[generate] job {sent['job_id']} -> {sent['status']}")
    deadline = time.time() + args.max_wait
    while True:
        info = _json(await session.call_tool("get_voiceover", {"job_id": sent["job_id"], "wait_seconds": 60}))
        print(f"[generate] status {info['status']}")
        if info["status"] not in ("IN_QUEUE", "IN_PROGRESS"):
            break
        if time.time() > deadline:
            print("[generate] belum selesai dalam batas waktu; cek lagi dengan get_voiceover.")
            return 1
    if info["status"] != "COMPLETED":
        print(f"[generate] gagal: {info.get('error')}")
        return 1
    async with httpx2.AsyncClient(timeout=60.0) as http:
        resp = await http.get(info["download_url"])
    audio = resp.content
    ok = resp.status_code == 200 and (audio[:3] == b"ID3" or audio[:1] == b"\xff")
    out = Path(args.out)
    out.write_bytes(audio)
    print(
        f"[generate] unduh {resp.status_code}, {len(audio)} byte, MP3={'ya' if ok else 'TIDAK'} -> {out} | "
        f"durasi {info.get('durasi_detik')} s, eksekusi {info.get('waktu_eksekusi_detik')} s, "
        f"antre {info.get('waktu_antre_detik')} s, biaya eksekusi ±${info.get('biaya_eksekusi_gpu_usd')} (+ cold start bila worker baru menyala)"
    )
    print(f"[generate] link: {info['download_url']}")
    return 0 if ok else 1


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True, help="URL MCP, mis. https://HOST/mcp")
    parser.add_argument("--token", default=os.environ.get("MCP_AUTH_TOKEN", ""), help="MCP_AUTH_TOKEN")
    parser.add_argument("--generate", action="store_true", help="Kirim naskah pendek ke GPU (berbayar kecil)")
    parser.add_argument("--max-wait", type=float, default=420, help="Batas tunggu generate (detik)")
    parser.add_argument("--out", default="smoke-test.mp3", help="Tempat menyimpan MP3 hasil")
    args = parser.parse_args()
    if not args.token:
        print("Token kosong: isi --token atau env MCP_AUTH_TOKEN.", file=sys.stderr)
        return 2
    url = args.url.rstrip("/")

    # 1) Token di header + handshake initialize (cara connector claude.ai dengan header).
    headers = {"Authorization": f"Bearer {args.token}"}
    async with httpx2.AsyncClient(headers=headers, timeout=httpx2.Timeout(180.0, connect=15.0)) as http:
        async with streamable_http_client(url, http_client=http) as (read, write):
            async with ClientSession(read, write) as session:
                init = await session.initialize()
                info = getattr(init, "server_info", None)
                print(f"[header] terhubung: {getattr(info, 'name', '?')} {getattr(info, 'version', '')} | "
                      f"protokol {getattr(init, 'protocol_version', '?')}")
                tools = await session.list_tools()
                print(f"[header] tools: {', '.join(t.name for t in tools.tools)}")
                preview = _json(await session.call_tool("preview_script", {"script": SAMPLE}))
                print(f"[header] preview: {preview['jumlah_segmen']} segmen, ±{preview['estimasi_durasi_detik']} s, "
                      f"peringatan: {preview['peringatan'] or '-'}")
                status = _json(await session.call_tool("endpoint_status", {}))
                print(f"[header] endpoint: {json.dumps(status['runpod'], ensure_ascii=False)}")
                code = await _generate(session, args) if args.generate else 0

    # 2) Token di path URL + client tingkat tinggi (cara connector tanpa header).
    async with Client(f"{url}/{args.token}") as client:
        tools = await client.list_tools()
        print(f"[path] terhubung lewat /mcp/<token>: {len(tools.tools)} tools")
    return code


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
