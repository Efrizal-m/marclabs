"""Server MCP (Streamable HTTP) untuk Claude + route webhook Runpod + unduhan file MP3."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import re
from contextlib import asynccontextmanager
from typing import Annotated, Any, Awaitable, Callable, TypeVar

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp_types import ToolAnnotations
from pydantic import BaseModel, Field
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response

from . import __version__
from .config import Config
from .jobs import MAX_WAIT_SEC, JobError, JobService

logger = logging.getLogger(__name__)
T = TypeVar("T")

MAX_WEBHOOK_BYTES = 16 * 1024 * 1024  # output /run Runpod maksimal 10 MB + input yang ikut dikirim balik
_WEBHOOK_ID_RE = re.compile(rb'"id"\s*:\s*"([A-Za-z0-9-]{8,100})"')
_WEBHOOK_STATUS_RE = re.compile(rb'"status"\s*:\s*"([A-Z_]{3,20})"')

INSTRUCTIONS = """\
Server ini mengubah naskah Bahasa Indonesia menjadi voiceover MP3 dengan suara kloning milik pengguna
(VoxCPM2 di Runpod Serverless, 1 GPU, scale-to-zero).

Alur kerja:
1. preview_script (gratis, tanpa GPU) untuk mengecek tag, normalisasi angka, estimasi durasi, dan batas.
2. generate_voiceover (satu naskah) atau generate_voiceover_batch (banyak naskah sekaligus; lebih hemat
   karena cold start dibayar sekali). Satu video = satu job. Keduanya langsung mengembalikan job_id.
3. get_voiceover(job_id, wait_seconds=60) diulang sampai status COMPLETED, lalu berikan download_url
   (dan play_url) kepada pengguna sebagai link. Jangan menebak link; selalu pakai link dari tool.
Job pertama setelah worker idle butuh cold start ±1-2 menit (status IN_QUEUE itu normal).

Pembicara (katalog suara):
- Setiap pembicara punya voice_id (8 huruf acak besar+kecil, mis. kPqRzXaB) dan nama (mis. efrizal1).
  list_voices (gratis) menampilkan katalognya beserta gaya yang sudah direkam tiap pembicara. Salin voice_id
  dari list_voices; jangan mengarang id. Kapitalisasi id maupun nama tidak berpengaruh.
- Isi voice_id (id atau nama) di preview_script / generate_voiceover / generate_voiceover_batch untuk memilih
  pembicara seluruh naskah. Kosong = pembicara default katalog. Di batch, voice_id per item menimpa voice_id batch.
- Dialog: ganti pembicara di tengah naskah dengan tag [suara: fandi2] atau [suara: <voice_id>] (wajib titik dua);
  [/suara] kembali ke pembicara job. Gaya yang sedang aktif tetap berlaku setelah ganti pembicara.
- voice_id atau tag [suara: ...] yang tidak ada di katalog ditolak tanpa biaya. Bila pengguna baru menambah
  pembicara atau mengganti voice_id di volume, panggil refresh_voices dulu.

Format naskah bertag:
- Gaya suara: [default] [santai] [semangat] [serius] [pelan]; berlaku untuk teks sesudahnya.
  Alias: [netral]->default, [rileks]->santai, [antusias]/[energik]->semangat, [tegas]/[formal]->serius,
  [tenang]/[lambat]->pelan. [/] kembali ke default. Lihat list_voices untuk suara yang sudah direkam;
  gaya yang belum direkam otomatis memakai default milik pembicara yang sama.
- Jeda: [jeda 0.5s], [jeda 2s], [jeda 500ms], [jeda] (=0,5 s), maksimal 10 s. Baris kosong = jeda 0,6 s.
- Tag lain (mis. [B-roll: ...]) dibuang dan dicatat di peringatan.
- Angka, Rp, %, tanggal, jam, 16GB, 2x dibaca otomatis dalam Bahasa Indonesia. Singkatan Inggris
  (GPU, AI, YouTube, ...) mengikuti leksikon; tambahkan lewat options.lexicon bila perlu.
- Jangan pakai tanda kurung untuk catatan; tulis teks yang memang diucapkan.

Batas per job: maksimal 20.000 karakter UCAPAN setelah normalisasi (angka dieja, leksikon diterapkan; cek
total_karakter di preview_script) dan audio maksimal ±24 menit (di atas ±7 menit bitrate turun otomatis).
Naskah yang lebih panjang dipecah menjadi beberapa job.
"""


class ScriptItem(BaseModel):
    script: str = Field(description="Naskah bertag untuk satu video / satu file MP3.")
    output_name: str | None = Field(
        default=None, description="Nama file hasil tanpa .mp3, mis. 'ep01-intro'. Huruf, angka, '-', '_'."
    )
    voice_id: str | int | None = Field(
        default=None, description="Opsional: pembicara untuk naskah ini (id atau nama); menimpa voice_id batch."
    )


def _tool_error(exc: Exception) -> ToolError:
    return ToolError(str(exc))


async def _guard(func: Callable[[], Awaitable[T]]) -> T:
    try:
        return await func()
    except JobError as exc:
        raise _tool_error(exc) from exc


VOICE_ID_HELP = (
    "Opsional: pembicara dari katalog suara, voice_id atau nama (mis. \"kPqRzXaB\" atau \"efrizal1\"; lihat "
    "list_voices). "
    "Kosong = pembicara default katalog."
)

OPTIONS_HELP = (
    "Opsional. Kunci yang dikenal: mp3_bitrate (48k|64k|96k|128k|160k|192k), seed (bilangan bulat), "
    "default_emotion, lexicon ({\"kata\": \"ucapan\"}, maks. 200 entri), sentence_pause (0-3), clause_pause "
    "(0-2), paragraph_pause (0-5), crossfade_ms (0-100), cfg_value (1-3), inference_timesteps (4-30), "
    "clone_mode (ref_continuation|continuation|reference), quality_retries (0-3), trim_silence (bool), "
    "target_lufs (-30..-8 atau null), true_peak_db (-6..0), output_sample_rate (24000|44100|48000|null), "
    "max_output_mb (1-9.5), max_chars_per_chunk (60-600), normalize_text (bool), return_timeline (bool)."
)


def build_mcp(service: JobService, cfg: Config) -> MCPServer:
    mcp = MCPServer(
        name="marclabs-tts",
        title="Marclabs TTS (voiceover Bahasa Indonesia)",
        instructions=INSTRUCTIONS,
        version=__version__,
    )
    read_only = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True,
                                open_world_hint=False)
    read_remote = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True,
                                  open_world_hint=True)
    spends = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False,
                             open_world_hint=True)

    @mcp.tool(
        name="preview_script",
        title="Cek naskah (gratis)",
        description=(
            "Cek naskah bertag TANPA GPU dan tanpa biaya: pembagian segmen per gaya suara, teks yang benar-benar "
            "diucapkan setelah normalisasi angka/leksikon, estimasi durasi & biaya, dan peringatan (tag tidak "
            "dikenal, suara yang belum ada, naskah yang akan ditolak karena terlalu panjang). Pakai sebelum "
            "generate untuk naskah baru."
        ),
        annotations=read_only,
        structured_output=False,
    )
    async def preview_script(
        script: Annotated[str, Field(description="Naskah bertag, mis. '[semangat] Halo! [jeda 0.5s] [santai] ...'")],
        options: Annotated[
            dict[str, Any] | None,
            Field(description="Opsional, sama dengan opsi generate (mis. {\"lexicon\": {\"RunPod\": \"ran pod\"}})."),
        ] = None,
        voice_id: Annotated[str | int | None, Field(description=VOICE_ID_HELP)] = None,
    ) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(service.preview, script, options, voice_id)
        except JobError as exc:
            raise _tool_error(exc) from exc

    @mcp.tool(
        name="generate_voiceover",
        title="Buat voiceover",
        description=(
            "Kirim SATU naskah bertag ke GPU untuk dijadikan MP3. Langsung mengembalikan job_id (tidak menunggu "
            "audio). Ambil hasilnya dengan get_voiceover. Untuk beberapa naskah sekaligus pakai "
            "generate_voiceover_batch. Biaya GPU ±$0,58/jam hanya selama worker hidup."
        ),
        annotations=spends,
        structured_output=False,
    )
    async def generate_voiceover(
        script: Annotated[
            str, Field(description="Naskah bertag untuk satu video (maks. 20.000 karakter ucapan setelah normalisasi).")
        ],
        output_name: Annotated[
            str | None, Field(description="Nama file hasil tanpa .mp3, mis. 'ep01'. Opsional.")
        ] = None,
        options: Annotated[dict[str, Any] | None, Field(description=OPTIONS_HELP)] = None,
        voice_id: Annotated[str | int | None, Field(description=VOICE_ID_HELP)] = None,
    ) -> dict[str, Any]:
        return await _guard(lambda: service.submit(script, output_name, options, voice_id))

    @mcp.tool(
        name="generate_voiceover_batch",
        title="Buat banyak voiceover sekaligus",
        description=(
            "Kirim BANYAK naskah sekaligus (satu job per naskah). Semua masuk antrean dan dikerjakan berurutan "
            "oleh satu worker yang sudah hangat, jadi cold start hanya dibayar sekali. Semua naskah dicek dulu; "
            "bila ada yang bermasalah, tidak ada yang dikirim. Mengembalikan daftar job_id."
        ),
        annotations=spends,
        structured_output=False,
    )
    async def generate_voiceover_batch(
        items: Annotated[
            list[ScriptItem], Field(description="Daftar naskah: [{script, output_name, voice_id}, ...].")
        ],
        options: Annotated[
            dict[str, Any] | None, Field(description="Opsional, berlaku untuk semua naskah dalam batch. " + OPTIONS_HELP)
        ] = None,
        voice_id: Annotated[
            str | int | None,
            Field(description=VOICE_ID_HELP + " Berlaku untuk semua naskah yang tidak mengisi voice_id sendiri."),
        ] = None,
    ) -> dict[str, Any]:
        payload = [item.model_dump() for item in items]
        return await _guard(lambda: service.submit_batch(payload, options, voice_id))

    @mcp.tool(
        name="get_voiceover",
        title="Cek status & ambil link MP3",
        description=(
            "Status job dan, bila COMPLETED, download_url + play_url MP3 beserta durasi, peringatan, dan biaya. "
            f"wait_seconds (0-{MAX_WAIT_SEC}) menunggu di server sampai job selesai; pakai 60 lalu ulangi bila "
            "masih IN_QUEUE/IN_PROGRESS. include_timeline=true menambahkan waktu mulai/selesai tiap segmen."
        ),
        annotations=read_remote,
        structured_output=False,
    )
    async def get_voiceover(
        job_id: Annotated[str, Field(description="job_id dari generate_voiceover / generate_voiceover_batch.")],
        wait_seconds: Annotated[
            float, Field(ge=0, le=MAX_WAIT_SEC, description="Lama menunggu di server (detik).")
        ] = 60,
        include_timeline: Annotated[
            bool, Field(description="Sertakan timeline segmen (untuk editing video).")
        ] = False,
    ) -> dict[str, Any]:
        return await _guard(lambda: service.get(job_id, wait_seconds, include_timeline))

    @mcp.tool(
        name="list_voiceovers",
        title="Daftar voiceover terbaru",
        description="Daftar job terbaru di server ini beserta status dan link unduhan yang masih berlaku.",
        annotations=read_only,
        structured_output=False,
    )
    async def list_voiceovers(
        limit: Annotated[int, Field(ge=1, le=100, description="Jumlah job terbaru yang ditampilkan.")] = 20,
    ) -> dict[str, Any]:
        return service.list_jobs(limit)

    @mcp.tool(
        name="cancel_voiceover",
        title="Batalkan job",
        description="Batalkan job yang masih IN_QUEUE / IN_PROGRESS (misalnya naskah salah).",
        annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=True,
                                    open_world_hint=True),
        structured_output=False,
    )
    async def cancel_voiceover(
        job_id: Annotated[str, Field(description="job_id yang ingin dibatalkan.")],
    ) -> dict[str, Any]:
        return await _guard(lambda: service.cancel(job_id))

    @mcp.tool(
        name="endpoint_status",
        title="Status endpoint GPU (gratis)",
        description="Antrean dan jumlah worker di endpoint Runpod (gratis). Pakai bila job lama tertahan IN_QUEUE.",
        annotations=read_remote,
        structured_output=False,
    )
    async def endpoint_status() -> dict[str, Any]:
        return await _guard(service.health)

    @mcp.tool(
        name="list_voices",
        title="Katalog suara (gratis)",
        description=(
            "Katalog pembicara (voice_id, nama) dan gaya suara yang sudah direkam tiap pembicara (gratis, tanpa GPU). "
            "Datanya dari refresh_voices terakhir."
        ),
        annotations=read_only,
        structured_output=False,
    )
    async def list_voices() -> dict[str, Any]:
        return service.list_voices()

    @mcp.tool(
        name="refresh_voices",
        title="Baca daftar suara dari worker",
        description=(
            "Baca katalog pembicara dan daftar suara langsung dari volume Runpod lewat worker GPU (durasi & "
            "transkrip tiap suara), lalu perbarui katalog di server ini. "
            "Memicu GPU: ±$0,012 bila worker sedang mati. Bila belum selesai, panggil lagi: job yang sama "
            "dilanjutkan, bukan dibuat ulang."
        ),
        annotations=spends,
        structured_output=False,
    )
    async def refresh_voices() -> dict[str, Any]:
        return await _guard(service.refresh_voices)

    return mcp


def _webhook_fields(body: bytes) -> tuple[str, str]:
    """Ambil id & status dari body webhook tanpa mem-parse JSON 10 MB bila tidak perlu.
    Runpod mengirim kunci berurutan alfabet: delayTime, executionTime, id, input, output, status, webhook."""
    head = _WEBHOOK_ID_RE.search(body, 0, 65536)
    if head:
        tail = _WEBHOOK_STATUS_RE.search(body, max(0, len(body) - 65536))
        return head.group(1).decode(), tail.group(1).decode() if tail else ""
    if len(body) > 1024 * 1024:
        raise ValueError("format tidak dikenal")  # bentuk asli Runpod selalu memuat "id" di awal
    payload = json.loads(body or b"{}")
    if not isinstance(payload, dict):
        raise ValueError("format tidak dikenal")
    return str(payload.get("id") or ""), str(payload.get("status") or "")


def register_routes(mcp: MCPServer, service: JobService, cfg: Config) -> None:
    @mcp.custom_route("/healthz", methods=["GET"], include_in_schema=False)
    async def healthz(request: Request) -> Response:
        return JSONResponse({"ok": True, "service": "marclabs-mcp", "version": __version__})

    @mcp.custom_route("/runpod/webhook/{secret}", methods=["POST"], include_in_schema=False)
    async def runpod_webhook(request: Request) -> Response:
        secret = request.path_params.get("secret", "")
        if not cfg.webhook_secret or not hmac.compare_digest(secret.encode(), cfg.webhook_secret.encode()):
            return JSONResponse({"error": "not found"}, status_code=404)
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > MAX_WEBHOOK_BYTES:
                return JSONResponse({"error": "payload terlalu besar"}, status_code=413)
        try:
            job_id, hint = _webhook_fields(bytes(body))
        except ValueError:
            return JSONResponse({"error": "bukan JSON"}, status_code=400)
        # Jawab cepat (200); hasil resmi diambil di background lewat GET /status (isi webhook tidak dipercaya).
        result = service.accept_webhook(job_id, hint)
        if result == "ignored":
            logger.warning("Webhook diabaikan untuk id %s", job_id[:80] or "(kosong)")
        return JSONResponse({"ok": True, "result": result})

    @mcp.custom_route("/files/{token}/{file_name}", methods=["GET", "HEAD"], include_in_schema=False)
    async def download_file(request: Request) -> Response:
        path = service.file_path(request.path_params["token"], request.path_params["file_name"])
        if path is None:
            return JSONResponse({"error": "file tidak ada atau sudah kedaluwarsa"}, status_code=404)
        disposition = "inline" if request.query_params.get("inline") == "1" else "attachment"
        return FileResponse(
            path,
            media_type="audio/mpeg",
            filename=path.name,
            content_disposition_type=disposition,
            headers={"Cache-Control": "private, max-age=3600", "X-Content-Type-Options": "nosniff"},
        )


class TokenAuthMiddleware:
    """Melindungi /mcp. Token lewat header (Authorization: Bearer, X-API-Key, X-Auth-Token) atau path /mcp/<token>."""

    def __init__(self, app: Any, token: str, path: str = "/mcp") -> None:
        self.app = app
        self._token = token.encode()
        self._path = path

    def _header_ok(self, scope: dict[str, Any]) -> bool:
        headers = {name.lower(): value for name, value in scope.get("headers", [])}
        auth = headers.get(b"authorization", b"")
        if auth[:7].lower() == b"bearer " and hmac.compare_digest(auth[7:].strip(), self._token):
            return True
        for name in (b"x-api-key", b"x-auth-token", b"x-mcp-token"):
            value = headers.get(name)
            if value and hmac.compare_digest(value.strip(), self._token):
                return True
        return False

    async def _reject(self, send: Callable, status: int) -> None:
        # Sengaja TANPA header WWW-Authenticate: header itu bisa membuat claude.ai beralih ke alur OAuth,
        # padahal server ini memakai token statis (header Authorization / X-API-Key).
        body = json.dumps({"error": "unauthorized" if status == 401 else "not found"}).encode()
        headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope: dict[str, Any], receive: Callable, send: Callable) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        inner = dict(scope, path=self._path, raw_path=self._path.encode())
        if path in (self._path, self._path + "/"):
            if self._header_ok(scope):
                await self.app(inner, receive, send)
            else:
                await self._reject(send, 401)
            return
        if path.startswith(self._path + "/"):
            candidate = path[len(self._path) + 1:].strip("/").encode()
            if candidate and hmac.compare_digest(candidate, self._token):
                await self.app(inner, receive, send)
            else:
                await self._reject(send, 404)
            return
        await self.app(scope, receive, send)


def create_app(cfg: Config, service: JobService | None = None) -> TokenAuthMiddleware:
    service = service or JobService(cfg)
    mcp = build_mcp(service, cfg)
    register_routes(mcp, service, cfg)
    if cfg.allowed_hosts:
        security = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=list(cfg.allowed_hosts),
            allowed_origins=["https://claude.ai", "https://claude.com", cfg.public_base_url],
        )
    else:
        # /mcp sudah dilindungi token; validasi Host akan menolak domain publik di balik reverse proxy.
        security = TransportSecuritySettings(enable_dns_rebinding_protection=False)
    starlette_app = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        json_response=True,
        stateless_http=True,
        transport_security=security,
        host=cfg.host,
    )
    original_lifespan = starlette_app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(app: Any):
        async with original_lifespan(app):
            await service.start()
            try:
                yield
            finally:
                await service.stop()

    starlette_app.router.lifespan_context = lifespan
    app = TokenAuthMiddleware(starlette_app, cfg.mcp_auth_token)
    app.starlette_app = starlette_app  # type: ignore[attr-defined]
    app.service = service  # type: ignore[attr-defined]
    return app
