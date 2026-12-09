"""Klien async untuk API job Runpod Serverless (https://api.runpod.ai/v2/<endpoint>/...)."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx

from .config import Config

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SEC = 30.0


class RunpodError(RuntimeError):
    """Kegagalan memanggil Runpod (pesan berbahasa Indonesia, aman ditampilkan ke pengguna).

    ``uncertain=True`` berarti request mungkin sudah diterima Runpod (koneksi putus / timeout saat /run)."""

    def __init__(self, message: str, status_code: int | None = None, uncertain: bool = False) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.uncertain = uncertain


class RunpodClient:
    def __init__(self, cfg: Config, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._client = httpx.AsyncClient(
            base_url=f"{cfg.runpod_api_base}/{cfg.runpod_endpoint_id}",
            headers={
                "Authorization": f"Bearer {cfg.runpod_api_key}",
                "Content-Type": "application/json",
                "User-Agent": "marclabs-mcp/1.0",
            },
            timeout=httpx.Timeout(DEFAULT_TIMEOUT_SEC, connect=10.0),
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    @staticmethod
    def _error_for(resp: httpx.Response, action: str) -> RunpodError:
        code = resp.status_code
        if code in (401, 403):
            msg = (
                f"Runpod menolak API key saat {action} (HTTP {code}). Periksa RUNPOD_API_KEY di server: key harus "
                "punya akses Read + Write ke endpoint ini."
            )
        elif code == 404:
            msg = f"Runpod tidak menemukan data saat {action} (HTTP 404). Hasil job hanya disimpan 30 menit."
        elif code == 429:
            msg = f"Runpod membatasi laju request saat {action} (HTTP 429). Coba lagi sebentar lagi."
        else:
            body = resp.text[:300].replace("\n", " ")
            msg = f"Runpod mengembalikan HTTP {code} saat {action}: {body}"
        return RunpodError(msg, code)

    @staticmethod
    def _json(resp: httpx.Response, action: str) -> dict[str, Any]:
        try:
            data = resp.json()
        except ValueError as exc:
            raise RunpodError(f"Balasan Runpod saat {action} bukan JSON.", resp.status_code) from exc
        if not isinstance(data, dict):
            raise RunpodError(f"Balasan Runpod saat {action} tidak terduga.", resp.status_code)
        return data

    async def run(
        self,
        job_input: dict[str, Any],
        webhook: str | None = None,
        policy: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """POST /run. Sengaja TANPA retry otomatis: mengulang bisa membuat job ganda yang ikut ditagih."""
        body: dict[str, Any] = {"input": job_input}
        if webhook:
            body["webhook"] = webhook
        if policy:
            body["policy"] = policy
        try:
            resp = await self._client.post("/run", json=body, timeout=timeout or DEFAULT_TIMEOUT_SEC)
        except httpx.ConnectError as exc:
            # Koneksi tidak pernah terbentuk: job pasti belum terkirim.
            raise RunpodError(f"Gagal terhubung ke Runpod ({type(exc).__name__}); job belum terkirim.") from exc
        except httpx.HTTPError as exc:
            raise RunpodError(f"koneksi ke Runpod terputus: {type(exc).__name__}", uncertain=True) from exc
        if resp.status_code >= 400:
            raise self._error_for(resp, "mengirim job")
        data = self._json(resp, "mengirim job")
        if not data.get("id"):
            raise RunpodError("Runpod tidak mengembalikan id job.", resp.status_code)
        return data

    async def _get_with_retry(self, path: str, action: str, deadline: float | None = None) -> dict[str, Any]:
        """GET dengan retry (aman diulang). ``deadline`` (time.monotonic) membatasi total waktu termasuk retry."""
        delay = 1.0
        for attempt in range(4):
            timeout = DEFAULT_TIMEOUT_SEC
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining < 1.0:
                    raise RunpodError(f"Batas waktu habis saat {action}.")
                timeout = min(DEFAULT_TIMEOUT_SEC, remaining)
            try:
                resp = await self._client.get(path, timeout=timeout)
            except httpx.HTTPError as exc:
                if attempt == 3:
                    raise RunpodError(f"Gagal menghubungi Runpod saat {action} ({type(exc).__name__}).") from exc
            else:
                if resp.status_code < 400:
                    return self._json(resp, action)
                if resp.status_code not in (429, 500, 502, 503, 504) or attempt == 3:
                    raise self._error_for(resp, action)
            if deadline is not None and time.monotonic() + delay >= deadline - 1.0:
                raise RunpodError(f"Batas waktu habis saat {action}.")
            await asyncio.sleep(delay)
            delay *= 2
        raise RunpodError(f"Gagal {action}.")  # pragma: no cover

    async def status(self, job_id: str, deadline: float | None = None) -> dict[str, Any]:
        return await self._get_with_retry(f"/status/{job_id}", "membaca status job", deadline)

    async def health(self, deadline: float | None = None) -> dict[str, Any]:
        return await self._get_with_retry("/health", "membaca status endpoint", deadline)

    async def cancel(self, job_id: str) -> dict[str, Any]:
        try:
            resp = await self._client.post(f"/cancel/{job_id}")
        except httpx.HTTPError as exc:
            raise RunpodError(f"Gagal menghubungi Runpod saat membatalkan job ({type(exc).__name__}).") from exc
        if resp.status_code >= 400:
            raise self._error_for(resp, "membatalkan job")
        return self._json(resp, "membatalkan job")
