"""Layer MCP marclabs-tts: Claude (claude.ai) <-> server ini (VPS) <-> Runpod Serverless.

Claude memanggil tool MCP di ``/mcp``. Server mengirim job ke endpoint Runpod dengan API key yang hanya
disimpan di server, menerima hasilnya lewat webhook (atau polling cadangan), menyimpan MP3 di disk, lalu
memberi Claude link unduhan, bukan base64 berukuran megabyte.
"""

__version__ = "1.2.0"
