FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY marclabs_mcp ./marclabs_mcp
COPY scripts ./scripts
COPY lexicon.json .env.example ./

RUN useradd --system --uid 10001 --home-dir /app --shell /usr/sbin/nologin marclabs \
  && mkdir -p /data \
  && chown marclabs:marclabs /data

USER marclabs

# Di dalam container server harus listen di semua interface; nginx-proxy yang menghadap internet.
ENV HOST=0.0.0.0 \
    PORT=8787 \
    DATA_DIR=/data

EXPOSE 8787

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=5 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8787/healthz', timeout=4)"]

CMD ["python", "-m", "marclabs_mcp"]
