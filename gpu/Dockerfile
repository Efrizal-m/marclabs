# syntax=docker/dockerfile:1.7
# =============================================================================
# marclabs-tts — RunPod Serverless worker: TTS Bahasa Indonesia + zero-shot
# voice cloning memakai VoxCPM2 (openbmb/VoxCPM2, lisensi Apache-2.0).
#
# Build & push dari folder gpu/ (build context = folder ini, berisi Dockerfile &
# .dockerignore; WAJIB --platform linux/amd64):
#   cd gpu
#   docker build --platform linux/amd64 -t <user-dockerhub>/marclabs-tts:v1.0.0 .
#   docker push <user-dockerhub>/marclabs-tts:v1.0.0
#
# Desain hemat biaya & ringan:
# - Base PyTorch varian RUNTIME (bukan devel): Ubuntu 24.04 + Python 3.12 +
#   torch/torchaudio 2.10.0 (CUDA 12.8). Image ini sudah membawa python3-dev dan
#   gcc yang dibutuhkan Triton untuk torch.compile — tidak perlu apt-get lagi.
# - ffmpeg STATIS (sudah termasuk encoder libmp3lame) disalin dari stage terpisah
#   (multi-stage) => tanpa ratusan MB library video/X11 dari apt, dan karena
#   image final tidak menjalankan apt-get sama sekali, tidak ada cache apt tersisa.
# - pip --no-cache-dir; voxcpm dipasang --no-deps (tanpa gradio/funasr/
#   modelscope/datasets yang hanya dipakai demo web & training).
# - Bobot model (~4,96 GB) TIDAK dibake ke image: diunduh sekali ke Network
#   Volume (/runpod-volume) lalu dipakai ulang oleh setiap cold start.
# =============================================================================

ARG BASE_IMAGE=pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime
ARG FFMPEG_IMAGE=mwader/static-ffmpeg:9.0.2-1

# ---------- Stage 1: biner ffmpeg statis (dengan libmp3lame) ----------
FROM ${FFMPEG_IMAGE} AS ffmpeg

# ---------- Stage 2: image final worker ----------
FROM ${BASE_IMAGE} AS runtime

ARG VOXCPM_VERSION=2.0.3

LABEL org.opencontainers.image.title="marclabs-tts" \
      org.opencontainers.image.description="RunPod Serverless Indonesian TTS (VoxCPM2) with zero-shot voice cloning, MP3 output"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_ROOT_USER_ACTION=ignore \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    HF_XET_HIGH_PERFORMANCE=1 \
    TOKENIZERS_PARALLELISM=false \
    RUNPOD_LOG_LEVEL=INFO \
    LOG_LEVEL=INFO \
    FFMPEG_BIN=/usr/local/bin/ffmpeg

# Hanya biner ffmpeg yang disalin (ffprobe tidak dipakai) => hemat ~60 MB.
COPY --from=ffmpeg /ffmpeg /usr/local/bin/ffmpeg

WORKDIR /app

COPY requirements.txt /app/requirements.txt

# 1) Kunci torch/torchaudio ke versi bawaan base image (constraints) agar pip
#    tidak pernah mengunduh ulang wheel CUDA berukuran gigabyte.
# 2) Pasang dependensi runtime, lalu voxcpm tanpa dependensi beratnya.
# 3) Verifikasi saat build: semua import inferensi berhasil, ffmpeg punya
#    libmp3lame, dan gcc tersedia untuk torch.compile (Triton).
RUN set -eux; \
    python -c "import torch, torchaudio; print(f'torch=={torch.__version__}'); print(f'torchaudio=={torchaudio.__version__}')" > /tmp/constraints.txt; \
    cat /tmp/constraints.txt; \
    pip install -c /tmp/constraints.txt -r /app/requirements.txt; \
    pip install --no-deps "voxcpm==${VOXCPM_VERSION}"; \
    python -c "import torch, torchaudio, runpod, librosa, soundfile, numpy, transformers, huggingface_hub; from voxcpm import VoxCPM; from voxcpm.model.voxcpm2 import VoxCPM2Model; print('imports OK | torch', torch.__version__, '| transformers', transformers.__version__, '| numpy', numpy.__version__)"; \
    ffmpeg -hide_banner -encoders | grep -q libmp3lame; \
    command -v gcc; \
    gcc --version > /dev/null; \
    rm -rf /tmp/constraints.txt /root/.cache

COPY handler.py tts_engine.py script_parser.py audio_utils.py test_input.json /app/

# Pre-compile bytecode aplikasi agar import saat cold start lebih cepat.
RUN python -m compileall -q /app

CMD ["python", "-u", "/app/handler.py"]
