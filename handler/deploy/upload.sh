#!/usr/bin/env bash
# Upload folder handler/ ke VPS lalu (opsional) jalankan installer.
#   bash deploy/upload.sh root@194.233.77.133            # upload saja
#   bash deploy/upload.sh root@194.233.77.133 --install  # upload + install (interaktif, minta RUNPOD_API_KEY)
#   bash deploy/upload.sh root@194.233.77.133 --docker   # upload + deploy Docker di belakang nginx-proxy
# Variabel DOMAIN, PUBLIC_IP, ACME_EMAIL, PYTHON, SKIP_CADDY, SKIP_HTTPS_CHECK, HOST_PORT diteruskan ke installer
# bila diisi, mis.: DOMAIN=tts.domainanda.com bash deploy/upload.sh root@IP --install
set -euo pipefail
TARGET=${1:?"Pakai: bash deploy/upload.sh root@IP [--install|--docker]"}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
REMOTE_DIR=/root/marclabs-handler

tar -C "$HERE" --exclude='__pycache__' --exclude='.pytest_cache' --exclude='*.pyc' --exclude='*.mp3' \
  --exclude='.env' --exclude='.venv' --exclude='data' -czf - . \
  | ssh "$TARGET" "rm -rf $REMOTE_DIR && mkdir -p $REMOTE_DIR && tar -C $REMOTE_DIR --no-same-owner -xzf -"
echo "Terunggah ke $TARGET:$REMOTE_DIR"

envs=""
for name in DOMAIN PUBLIC_IP ACME_EMAIL PYTHON SKIP_CADDY SKIP_HTTPS_CHECK HOST_PORT; do
  if [ -n "${!name:-}" ]; then
    envs+="$name=$(printf '%q' "${!name}") "
  fi
done
case "${2:-}" in
  --install) ssh -t "$TARGET" "${envs}bash $REMOTE_DIR/deploy/install.sh" ;;
  --docker)  ssh -t "$TARGET" "${envs}bash $REMOTE_DIR/deploy/docker-deploy.sh" ;;
  *) echo "Lanjut: ssh -t $TARGET 'bash $REMOTE_DIR/deploy/docker-deploy.sh'  (atau deploy/install.sh untuk mode systemd)" ;;
esac
