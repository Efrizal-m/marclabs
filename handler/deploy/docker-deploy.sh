#!/usr/bin/env bash
# Deploy marclabs-mcp sebagai container Docker di belakang nginx-proxy + acme-companion yang sudah ada
# di VPS (network proxy-net, sama seperti logokithub-server). Jalankan sebagai root dari folder upload:
#   bash deploy/docker-deploy.sh
# Variabel opsional:
#   DOMAIN=ai.efrizal.my.id     domain publik (A record -> IP VPS). Default: ai.efrizal.my.id
#   RUNPOD_API_KEY=...          bila kosong & env belum berisi key, installer menanyakannya (input tersembunyi)
#   MARCLABS_ENV_FILE=...       lokasi env file (default /etc/marclabs-mcp/env, dipakai juga oleh mode systemd)
#   HOST_PORT=8787              port lokal VPS (127.0.0.1) untuk smoke test
#   SKIP_HTTPS_CHECK=1          lewati cek https://DOMAIN/healthz di akhir
# Aman dijalankan ulang (update kode): env file dan volume data dipertahankan.
set -euo pipefail
umask 077

DOMAIN=${DOMAIN:-ai.efrizal.my.id}
ENV_FILE=${MARCLABS_ENV_FILE:-/etc/marclabs-mcp/env}
HOST_PORT=${HOST_PORT:-8787}
SRC_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
COMPOSE=(docker compose -f "$SRC_DIR/docker-compose.yml")
export DOMAIN MARCLABS_ENV_FILE="$ENV_FILE" HOST_PORT

say()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[!] %s\033[0m\n' "$*"; }
die()  { printf '\033[1;31m[x] %s\033[0m\n' "$*" >&2; exit 1; }

[ "$(id -u)" -eq 0 ] || die "Jalankan sebagai root."
[[ "$DOMAIN" =~ ^[A-Za-z0-9.-]+$ ]] || die "DOMAIN tidak valid: $DOMAIN"
command -v docker >/dev/null 2>&1 || die "Docker belum terpasang."
docker compose version >/dev/null 2>&1 || die "Plugin 'docker compose' belum terpasang."

# ---------------------------------------------------------------------------------------- systemd lama
if systemctl is-active --quiet marclabs-mcp 2>/dev/null; then
  die "Service systemd marclabs-mcp (mode non-Docker) sedang jalan. Matikan dulu:
     systemctl disable --now marclabs-mcp"
fi

# ---------------------------------------------------------------------------------------- network
say "Memeriksa network proxy-net"
docker network inspect proxy-net >/dev/null 2>&1 || docker network create proxy-net >/dev/null
proxy=""
for c in $(docker ps -q); do
  if docker inspect --format '{{range .Mounts}}{{.Destination}} {{end}}' "$c" | grep -qw '/etc/nginx/vhost.d'; then
    if docker exec "$c" sh -c 'command -v nginx' >/dev/null 2>&1; then
      proxy=$(docker inspect --format '{{.Name}}' "$c" | sed 's#^/##')
      break
    fi
  fi
done
if [ -z "$proxy" ]; then
  warn "Container nginx-proxy (dengan /etc/nginx/vhost.d) tidak ditemukan. Container tetap dijalankan,
    tetapi HTTPS untuk $DOMAIN baru aktif setelah nginx-proxy + acme-companion jalan di network proxy-net."
else
  echo "nginx-proxy: $proxy"
  docker inspect --format '{{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}' "$proxy" | grep -qw proxy-net \
    || warn "Container $proxy tidak terhubung ke network proxy-net; domain tidak akan diteruskan ke marclabs-mcp."
fi

# ---------------------------------------------------------------------------------------- env file
say "Menyiapkan $ENV_FILE"
rand() { head -c 36 /dev/urandom | base64 | tr '+/' '-_' | tr -d '=\n'; }
set_env() {  # set_env KEY VALUE (ganti baris yang ada, atau tambahkan)
  local tmp
  tmp=$(mktemp)
  awk -v k="$1" -v v="$2" 'BEGIN { done = 0 }
    $0 ~ "^" k "=" { print k "=" v; done = 1; next } { print }
    END { if (!done) print k "=" v }' "$ENV_FILE" > "$tmp"
  cat "$tmp" > "$ENV_FILE"
  rm -f "$tmp"
}
if [ ! -f "$ENV_FILE" ]; then
  install -d -m 750 "$(dirname "$ENV_FILE")"
  tr -d '\r' < "$SRC_DIR/.env.example" > "$ENV_FILE"
fi
chmod 600 "$ENV_FILE"
grep -q '^MCP_AUTH_TOKEN=GANTI' "$ENV_FILE" && set_env MCP_AUTH_TOKEN "$(rand)"
grep -q '^WEBHOOK_SECRET=GANTI' "$ENV_FILE" && set_env WEBHOOK_SECRET "$(rand)"
set_env PUBLIC_BASE_URL "https://$DOMAIN"
if [ -n "${RUNPOD_API_KEY:-}" ]; then
  set_env RUNPOD_API_KEY "$RUNPOD_API_KEY"
elif grep -q '^RUNPOD_API_KEY=GANTI' "$ENV_FILE" && [ -t 0 ]; then
  read -r -s -p "Tempel RUNPOD_API_KEY (input tidak ditampilkan): " key; echo
  [ -n "$key" ] && set_env RUNPOD_API_KEY "$key"
fi
grep -q '^RUNPOD_API_KEY=GANTI' "$ENV_FILE" \
  && die "RUNPOD_API_KEY belum diisi. Edit $ENV_FILE (atau RUNPOD_API_KEY=... bash $0), lalu jalankan ulang."

# ---------------------------------------------------------------------------------------- nginx-proxy
# Disalin sebelum container dibuat ulang: nginx-proxy hanya meng-include file vhost.d yang sudah ada
# saat konfigurasi dibuat (setiap ada container start/stop).
if [ -n "$proxy" ]; then
  say "Memasang pengaturan nginx untuk $DOMAIN (body 20 MB, timeout 300 s, tanpa access log)"
  tr -d '\r' < "$SRC_DIR/deploy/nginx-proxy-location.conf" > "$SRC_DIR/deploy/.location.tmp"
  chmod 644 "$SRC_DIR/deploy/.location.tmp"
  docker cp "$SRC_DIR/deploy/.location.tmp" "$proxy:/etc/nginx/vhost.d/${DOMAIN}_location"
  rm -f "$SRC_DIR/deploy/.location.tmp"
fi

# ---------------------------------------------------------------------------------------- container
say "Build & menjalankan container marclabs-mcp"
"${COMPOSE[@]}" up -d --build --force-recreate --remove-orphans

say "Menunggu /healthz lokal"
ok=""
for _ in $(seq 1 30); do
  if curl -fsS --max-time 3 "http://127.0.0.1:$HOST_PORT/healthz" >/dev/null 2>&1; then ok=1; break; fi
  sleep 2
done
if [ -z "$ok" ]; then
  docker logs --tail 40 marclabs-mcp || true
  die "Container tidak sehat (lihat log di atas)."
fi
echo "OK: http://127.0.0.1:$HOST_PORT/healthz"

if [ -n "$proxy" ]; then
  if docker exec "$proxy" nginx -t >/dev/null 2>&1; then
    docker exec "$proxy" grep -q "${DOMAIN}_location" /etc/nginx/conf.d/default.conf 2>/dev/null \
      || warn "Konfigurasi nginx-proxy belum meng-include ${DOMAIN}_location (cek template nginx-proxy)."
  else
    docker exec "$proxy" nginx -t || true
    warn "nginx -t di $proxy gagal; cek pesan di atas."
  fi
fi

# ---------------------------------------------------------------------------------------- HTTPS
if [ -z "${SKIP_HTTPS_CHECK:-}" ]; then
  say "Menunggu sertifikat & https://$DOMAIN/healthz (acme-companion, bisa 1-3 menit)"
  ok=""
  for _ in $(seq 1 36); do
    if curl -fsS --max-time 8 "https://$DOMAIN/healthz" >/dev/null 2>&1; then ok=1; break; fi
    sleep 5
  done
  if [ -n "$ok" ]; then
    echo "OK: https://$DOMAIN/healthz"
  else
    warn "https://$DOMAIN/healthz belum bisa diakses. Cek: DNS $DOMAIN -> IP VPS, log acme-companion
    (docker logs <acme-companion>), dan Cloudflare (lihat README bagian Docker)."
  fi
fi

enc=$(python3 -c 'import sys, urllib.parse as u; print(u.quote(sys.argv[1], safe=""))' "https://$DOMAIN/mcp" 2>/dev/null \
  || echo "https%3A%2F%2F$DOMAIN%2Fmcp")
cat <<EOF

Selesai. Hubungkan ke claude.ai:
  https://claude.ai/customize/connectors?modal=add-custom-connector&connectorName=Marclabs%20TTS&connectorUrl=$enc
  URL   : https://$DOMAIN/mcp
  Token : grep MCP_AUTH_TOKEN $ENV_FILE   (kirim sebagai header Authorization: Bearer <token>)

Log    : docker logs -f marclabs-mcp
Restart: docker restart marclabs-mcp   (setelah mengubah $ENV_FILE: bash $0)
Smoke  : docker exec marclabs-mcp python scripts/smoke_test.py --url http://127.0.0.1:8787/mcp
EOF
