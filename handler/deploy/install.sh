#!/usr/bin/env bash
# Installer layer MCP marclabs-tts untuk VPS Ubuntu (24.04+, atau 22.04 dengan python3.11) / Debian 12+.
# Jalankan sebagai root dari folder hasil upload:
#   bash deploy/install.sh
# Variabel opsional:
#   DOMAIN=tts.domainanda.com   domain sendiri (A record -> IP VPS). Default: <ip-dengan-strip>.sslip.io
#   PUBLIC_IP=194.233.77.133    IP publik untuk domain sslip.io (default: dideteksi otomatis)
#   RUNPOD_API_KEY=...          bila kosong, installer menanyakannya (input tersembunyi)
#   ACME_EMAIL=anda@email.com   email akun sertifikat; mengaktifkan cadangan ZeroSSL bila Let's Encrypt gagal
#   PYTHON=python3.12           interpreter untuk venv (harus >= 3.11)
#   SKIP_CADDY=1                jangan pasang/atur Caddy (pakai reverse proxy HTTPS sendiri, mis. nginx)
#   SKIP_HTTPS_CHECK=1          lewati cek https://DOMAIN/healthz di akhir (mis. DNS belum siap)
# Aman dijalankan ulang (update kode): konfigurasi /etc/marclabs-mcp/env dipertahankan.
set -euo pipefail
umask 022

APP_DIR=/opt/marclabs-mcp
DATA_DIR=/var/lib/marclabs-mcp
CONF_DIR=/etc/marclabs-mcp
ENV_FILE=$CONF_DIR/env
SERVICE=marclabs-mcp
SVC_USER=marclabs
CADDY_SITES=/etc/caddy/sites
SITE_FILE=$CADDY_SITES/marclabs-mcp.caddy
MAIN_CADDYFILE=/etc/caddy/Caddyfile
MIN_CADDY=2.11.8
SRC_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python3}

say()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[!] %s\033[0m\n' "$*"; }
die()  { printf '\033[1;31m[x] %s\033[0m\n' "$*" >&2; exit 1; }

[ "$(id -u)" -eq 0 ] || die "Jalankan sebagai root (mis. ssh root@IP lalu bash deploy/install.sh)."
[ -f "$SRC_DIR/marclabs_mcp/server.py" ] || die "Folder sumber tidak lengkap: $SRC_DIR"
. /etc/os-release
case "${ID:-}" in ubuntu|debian) ;; *) die "Installer ini untuk Ubuntu/Debian (terdeteksi: ${ID:-?})." ;; esac

# ---------------------------------------------------------------------------------------- port 80/443
if [ -z "${SKIP_CADDY:-}" ]; then
  say "Memeriksa port 80/443"
  busy=$(ss -ltnpH '( sport = :80 or sport = :443 )' 2>/dev/null | grep -v caddy || true)
  if [ -n "$busy" ]; then
    echo "$busy"
    die "Port 80/443 sudah dipakai program lain (nginx/apache?). Hentikan dulu, atau pasang di belakang
     reverse proxy yang ada: SKIP_CADDY=1 DOMAIN=... bash deploy/install.sh (lihat README 'Sudah punya nginx')."
  fi
fi

# ---------------------------------------------------------------------------------------- Python >= 3.11
say "Memasang paket dasar & memeriksa Python"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3 python3-venv curl ca-certificates gnupg >/dev/null
py_ok() { "$1" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1; }
if ! py_ok "$PYTHON" && [ "$PYTHON" = python3 ] && apt-cache show python3.11 >/dev/null 2>&1; then
  say "python3 sistem lebih tua dari 3.11; memasang python3.11 dari repo distro"
  apt-get install -y -qq python3.11 python3.11-venv >/dev/null
  PYTHON=python3.11
fi
py_ok "$PYTHON" || die "Butuh Python >= 3.11 (interpreter '$PYTHON' tidak ada atau terlalu tua).
     Pasang python3.11/python3.12 + paket venv-nya, lalu: PYTHON=python3.11 bash deploy/install.sh"
if ! "$PYTHON" -c 'import sys; raise SystemExit(0 if sys.version_info.releaselevel == "final" else 1)'; then
  warn "$("$PYTHON" -V 2>&1) adalah versi pra-rilis (python3.11 bawaan Ubuntu 22.04) tanpa perbaikan keamanan.
    Disarankan Ubuntu 24.04 / Debian 12, atau python3.11 dari PPA deadsnakes lalu PYTHON=python3.11."
fi

# ---------------------------------------------------------------------------------------- Caddy >= 2.11.8
version_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n1)" = "$2" ]; }  # $1 >= $2
caddy_version() { caddy version 2>/dev/null | sed -n 's/^v\{0,1\}\([0-9][0-9.]*\).*/\1/p' | head -n1; }
if [ -z "${SKIP_CADDY:-}" ]; then
  current=""
  command -v caddy >/dev/null 2>&1 && current=$(caddy_version || true)
  if [ -z "$current" ] || ! version_ge "$current" "$MIN_CADDY"; then
    say "Memasang/memperbarui Caddy dari repo resmi (butuh >= $MIN_CADDY; terpasang: ${current:-belum ada})"
    if [ ! -f /etc/apt/sources.list.d/caddy-stable.list ]; then
      apt-get install -y -qq debian-keyring debian-archive-keyring apt-transport-https >/dev/null
      curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' \
        | gpg --dearmor --yes -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
      curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' \
        > /etc/apt/sources.list.d/caddy-stable.list
      chmod 644 /usr/share/keyrings/caddy-stable-archive-keyring.gpg /etc/apt/sources.list.d/caddy-stable.list
      apt-get update -qq
    fi
    apt-get install -y -qq caddy >/dev/null
    current=$(caddy_version || true)
  fi
  version_ge "${current:-0}" "$MIN_CADDY" || warn "Caddy ${current:-?} lebih tua dari $MIN_CADDY (perbaikan body HTTP/2 untuk webhook). Perbarui Caddy."
fi

# ---------------------------------------------------------------------------------------- user & kode
say "Menyalin aplikasi ke $APP_DIR"
id -u "$SVC_USER" >/dev/null 2>&1 || useradd --system --home-dir "$DATA_DIR" --shell /usr/sbin/nologin "$SVC_USER"
install -d -m 755 "$APP_DIR"
install -d -o "$SVC_USER" -g "$SVC_USER" -m 750 "$DATA_DIR"
rm -rf "$APP_DIR/marclabs_mcp" "$APP_DIR/scripts"
cp -r "$SRC_DIR/marclabs_mcp" "$SRC_DIR/scripts" "$SRC_DIR/requirements.txt" "$SRC_DIR/lexicon.json" "$APP_DIR/"
tr -d '\r' < "$SRC_DIR/.env.example" > "$APP_DIR/.env.example"
find "$APP_DIR/marclabs_mcp" "$APP_DIR/scripts" -name '__pycache__' -type d -prune -exec rm -rf {} +
CODE_PATHS=("$APP_DIR/marclabs_mcp" "$APP_DIR/scripts" "$APP_DIR/requirements.txt" "$APP_DIR/lexicon.json" "$APP_DIR/.env.example")
chown -R root:root "${CODE_PATHS[@]}"
chmod -R u=rwX,go=rX "${CODE_PATHS[@]}"

want=$("$PYTHON" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
have=""
if [ -x "$APP_DIR/venv/bin/python" ]; then
  have=$("$APP_DIR/venv/bin/python" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || true)
fi
if [ "$have" != "$want" ] || ! "$APP_DIR/venv/bin/python" -m pip --version >/dev/null 2>&1; then
  say "Membuat venv (Python $want)"
  rm -rf "$APP_DIR/venv"
  "$PYTHON" -m venv "$APP_DIR/venv"
fi
"$APP_DIR/venv/bin/python" -m pip install -q --disable-pip-version-check --upgrade pip >/dev/null
"$APP_DIR/venv/bin/python" -m pip install -q --disable-pip-version-check -r "$APP_DIR/requirements.txt"
chown -R root:root "$APP_DIR/venv"
chmod -R u=rwX,go=rX "$APP_DIR/venv"

# ---------------------------------------------------------------------------------------- domain
is_private_ip() {
  python3 -c 'import ipaddress, sys
ip = ipaddress.ip_address(sys.argv[1])
raise SystemExit(0 if (ip.is_private or ip.is_loopback or ip.is_link_local or ip in ipaddress.ip_network("100.64.0.0/10")) else 1)' "$1"
}
if [ -z "${DOMAIN:-}" ]; then
  if [ -z "${PUBLIC_IP:-}" ] && [ -f "$ENV_FILE" ] && grep -q '^PUBLIC_BASE_URL=https://' "$ENV_FILE" \
     && ! grep -q '^PUBLIC_BASE_URL=https://tts.domainanda.com' "$ENV_FILE"; then
    DOMAIN=$(sed -n 's#^PUBLIC_BASE_URL=https://\([^/]*\).*#\1#p' "$ENV_FILE")
    if [[ "$DOMAIN" =~ ^([0-9]+)-([0-9]+)-([0-9]+)-([0-9]+)\.sslip\.io$ ]] \
       && is_private_ip "${BASH_REMATCH[1]}.${BASH_REMATCH[2]}.${BASH_REMATCH[3]}.${BASH_REMATCH[4]}"; then
      die "Domain tersimpan $DOMAIN menunjuk IP non-publik. Jalankan dengan PUBLIC_IP=<IP publik> atau DOMAIN=..."
    fi
  else
    PUBLIC_IP=${PUBLIC_IP:-$(curl -fsS4 --max-time 10 https://api.ipify.org || true)}
    [[ "$PUBLIC_IP" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "Gagal mendeteksi IP publik; isi PUBLIC_IP=... atau DOMAIN=..."
    if is_private_ip "$PUBLIC_IP"; then
      die "$PUBLIC_IP bukan IP publik (privat/VPN). Isi PUBLIC_IP=<IP publik VPS> atau DOMAIN=..."
    fi
    DOMAIN="${PUBLIC_IP//./-}.sslip.io"
  fi
fi
[[ "$DOMAIN" =~ ^[A-Za-z0-9.-]+$ ]] || die "DOMAIN tidak valid: $DOMAIN"
say "Domain: $DOMAIN"
if [[ "$DOMAIN" == *.sslip.io ]]; then
  warn "sslip.io berbagi satu kuota Let's Encrypt dengan semua penggunanya; penerbitan sertifikat kadang gagal.
    Isi ACME_EMAIL (cadangan ZeroSSL) atau, lebih andal, pakai domain sendiri: DOMAIN=tts.domainanda.com"
fi

# ---------------------------------------------------------------------------------------- konfigurasi
say "Konfigurasi $ENV_FILE"
install -d -o root -g "$SVC_USER" -m 750 "$CONF_DIR"
if [ ! -f "$ENV_FILE" ]; then
  tr -d '\r' < "$SRC_DIR/.env.example" > "$ENV_FILE"
fi
chown root:"$SVC_USER" "$ENV_FILE"
chmod 640 "$ENV_FILE"
set_env() {  # set_env KEY VALUE  (nilai tanpa karakter baris baru)
  local key=$1 value=$2
  if grep -q "^${key}=" "$ENV_FILE"; then
    KEY="$key" VALUE="$value" python3 - "$ENV_FILE" <<'PY'
import os, sys
path, key, value = sys.argv[1], os.environ["KEY"], os.environ["VALUE"]
lines = open(path, encoding="utf-8").read().splitlines()
lines = [f"{key}={value}" if line.startswith(f"{key}=") else line for line in lines]
open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
PY
  else
    printf '%s=%s\n' "$key" "$value" >> "$ENV_FILE"
  fi
}
rand() { python3 -c 'import secrets; print(secrets.token_urlsafe(36))'; }
grep -q '^MCP_AUTH_TOKEN=GANTI' "$ENV_FILE" && set_env MCP_AUTH_TOKEN "$(rand)"
grep -q '^WEBHOOK_SECRET=GANTI' "$ENV_FILE" && set_env WEBHOOK_SECRET "$(rand)"
set_env PUBLIC_BASE_URL "https://$DOMAIN"
if [ -n "${RUNPOD_API_KEY:-}" ]; then
  set_env RUNPOD_API_KEY "$RUNPOD_API_KEY"
elif grep -q '^RUNPOD_API_KEY=GANTI' "$ENV_FILE" && [ -t 0 ]; then
  read -r -s -p "Tempel RUNPOD_API_KEY (input tidak ditampilkan): " key; echo
  [ -n "$key" ] && set_env RUNPOD_API_KEY "$key"
fi

# ---------------------------------------------------------------------------------------- systemd
say "Memasang service systemd $SERVICE"
tr -d '\r' < "$SRC_DIR/deploy/marclabs-mcp.service" > /etc/systemd/system/$SERVICE.service
chmod 644 /etc/systemd/system/$SERVICE.service
systemctl daemon-reload
systemctl enable "$SERVICE" >/dev/null 2>&1
if grep -q '^RUNPOD_API_KEY=GANTI' "$ENV_FILE"; then
  warn "RUNPOD_API_KEY belum diisi. Edit $ENV_FILE lalu: systemctl restart $SERVICE"
else
  systemctl restart "$SERVICE"
fi

# ---------------------------------------------------------------------------------------- Caddy (HTTPS)
if [ -n "${SKIP_CADDY:-}" ]; then
  warn "SKIP_CADDY=1: arahkan reverse proxy HTTPS untuk $DOMAIN ke 127.0.0.1:8787 (body maks >= 20 MB)."
else
  say "Mengatur Caddy (HTTPS otomatis) untuk $DOMAIN"
  install -d -m 755 "$CADDY_SITES"
  if [ -z "${ACME_EMAIL:-}" ] && [ -f "$SITE_FILE" ]; then
    ACME_EMAIL=$(sed -n 's/^[[:space:]]*tls \([^[:space:]]*@[^[:space:]]*\)$/\1/p' "$SITE_FILE" | head -n1)
  fi
  if [ -z "${ACME_EMAIL:-}" ] && [ -t 0 ]; then
    read -r -p "Email untuk sertifikat HTTPS (opsional, disarankan untuk sslip.io; Enter = lewati): " ACME_EMAIL
  fi
  if [ -n "${ACME_EMAIL:-}" ]; then
    [[ "$ACME_EMAIL" =~ ^[^[:space:]@]+@[^[:space:]@]+\.[^[:space:]@]+$ ]] || die "ACME_EMAIL tidak valid: $ACME_EMAIL"
    TLS_LINE="tls $ACME_EMAIL"
  else
    TLS_LINE="# tls email@anda.com  (isi agar Caddy bisa memakai cadangan ZeroSSL)"
  fi
  # Installer "memiliki" Caddyfile utama bila belum ada, masih bawaan paket, atau dibuat installer ini.
  MANAGED_HEADER="# Dikelola installer marclabs-mcp."
  OWN_MAIN=""
  if [ ! -f "$MAIN_CADDYFILE" ] || head -n1 "$MAIN_CADDYFILE" | grep -qF "$MANAGED_HEADER"; then
    OWN_MAIN=1
  else
    pristine=$( (dpkg-query -W -f='${Conffiles}\n' caddy 2>/dev/null || true) | awk '$1=="/etc/caddy/Caddyfile"{print $2}')
    current_md5=$(md5sum "$MAIN_CADDYFILE" | awk '{print $1}')
    if [ -n "$pristine" ] && [ "$pristine" = "$current_md5" ]; then OWN_MAIN=1; fi
  fi
  if [ -n "$OWN_MAIN" ]; then
    # Error route di Caddy berlaku per server (semua situs di :443), jadi hanya dipasang bila tidak ada situs lain.
    ERRORS_BLOCK=$'handle_errors {\n\t\trespond "{err.status_code} {err.status_text}"\n\t}'
  else
    ERRORS_BLOCK="# handle_errors tidak dipasang: Caddyfile utama berisi situs lain (lihat README bagian Keamanan)."
  fi
  NEW_SITE=$(mktemp)
  DOMAIN="$DOMAIN" TLS_LINE="$TLS_LINE" ERRORS_BLOCK="$ERRORS_BLOCK" python3 - "$SRC_DIR/deploy/Caddyfile.template" "$NEW_SITE" <<'PY'
import os, sys
src, dst = sys.argv[1], sys.argv[2]
text = open(src, encoding="utf-8").read().replace("\r", "")
for key in ("DOMAIN", "TLS_LINE", "ERRORS_BLOCK"):
    text = text.replace(f"__{key}__", os.environ[key])
open(dst, "w", encoding="utf-8").write(text)
PY
  # Cadangan disimpan DI LUAR folder sites/ (yang di-import Caddy) agar tidak terbaca sebagai situs kedua.
  STAMP=$(date +%Y%m%d%H%M%S)
  BACKUP_DIR=/var/backups/marclabs-mcp
  install -d -m 700 "$BACKUP_DIR"
  SITE_BAK=""
  MAIN_BAK=""
  [ -f "$SITE_FILE" ] && { SITE_BAK="$BACKUP_DIR/marclabs-mcp.caddy.$STAMP"; cp -p "$SITE_FILE" "$SITE_BAK"; }
  [ -f "$MAIN_CADDYFILE" ] && { MAIN_BAK="$BACKUP_DIR/Caddyfile.$STAMP"; cp -p "$MAIN_CADDYFILE" "$MAIN_BAK"; }
  install -m 644 "$NEW_SITE" "$SITE_FILE"
  rm -f "$NEW_SITE"
  IMPORT_LINE="import $CADDY_SITES/*.caddy"
  if [ -n "$OWN_MAIN" ]; then
    # Global: sembunyikan log WARN reverse_proxy (mis. unduhan MP3 yang dibatalkan) yang memuat URI berisi token.
    cat > "$MAIN_CADDYFILE" <<CF
$MANAGED_HEADER Site ada di $CADDY_SITES/ (jangan edit; tambahkan situs lain di folder itu sebagai *.caddy).
{
	log default {
		exclude http.handlers.reverse_proxy
	}
}
$IMPORT_LINE
CF
    [ -n "$MAIN_BAK" ] && say "Caddyfile utama dikelola installer. Cadangan versi sebelumnya: $MAIN_BAK"
  elif ! grep -qE "^[[:space:]]*import $CADDY_SITES/\*(\.caddy)?[[:space:]]*$" "$MAIN_CADDYFILE"; then
    printf '\n# Ditambahkan installer marclabs-mcp\n%s\n' "$IMPORT_LINE" >> "$MAIN_CADDYFILE"
    say "Caddyfile Anda dipertahankan; hanya baris import ditambahkan. Cadangan: $MAIN_BAK"
    warn "Karena Caddyfile berisi situs lain, log error Caddy bisa memuat URI berisi token saat error 502.
    Pakai metode header Bearer untuk connector (header Authorization selalu disensor Caddy)."
  fi
  chmod 644 "$MAIN_CADDYFILE" "$SITE_FILE"
  VALIDATE_LOG=$(mktemp)
  if ! caddy validate --config "$MAIN_CADDYFILE" --adapter caddyfile >"$VALIDATE_LOG" 2>&1; then
    if [ -n "$MAIN_BAK" ]; then cp -p "$MAIN_BAK" "$MAIN_CADDYFILE"; else rm -f "$MAIN_CADDYFILE"; fi
    if [ -n "$SITE_BAK" ]; then cp -p "$SITE_BAK" "$SITE_FILE"; else rm -f "$SITE_FILE"; fi
    tail -n 5 "$VALIDATE_LOG" >&2 || true
    rm -f "$VALIDATE_LOG"
    die "Konfigurasi Caddy tidak valid (mis. domain sudah dipakai site lain). Semua perubahan Caddy dibatalkan."
  fi
  rm -f "$VALIDATE_LOG"
  systemctl enable caddy >/dev/null 2>&1
  systemctl reload caddy 2>/dev/null || systemctl restart caddy
fi

# ---------------------------------------------------------------------------------------- firewall
if command -v ufw >/dev/null 2>&1 && ufw status | grep -q 'Status: active'; then
  say "Membuka port 80 dan 443 di ufw"
  ufw allow 80/tcp >/dev/null
  ufw allow 443/tcp >/dev/null
fi

# ---------------------------------------------------------------------------------------- cek
say "Mengecek https://$DOMAIN/healthz (sertifikat bisa butuh ±30 detik)"
ok=""
[ -n "${SKIP_HTTPS_CHECK:-}" ] && ok=skip
for _ in $(seq 1 30); do
  [ -n "$ok" ] && break
  if curl -fsS --max-time 5 "https://$DOMAIN/healthz" >/dev/null 2>&1; then ok=1; break; fi
  sleep 3
done
if [ "$ok" = 1 ]; then
  say "Selesai. Server aktif di https://$DOMAIN"
elif [ -z "$ok" ]; then
  warn "https://$DOMAIN/healthz belum menjawab. Cek: journalctl -u $SERVICE -n 50 ; journalctl -u caddy -n 50"
fi
CONNECTOR_URL="https://$DOMAIN/mcp"
PREFILL=$(python3 -c 'import sys, urllib.parse as u
print("https://claude.ai/customize/connectors?modal=add-custom-connector&connectorName="
      + u.quote("Marclabs TTS") + "&connectorUrl=" + u.quote(sys.argv[1], safe=""))' "$CONNECTOR_URL")
cat <<EOF

Tambahkan ke claude.ai:
  1. Buka: $PREFILL
     (atau Customize > Connectors > + Add > Add custom connector)
  2. URL : $CONNECTOR_URL
  3. Sign-in method: pilih "API key", kirim sebagai "Authorization: Bearer", isi token.
     Bila pilihan API key tidak ada: pilih "No sign-in", lalu di Request headers tambahkan
     authorization = Bearer <token>   (buka "Advanced" bila tersembunyi).
  Lihat token : grep MCP_AUTH_TOKEN $ENV_FILE
  Cadangan tanpa header (kurang disarankan): https://$DOMAIN/mcp/<token>

Uji dari VPS:
  export MCP_AUTH_TOKEN=\$(grep -oP '^MCP_AUTH_TOKEN=\K.*' $ENV_FILE)
  $APP_DIR/venv/bin/python $APP_DIR/scripts/smoke_test.py --url $CONNECTOR_URL
EOF
