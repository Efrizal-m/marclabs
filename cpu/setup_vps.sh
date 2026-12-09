#!/usr/bin/env bash
# =============================================================================
# setup_vps.sh - pasang marclabs-tts versi CPU di VPS Ubuntu 22.04 / 24.04 (juga Ubuntu di WSL2).
#
# Jalankan dari folder aplikasi (isi folder cpu/ yang sudah di-upload), sebagai root lewat sudo:
#   sudo bash setup_vps.sh                    paket, swap, venv + dependensi, .env, folder data
#   sudo bash setup_vps.sh --service          + pasang, aktifkan & start service systemd marclabs-tts
#   sudo bash setup_vps.sh --download-model   + unduh model VoxCPM2 (~5 GB) sekarang juga
#   sudo bash setup_vps.sh --help             semua opsi
#
# Aman dijalankan berulang (idempotent): langkah yang sudah beres dilewati. Semua file di folder
# aplikasi (.venv, .env, data/) dibuat atas nama user yang memanggil sudo, bukan root.
# =============================================================================

if [ -z "${BASH_VERSION:-}" ]; then
    echo "Jalankan dengan bash: sudo bash setup_vps.sh" >&2
    exit 2
fi

set -euo pipefail

SERVICE_NAME=marclabs-tts
TORCH_VERSION=2.10.0
TORCHAUDIO_VERSION=2.10.0
VOXCPM_VERSION=2.0.3
TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
APT_PACKAGES=(python3 python3-venv python3-dev ffmpeg)
SWAPFILE=/swapfile
DEFAULT_SWAP_GB=8
# WSL2 (swap diatur dari Windows): peringatan bila RAM + swap total di bawah angka ini.
SWAP_THRESHOLD_GB=12
# Sama dengan default MEMORY_REQUIRED_GB (bfloat16) di tts_engine.py: RAM bebas + swap bebas minimum.
REQUIRED_GB=11.5
# Cadangan di atas REQUIRED_GB untuk OS, sshd, dan proses server sebelum model dimuat (keputusan menambah swap).
SWAP_MARGIN_GB=1
SYSCTL_FILE=/etc/sysctl.d/99-marclabs-tts.conf
FSTAB=/etc/fstab
UNIT_PATH=/etc/systemd/system/$SERVICE_NAME.service
GIB_KB=1048576
# RAM fisik (MemTotal) di bawah 7,5 GiB (mis. VPS 6 GB): .env baru dibuat dengan LOW_MEMORY=1 (mode hemat RAM).
LOW_MEMORY_RAM_KB=7864320
MEMINFO_FILE=/proc/meminfo

APP_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
VENV_DIR=$APP_DIR/.venv
VENV_PY=$VENV_DIR/bin/python
ENV_FILE=$APP_DIR/.env

OPT_SERVICE=0
OPT_DOWNLOAD=0
OPT_NO_SWAP=0
OPT_SWAP_GB=
OPT_USER=

APP_USER=
APP_GROUP=
APP_HOME=
DATA_DIR=
STEP_NO=0
WARNINGS=()

if [[ -t 1 ]]; then
    BOLD=$'\033[1m'
    RESET=$'\033[0m'
else
    BOLD=
    RESET=
fi

# -----------------------------------------------------------------------------
# Output
# -----------------------------------------------------------------------------

step() {
    STEP_NO=$((STEP_NO + 1))
    printf '\n%s==> [%d] %s%s\n' "$BOLD" "$STEP_NO" "$*" "$RESET"
}

info() { printf '    %s\n' "$*"; }

ok() { printf '    OK: %s\n' "$*"; }

warn() {
    printf '    PERINGATAN: %s\n' "$*" >&2
    WARNINGS+=("$*")
}

die() {
    printf '\nGAGAL: %s\n' "$*" >&2
    exit 1
}

usage_error() {
    printf 'Error: %s\nLihat: bash setup_vps.sh --help\n' "$*" >&2
    exit 2
}

on_error() {
    local rc=$? line=$1
    printf '\nGAGAL (exit %s) di baris %s setup_vps.sh. Perbaiki masalah di atas, lalu jalankan ulang (aman diulang).\n' \
        "$rc" "$line" >&2
}

usage() {
    cat <<EOF
Pemakaian: sudo bash setup_vps.sh [opsi]

Memasang marclabs-tts versi CPU di folder ini ($APP_DIR):
  1. paket sistem: ${APT_PACKAGES[*]}
  2. swap file di $SWAPFILE bila RAM bebas + swap bebas < ${REQUIRED_GB} GB + cadangan ${SWAP_MARGIN_GB} GB (minimal
     ${DEFAULT_SWAP_GB} GB, lebih besar bila kekurangannya lebih dari itu), plus vm.swappiness=10
     (memuat model VoxCPM2 butuh sekitar ${REQUIRED_GB} GB RAM + swap; di WSL2 swap diatur lewat .wslconfig)
  3. venv .venv: torch ${TORCH_VERSION} versi CPU, requirements.txt, voxcpm ${VOXCPM_VERSION} (--no-deps), cek import
  4. .env dari .env.example dengan TTS_API_KEY acak (bila .env belum ada; RAM < 7,5 GB: juga LOW_MEMORY=1),
     folder DATA_DIR/voices
  5. opsional: unduh model (--download-model) dan service systemd (--service)

Opsi:
  --service          Pasang $UNIT_PATH dengan path & user sungguhan,
                     enable, lalu start bila belum berjalan.
  --download-model   Unduh model openbmb/VoxCPM2 (revisi terkunci, ~5 GB) ke DATA_DIR/hf-cache
                     sekarang, tanpa memuat model.
  --swap-size N      Total swap file dalam GB (mis. 8, 8G, 12G): $SWAPFILE dibuat N GB; bila
                     $SWAPFILE sudah aktif tetapi lebih kecil, kekurangannya ditambahkan sebagai
                     ${SWAPFILE}2 (tanpa swapoff). Tanpa opsi ini, swap (minimal ${DEFAULT_SWAP_GB} GB) hanya
                     dibuat bila RAM bebas + swap bebas < ${REQUIRED_GB} GB + cadangan ${SWAP_MARGIN_GB} GB.
  --no-swap          Jangan membuat atau mengubah swap.
  --user NAMA        User pemilik .venv, .env, data & service (default: user yang memanggil sudo).
  -h, --help         Tampilkan bantuan ini.

Contoh:
  sudo bash setup_vps.sh --service
  sudo bash setup_vps.sh --service --download-model --swap-size 12G
EOF
}

# -----------------------------------------------------------------------------
# Helper
# -----------------------------------------------------------------------------

# "8", "8G", "8g", "8GB" -> 8 (1-512). Return 1 bila tidak valid.
parse_size_gb() {
    local raw=$1 n
    if [[ $raw =~ ^([0-9]{1,3})([gG][bB]?)?$ ]]; then
        n=$((10#${BASH_REMATCH[1]}))
        if ((n >= 1 && n <= 512)); then
            printf '%s\n' "$n"
            return 0
        fi
    fi
    return 1
}

parse_args() {
    local value
    while (($# > 0)); do
        case $1 in
            --service) OPT_SERVICE=1 ;;
            --download-model) OPT_DOWNLOAD=1 ;;
            --no-swap) OPT_NO_SWAP=1 ;;
            --swap-size | --swap-size=*)
                if [[ $1 == *=* ]]; then
                    value=${1#*=}
                else
                    (($# >= 2)) || usage_error "--swap-size butuh nilai, mis. --swap-size 8G"
                    value=$2
                    shift
                fi
                OPT_SWAP_GB=$(parse_size_gb "$value") ||
                    usage_error "Ukuran swap tidak valid: '$value' (contoh: 8G; rentang 1-512 GB)"
                ;;
            --user | --user=*)
                if [[ $1 == *=* ]]; then
                    value=${1#*=}
                else
                    (($# >= 2)) || usage_error "--user butuh nama user"
                    value=$2
                    shift
                fi
                [[ -n $value ]] || usage_error "--user butuh nama user"
                OPT_USER=$value
                ;;
            -h | --help)
                usage
                exit 0
                ;;
            *) usage_error "Opsi tidak dikenal: $1" ;;
        esac
        shift
    done
    if ((OPT_NO_SWAP)) && [[ -n $OPT_SWAP_GB ]]; then
        usage_error "--no-swap dan --swap-size tidak bisa dipakai bersamaan."
    fi
}

# Nilai (kB) sebuah baris /proc/meminfo, 0 bila tidak ada.
meminfo_kb() {
    awk -v key="$1:" '$1 == key { print $2; found = 1; exit } END { if (!found) print 0 }' "$MEMINFO_FILE"
}

# RAM fisik < 7,5 GiB: mode hemat RAM (LOW_MEMORY=1) disarankan.
low_ram_host() {
    local mem_kb
    mem_kb=$(meminfo_kb MemTotal)
    ((mem_kb > 0 && mem_kb < LOW_MEMORY_RAM_KB))
}

# Nilai LOW_MEMORY di .env bernilai "aktif" (1/true/yes/on/y, sama dengan tts_engine.env_flag)?
env_low_memory_on() {
    local value
    value=$(env_file_value LOW_MEMORY "$1")
    value=${value,,}
    [[ $value == 1 || $value == true || $value == yes || $value == on || $value == y ]]
}

# Aktifkan LOW_MEMORY=1 di file .env yang BARU dibuat: baris '# LOW_MEMORY=...' dari .env.example diganti,
# atau ditambahkan di akhir bila barisnya tidak ada.
enable_low_memory() {
    local file=$1
    if grep -q '^#[[:space:]]*LOW_MEMORY=' "$file"; then
        sed -i 's/^#[[:space:]]*LOW_MEMORY=.*/LOW_MEMORY=1/' "$file"
    else
        printf '\nLOW_MEMORY=1\n' >>"$file"
    fi
}

kb_to_gb() {
    awk -v kb="$1" 'BEGIN { printf "%.1f", kb / 1048576 }'
}

# MemTotal (kB) -> GB untuk pesan "RAM fisik X GB (< 7,5 GB)": satu desimal seperti kb_to_gb, tetapi nilai tepat di
# bawah ambang tidak dibulatkan menjadi 7.5 (ditulis 7.49, bukan "7.5 GB (< 7,5 GB)").
low_ram_gb() {
    awk -v kb="$1" -v limit="$LOW_MEMORY_RAM_KB" 'BEGIN {
        gb = sprintf("%.1f", kb / 1048576)
        if (kb < limit && gb * 1048576 >= limit) gb = sprintf("%.2f", int(kb * 100 / 1048576) / 100)
        print gb
    }'
}

# PID utama service marclabs-tts yang sedang berjalan (kosong / 0 bila tidak berjalan atau tanpa systemd).
service_main_pid() {
    [[ -d /run/systemd/system ]] || return 0
    systemctl show -p MainPID --value "$SERVICE_NAME" 2>/dev/null || true
}

# RAM anonim + swap (kB) proses service yang sedang berjalan (mis. model yang sudah dimuat): dilepas saat restart.
service_mem_kb() {
    local pid
    pid=$(service_main_pid)
    if [[ $pid =~ ^[1-9][0-9]*$ && -r /proc/$pid/status ]]; then
        awk '$1 == "RssAnon:" || $1 == "VmSwap:" { kb += $2 } END { print kb + 0 }' "/proc/$pid/status"
    else
        echo 0
    fi
}

# RAM bebas + swap bebas (kB) seperti yang dicek tts_engine.check_memory saat model dimuat. Memori service yang
# sedang berjalan ikut dihitung (setup sering dijalankan ulang saat server hidup, mis. untuk update).
load_avail_kb() {
    local avail
    avail=$(meminfo_kb MemAvailable)
    if ((avail == 0)); then
        avail=$(($(meminfo_kb MemFree) + $(meminfo_kb Buffers) + $(meminfo_kb Cached)))
    fi
    printf '%s\n' "$((avail + $(meminfo_kb SwapFree) + $(service_mem_kb)))"
}

# Kebutuhan saat model dimuat (kB): REQUIRED_GB + cadangan SWAP_MARGIN_GB.
swap_need_kb() {
    awk -v r="$REQUIRED_GB" -v m="$SWAP_MARGIN_GB" -v g="$GIB_KB" 'BEGIN { printf "%d", (r + m) * g }'
}

is_wsl() {
    [[ -r /proc/sys/kernel/osrelease ]] && grep -qi microsoft /proc/sys/kernel/osrelease
}

swap_active() {
    awk -v f="$1" 'NR > 1 && $1 == f { found = 1 } END { exit !found }' /proc/swaps
}

swap_size_kb() {
    awk -v f="$1" 'NR > 1 && $1 == f { print $3; found = 1; exit } END { if (!found) print 0 }' /proc/swaps
}

# Ruang kosong (kB) di filesystem yang memuat path $1 (atau folder induk terdekat yang sudah ada).
free_disk_kb() {
    local path=$1
    while [[ ! -e $path ]]; do
        path=$(dirname -- "$path")
    done
    df -Pk -- "$path" | awk 'NR == 2 { print $4 }'
}

# Jalankan perintah sebagai user aplikasi (HOME milik user itu, folder kerja tetap).
as_user() {
    if [[ $APP_USER == root ]]; then
        env HOME="$APP_HOME" "$@"
    else
        runuser -u "$APP_USER" -- env HOME="$APP_HOME" "$@"
    fi
}

# Nilai terakhir KEY di file .env. Format sama dengan loader server/client: KEY=VALUE per baris,
# komentar '#', prefiks 'export ' dan kutip opsional. Kosong bila tidak ada.
env_file_value() {
    local key=$1 file=$2 line name value="" quote
    [[ -f $file ]] || return 0
    while IFS= read -r line || [[ -n $line ]]; do
        line=${line%$'\r'}
        line=${line#"${line%%[![:space:]]*}"}
        if [[ $line == export[[:space:]]* ]]; then
            line=${line#export}
            line=${line#"${line%%[![:space:]]*}"}
        fi
        if [[ $line == \#* || $line != *=* ]]; then
            continue
        fi
        name=${line%%=*}
        name=${name%"${name##*[![:space:]]}"}
        if [[ $name != "$key" ]]; then
            continue
        fi
        value=${line#*=}
        value=${value#"${value%%[![:space:]]*}"}
        value=${value%"${value##*[![:space:]]}"}
        quote=${value:0:1}
        if [[ $quote == \" || $quote == \' ]]; then
            value=${value:1}
            value=${value%%"$quote"*}
        elif [[ $value == *[[:space:]]#* ]]; then
            # Komentar di belakang nilai (spasi/tab lalu '#'), sama dengan loader server.
            value=${value%%" #"*}
            value=${value%%$'\t#'*}
            value=${value%"${value##*[![:space:]]}"}
        fi
    done <"$file"
    printf '%s' "$value"
}

# DATA_DIR dari .env (kosong = <folder aplikasi>/data). Path relatif dihitung dari folder aplikasi,
# sama seperti server yang dijalankan service (WorkingDirectory = folder aplikasi).
resolve_data_dir() {
    local raw tilde='~'
    raw=$(env_file_value DATA_DIR "$ENV_FILE")
    if [[ -z $raw ]]; then
        printf '%s\n' "$APP_DIR/data"
        return 0
    fi
    if [[ $raw == "$tilde" ]]; then
        raw=$APP_HOME
    elif [[ $raw == "$tilde"/* ]]; then
        raw=$APP_HOME/${raw#"$tilde"/}
    fi
    if [[ $raw != /* ]]; then
        raw=$APP_DIR/$raw
    fi
    printf '%s\n' "$raw"
}

# Render template service: ganti placeholder, buang blok komentar di atas [Unit].
render_unit() {
    local template=$1 out=$2
    python3 - "$template" "$out" "$APP_DIR" "$APP_USER" "$APP_GROUP" "$VENV_PY" <<'PYEOF'
import re
import sys

template, out, app_dir, user, group, python = sys.argv[1:7]
with open(template, encoding="utf-8") as fh:
    lines = fh.read().splitlines()
start = next((i for i, line in enumerate(lines) if line.startswith("[")), None)
if start is None:
    sys.exit(f"Template {template} tidak berisi bagian [Unit].")
body = "\n".join(lines[start:]).rstrip("\n") + "\n"
for placeholder, value in (
    ("@APP_DIR@", app_dir),
    ("@APP_USER@", user),
    ("@APP_GROUP@", group),
    ("@PYTHON@", python),
):
    body = body.replace(placeholder, value)
leftover = re.findall(r"@[A-Z][A-Z0-9_]*@", body)
if leftover:
    sys.exit(f"Placeholder tidak dikenal di template: {', '.join(sorted(set(leftover)))}")
header = (
    f"# Dibuat oleh setup_vps.sh dari {template}.\n"
    "# Jangan edit file ini: edit template itu, lalu jalankan ulang: sudo bash setup_vps.sh --service\n\n"
)
with open(out, "w", encoding="utf-8") as fh:
    fh.write(header + body)
PYEOF
}

# -----------------------------------------------------------------------------
# Langkah-langkah
# -----------------------------------------------------------------------------

check_system() {
    step "Pemeriksaan sistem"
    local os_id="" os_version="" os_name="tidak diketahui" arch
    if [[ -r /etc/os-release ]]; then
        os_id=$(awk -F= '$1 == "ID" { gsub(/"/, "", $2); print $2 }' /etc/os-release)
        os_version=$(awk -F= '$1 == "VERSION_ID" { gsub(/"/, "", $2); print $2 }' /etc/os-release)
        os_name=$(awk -F= '$1 == "PRETTY_NAME" { gsub(/"/, "", $2); print $2 }' /etc/os-release)
    fi
    arch=$(uname -m)
    info "OS: $os_name | arsitektur: $arch | CPU: $(nproc) thread"
    info "RAM $(kb_to_gb "$(meminfo_kb MemTotal)") GB, swap $(kb_to_gb "$(meminfo_kb SwapTotal)") GB"
    if [[ $os_id != ubuntu ]]; then
        warn "Script ini dibuat untuk Ubuntu 22.04/24.04 (terdeteksi: $os_name). Distro lain berbasis apt mungkin tetap berhasil."
    elif [[ $os_version != 22.04 && $os_version != 24.04 ]]; then
        info "Ubuntu $os_version belum diuji (target: 22.04 / 24.04); dilanjutkan."
    fi
    if [[ $arch != x86_64 ]]; then
        warn "Hanya diuji di x86_64 (terdeteksi: $arch)."
    fi
    if is_wsl; then
        info "WSL2 terdeteksi (laptop): swap diatur dari Windows, bukan oleh script ini."
    fi
    command -v apt-get >/dev/null 2>&1 || die "apt-get tidak ditemukan; script ini untuk Ubuntu/Debian."
    command -v runuser >/dev/null 2>&1 || die "Perintah runuser (util-linux) tidak ditemukan."
}

resolve_user() {
    local owner
    APP_USER=${OPT_USER:-${SUDO_USER:-}}
    if [[ -z $OPT_USER && (-z $APP_USER || $APP_USER == root) ]]; then
        owner=$(stat -c %U -- "$APP_DIR" 2>/dev/null || true)
        if [[ -n $owner && $owner != root && $owner != UNKNOWN ]]; then
            APP_USER=$owner
        fi
    fi
    APP_USER=${APP_USER:-root}
    id -u "$APP_USER" >/dev/null 2>&1 || die "User '$APP_USER' tidak ditemukan."
    APP_GROUP=$(id -gn "$APP_USER")
    APP_HOME=$(getent passwd "$APP_USER" | cut -d: -f6 || true)
    if [[ -z $APP_HOME ]]; then
        APP_HOME=$APP_DIR
    fi
    info "User aplikasi: $APP_USER (grup $APP_GROUP) | folder: $APP_DIR"
    if [[ $APP_USER == root ]]; then
        warn "Aplikasi akan berjalan sebagai root. Lebih aman memakai user biasa: sudo bash setup_vps.sh --user NAMA"
    fi
    as_user test -w "$APP_DIR" ||
        die "Folder $APP_DIR tidak bisa ditulis oleh user $APP_USER. Pindahkan folder ke home user itu, atau: sudo chown -R $APP_USER: $APP_DIR"
    [[ -f $APP_DIR/requirements.txt && -f $APP_DIR/tts_engine.py ]] ||
        die "requirements.txt / tts_engine.py tidak ada di $APP_DIR. Jalankan script ini dari folder cpu/ yang lengkap."
}

apt_get() {
    local attempt
    for attempt in 1 2 3 4 5 6; do
        if apt-get -o DPkg::Lock::Timeout=300 "$@"; then
            return 0
        fi
        if ((attempt < 6)); then
            info "apt-get gagal (mungkin sedang dipakai unattended-upgrades); coba lagi dalam 30 detik..."
            sleep 30
        fi
    done
    return 1
}

install_packages() {
    step "Paket sistem: ${APT_PACKAGES[*]}"
    local missing=() pkg status encoders
    for pkg in "${APT_PACKAGES[@]}"; do
        # shellcheck disable=SC2016 # ${Status} adalah format dpkg-query, bukan variabel shell
        status=$(dpkg-query -W -f='${Status}' "$pkg" 2>/dev/null || true)
        if [[ $status != "install ok installed" ]]; then
            missing+=("$pkg")
        fi
    done
    if ((${#missing[@]} == 0)); then
        ok "Semua paket sudah terpasang."
    else
        info "Memasang: ${missing[*]} (apt-get, non-interaktif)..."
        export DEBIAN_FRONTEND=noninteractive
        apt_get update -q || die "apt-get update gagal. Cek koneksi internet / sumber apt, lalu ulangi."
        apt_get install -y -q --no-install-recommends "${missing[@]}" ||
            die "apt-get install ${missing[*]} gagal."
        ok "Paket terpasang."
    fi
    python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' ||
        die "$(python3 -V 2>&1) terlalu lama; butuh Python 3.10+ (Ubuntu 22.04 ke atas)."
    encoders=$(ffmpeg -hide_banner -encoders 2>/dev/null || true)
    [[ $encoders == *libmp3lame* ]] ||
        die "ffmpeg tidak punya encoder libmp3lame (MP3). Pasang ffmpeg dari repo Ubuntu: sudo apt-get install ffmpeg"
    ok "$(python3 -V 2>&1); ffmpeg dengan encoder MP3 (libmp3lame)."
}

apply_swappiness() {
    local content
    content=$'# marclabs-tts (setup_vps.sh): pakai swap hanya bila RAM hampir penuh,\n# agar bobot model tetap di RAM saat sintesis.\nvm.swappiness=10'
    if [[ ! -f $SYSCTL_FILE || $(<"$SYSCTL_FILE") != "$content" ]]; then
        printf '%s\n' "$content" >"$SYSCTL_FILE"
    fi
    if sysctl -q -w vm.swappiness=10 >/dev/null 2>&1; then
        ok "vm.swappiness=10 (permanen lewat $SYSCTL_FILE)."
    else
        warn "vm.swappiness tidak bisa diubah (VPS berbasis container?); dilewati."
    fi
}

ensure_fstab_entry() {
    local path=$1
    if awk -v f="$path" '$1 == f { found = 1 } END { exit !found }' "$FSTAB" 2>/dev/null; then
        ok "$FSTAB sudah berisi $path."
        return 0
    fi
    if [[ -s $FSTAB && -n $(tail -c 1 "$FSTAB") ]]; then
        printf '\n' >>"$FSTAB"
    fi
    printf '%s none swap sw 0 0\n' "$path" >>"$FSTAB"
    ok "$path ditambahkan ke $FSTAB (tetap aktif setelah reboot)."
}

create_swapfile() {
    local path=$1 gb=$2 avail_kb need_kb method virt
    avail_kb=$(free_disk_kb "$(dirname -- "$path")")
    need_kb=$(((gb + 2) * GIB_KB))
    if ((avail_kb < need_kb)); then
        warn "Ruang disk tidak cukup untuk swap ${gb} GB di $path (kosong $(kb_to_gb "$avail_kb") GB). Swap tidak dibuat."
        return 1
    fi
    for method in fallocate dd; do
        rm -f "$path"
        if [[ $method == fallocate ]]; then
            info "Membuat $path ${gb} GB (fallocate)..."
            fallocate -l "${gb}G" "$path" 2>/dev/null || continue
        else
            info "Membuat $path ${gb} GB dengan dd (lebih lambat, bisa 1-2 menit)..."
            dd if=/dev/zero of="$path" bs=1M count=$((gb * 1024)) status=progress || continue
        fi
        chmod 600 "$path"
        mkswap "$path" >/dev/null 2>&1 || continue
        # File hasil fallocate ditolak swapon di sebagian filesystem ("has holes") -> ulangi dengan dd.
        if swapon "$path" 2>/dev/null; then
            ok "Swap $path ${gb} GB aktif."
            return 0
        fi
    done
    rm -f "$path"
    virt=$(systemd-detect-virt -c 2>/dev/null || true)
    if [[ -n $virt && $virt != none ]]; then
        warn "Swap tidak bisa diaktifkan: VPS ini berjalan di container ($virt) yang tidak mengizinkan swap. Pilih VPS KVM atau minta provider menambah swap. Tanpa swap, memuat model di RAM 8 GB kemungkinan gagal."
    else
        warn "Gagal mengaktifkan swap $path (lihat dmesg). Tanpa swap, memuat model di RAM 8 GB kemungkinan gagal."
    fi
    return 1
}

setup_swap() {
    step "Swap (memuat model butuh sekitar $REQUIRED_GB GB RAM + swap)"
    if ((OPT_NO_SWAP)); then
        ok "Dilewati (--no-swap)."
        return 0
    fi
    local mem_kb swap_kb want_gb=$OPT_SWAP_GB target=$SWAPFILE cur_kb
    mem_kb=$(meminfo_kb MemTotal)
    swap_kb=$(meminfo_kb SwapTotal)
    if is_wsl && [[ -z $want_gb ]]; then
        info "WSL2: RAM & swap diatur dari Windows di %UserProfile%\\.wslconfig (bagian [wsl2]),"
        info "mis. memory=10GB dan swap=8GB, lalu di PowerShell: wsl --shutdown. Lihat README bagian Laptop / WSL2."
        if ((mem_kb + swap_kb < SWAP_THRESHOLD_GB * GIB_KB)); then
            warn "WSL hanya punya RAM $(kb_to_gb "$mem_kb") GB + swap $(kb_to_gb "$swap_kb") GB; tambah swap di .wslconfig sebelum memuat model."
        else
            ok "RAM $(kb_to_gb "$mem_kb") GB + swap $(kb_to_gb "$swap_kb") GB."
        fi
        return 0
    fi
    if [[ -z $want_gb ]]; then
        # Sama dengan cek saat model dimuat (RAM bebas + swap bebas >= REQUIRED_GB), plus cadangan untuk OS.
        local avail_kb need_kb
        avail_kb=$(load_avail_kb)
        need_kb=$(swap_need_kb)
        if ((avail_kb >= need_kb)); then
            ok "RAM bebas + swap bebas $(kb_to_gb "$avail_kb") GB sudah >= $(kb_to_gb "$need_kb") GB ($REQUIRED_GB GB untuk memuat model + cadangan $SWAP_MARGIN_GB GB); swap tambahan tidak perlu."
            if ((swap_kb > 0)); then
                apply_swappiness
            fi
            return 0
        fi
        # Tutup kekurangannya (dibulatkan ke atas per GB), minimal DEFAULT_SWAP_GB.
        want_gb=$(((need_kb - avail_kb + GIB_KB - 1) / GIB_KB))
        if ((want_gb < DEFAULT_SWAP_GB)); then
            want_gb=$DEFAULT_SWAP_GB
        fi
        info "RAM bebas + swap bebas $(kb_to_gb "$avail_kb") GB < $(kb_to_gb "$need_kb") GB ($REQUIRED_GB GB untuk memuat model + cadangan $SWAP_MARGIN_GB GB): swap ${want_gb} GB ditambahkan."
        if swap_active "$SWAPFILE"; then
            # /swapfile sudah dipakai (mis. bawaan provider) tetapi totalnya masih kurang: tambah file kedua.
            target=${SWAPFILE}2
        fi
    elif swap_active "$SWAPFILE"; then
        cur_kb=$(swap_size_kb "$SWAPFILE")
        if ((cur_kb + 65536 < want_gb * GIB_KB)); then
            # --swap-size lebih besar dari /swapfile yang sudah aktif. swapoff bisa memicu OOM bila swap sedang
            # dipakai, jadi kekurangannya ditambahkan sebagai file kedua (total /swapfile + /swapfile2 = N GB).
            target=${SWAPFILE}2
            want_gb=$(((want_gb * GIB_KB - cur_kb - 65536 + GIB_KB - 1) / GIB_KB))
            info "$SWAPFILE aktif $(kb_to_gb "$cur_kb") GB; kekurangan ${want_gb} GB untuk --swap-size ${OPT_SWAP_GB}G ditambahkan sebagai $target."
        fi
    fi
    if ! swap_active "$target"; then
        if [[ -f $target ]] && chmod 600 "$target" && swapon "$target" 2>/dev/null; then
            ok "$target yang sudah ada diaktifkan."
        elif ! create_swapfile "$target" "$want_gb"; then
            return 0
        fi
    fi
    cur_kb=$(swap_size_kb "$target")
    if [[ -n $OPT_SWAP_GB ]] && ((cur_kb + 65536 < want_gb * GIB_KB)); then
        local extra=${SWAPFILE}2 missing_gb
        if [[ $target == "${SWAPFILE}2" ]]; then
            extra=${SWAPFILE}3
        fi
        missing_gb=$(((want_gb * GIB_KB - cur_kb - 65536 + GIB_KB - 1) / GIB_KB))
        warn "$target aktif $(kb_to_gb "$cur_kb") GB, lebih kecil dari ${want_gb} GB yang dibutuhkan untuk --swap-size ${OPT_SWAP_GB}G. Swap yang aktif tidak diubah (swapoff bisa memicu OOM saat swap sedang dipakai); tambahkan file swap lain: sudo fallocate -l ${missing_gb}G $extra && sudo chmod 600 $extra && sudo mkswap $extra && sudo swapon $extra && echo '$extra none swap sw 0 0' | sudo tee -a $FSTAB"
    else
        ok "$target aktif ($(kb_to_gb "$cur_kb") GB)."
    fi
    ensure_fstab_entry "$target"
    apply_swappiness
    info "Sekarang: RAM $(kb_to_gb "$mem_kb") GB + swap $(kb_to_gb "$(meminfo_kb SwapTotal)") GB."
}

setup_venv() {
    step "Virtualenv & dependensi Python ($VENV_DIR)"
    if [[ -x $VENV_PY ]] && as_user "$VENV_PY" -c 'import sys' >/dev/null 2>&1; then
        ok "venv sudah ada; dipakai ulang."
    else
        if [[ -e $VENV_DIR ]]; then
            info "venv lama tidak bisa dipakai (mis. versi Python sistem berganti); dibuat ulang."
            rm -rf -- "$VENV_DIR"
        fi
        as_user python3 -m venv "$VENV_DIR"
        ok "venv dibuat."
    fi
    local pip=(as_user "$VENV_PY" -m pip --disable-pip-version-check --no-input -q)
    "${pip[@]}" install --upgrade pip
    info "torch $TORCH_VERSION + torchaudio $TORCHAUDIO_VERSION versi CPU (unduhan sekitar 200 MB, sekali saja)..."
    "${pip[@]}" install "torch==$TORCH_VERSION" "torchaudio==$TORCHAUDIO_VERSION" --index-url "$TORCH_INDEX_URL"
    info "requirements.txt (transformers, librosa, soundfile, ...)..."
    "${pip[@]}" install -r "$APP_DIR/requirements.txt"
    info "voxcpm $VOXCPM_VERSION (--no-deps: tanpa gradio/funasr/modelscope)..."
    "${pip[@]}" install --no-deps "voxcpm==$VOXCPM_VERSION"
    info "Cek import (bisa 10-30 detik)..."
    as_user "$VENV_PY" - <<'PYEOF' || die "Cek import gagal (lihat error di atas). Jalankan ulang script ini; bila tetap gagal, hapus folder .venv lalu ulangi."
import importlib.metadata as metadata
import sys

import huggingface_hub  # noqa: F401
import librosa  # noqa: F401
import numpy
import soundfile  # noqa: F401
import torch
import torchaudio
import transformers
from voxcpm import VoxCPM  # noqa: F401
from voxcpm.model.voxcpm2 import VoxCPM2Model  # noqa: F401

import pipeline  # noqa: F401  (modul aplikasi: tts_engine, script_parser, audio_utils)

build = f"CUDA {torch.version.cuda}" if torch.version.cuda else "CPU"
print(
    f"    torch {torch.__version__} ({build}), torchaudio {torchaudio.__version__}, "
    f"voxcpm {metadata.version('voxcpm')}, transformers {transformers.__version__}, numpy {numpy.__version__}"
)
if torch.version.cuda:
    print("    PERINGATAN: torch versi CUDA terpasang (besar dan tidak berguna tanpa GPU).", file=sys.stderr)
PYEOF
    ok "Semua import berhasil."
}

check_env_security() {
    local host key
    host=$(env_file_value TTS_HOST "$ENV_FILE")
    key=$(env_file_value TTS_API_KEY "$ENV_FILE")
    case ${host:-127.0.0.1} in
        127.* | localhost | ::1 | "[::1]") ;;
        *)
            if [[ -z $key ]]; then
                warn "TTS_HOST=$host (bukan loopback) tanpa TTS_API_KEY: server akan menolak start. Isi TTS_API_KEY di .env, atau pakai TTS_HOST=127.0.0.1 + SSH tunnel."
            else
                warn "TTS_HOST=$host: server terbuka ke jaringan. Pasang HTTPS reverse proxy & firewall (README, bagian Keamanan)."
            fi
            ;;
    esac
    if [[ -z $key ]]; then
        info "TTS_API_KEY kosong: server tanpa autentikasi (hanya aman bila TTS_HOST loopback)."
    fi
}

setup_env_and_data() {
    step "File .env & folder data"
    local key tmp mode ram_gb
    ram_gb=$(low_ram_gb "$(meminfo_kb MemTotal)")
    if [[ -f $ENV_FILE ]]; then
        ok ".env sudah ada; tidak diubah."
        if ! as_user test -r "$ENV_FILE"; then
            chown "$APP_USER:$APP_GROUP" "$ENV_FILE"
            ok "Pemilik .env diubah ke $APP_USER (server berjalan sebagai user itu)."
        fi
        mode=$(stat -c %a -- "$ENV_FILE")
        if [[ $mode != 600 && $mode != 400 ]]; then
            warn ".env berisi API key tetapi izinnya $mode; disarankan: chmod 600 $ENV_FILE"
        fi
        if low_ram_host && ! env_low_memory_on "$ENV_FILE"; then
            info "RAM fisik $ram_gb GB (< 7,5 GB): disarankan mode hemat RAM. .env yang sudah ada tidak diubah;"
            info "tambahkan sendiri baris LOW_MEMORY=1 di $ENV_FILE lalu restart server (README, bagian VPS RAM 6 GB)."
        fi
    else
        [[ -f $APP_DIR/.env.example ]] || die ".env.example tidak ditemukan di $APP_DIR."
        key=$(python3 -c 'import secrets; print(secrets.token_hex(32))')
        tmp=$(mktemp "$APP_DIR/.env.tmp.XXXXXX")
        if grep -q '^TTS_API_KEY=' "$APP_DIR/.env.example"; then
            sed "s/^TTS_API_KEY=.*/TTS_API_KEY=$key/" "$APP_DIR/.env.example" >"$tmp"
        else
            {
                cat "$APP_DIR/.env.example"
                printf '\nTTS_API_KEY=%s\n' "$key"
            } >"$tmp"
        fi
        local low_memory=0
        if low_ram_host; then
            enable_low_memory "$tmp"
            low_memory=1
        fi
        chmod 600 "$tmp"
        chown "$APP_USER:$APP_GROUP" "$tmp"
        mv -f -- "$tmp" "$ENV_FILE"
        ok ".env dibuat dari .env.example (chmod 600) dengan TTS_API_KEY acak."
        if ((low_memory)); then
            ok "RAM fisik $ram_gb GB (< 7,5 GB): mode hemat RAM diaktifkan di .env (LOW_MEMORY=1)."
            info "Bobot LM int8 + cache KV 2048 + potongan teks 120 karakter: RAM saat sintesis sekitar 4-4,5 GB"
            info "(perkiraan). Swap tetap wajib untuk memuat model. Suara bisa sedikit berubah: dengarkan dulu"
            info "hasilnya (README, bagian VPS RAM 6 GB). Matikan dengan LOW_MEMORY=0 di .env."
        fi
    fi
    check_env_security

    DATA_DIR=$(resolve_data_dir)
    local dir
    for dir in "$DATA_DIR" "$DATA_DIR/voices"; do
        if [[ ! -d $dir ]]; then
            install -d -o "$APP_USER" -g "$APP_GROUP" -m 750 "$dir"
        fi
    done
    as_user test -w "$DATA_DIR/voices" ||
        die "Folder $DATA_DIR/voices tidak bisa ditulis user $APP_USER. Perbaiki: sudo chown -R $APP_USER: $DATA_DIR"
    ok "DATA_DIR: $DATA_DIR"
    local -a wavs=()
    shopt -s nullglob
    wavs=("$DATA_DIR"/voices/*.wav)
    shopt -u nullglob
    if [[ -f $DATA_DIR/voices/default.wav ]]; then
        ok "Suara referensi: ${#wavs[@]} file .wav di $DATA_DIR/voices (default.wav ada)."
    else
        warn "Belum ada $DATA_DIR/voices/default.wav (+ default.txt). Upload suara referensi sebelum membuat VO (lihat voices/README.md)."
    fi
}

download_model() {
    step "Unduh model VoxCPM2 (~5 GB, sekali saja)"
    local avail_kb
    avail_kb=$(free_disk_kb "$DATA_DIR")
    if ((avail_kb < 7 * GIB_KB)); then
        warn "Ruang kosong di $DATA_DIR hanya $(kb_to_gb "$avail_kb") GB; model butuh sekitar 5 GB."
    fi
    as_user HF_HUB_DISABLE_TELEMETRY=1 "$VENV_PY" - <<'PYEOF' || die "Unduhan model gagal (lihat error di atas). Cek koneksi & ruang disk, lalu jalankan ulang dengan --download-model."
import os
import re
import sys
from pathlib import Path


def load_env(path):
    """Loader .env sederhana (aturan sama dengan server.py): tidak menimpa env yang sudah ada."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = data.decode("utf-16", errors="replace")
    else:
        text = data.decode("utf-8-sig", errors="replace")
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(("export ", "export\t")):
            line = line[len("export"):].lstrip()
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key:
            continue
        if value[:1] in ("'", '"'):
            end = value.find(value[0], 1)
            value = value[1:end] if end != -1 else value[1:]
        else:
            comment = re.search(r"\s#", value)
            if comment:
                value = value[: comment.start()].rstrip()
        os.environ.setdefault(key, value)


load_env(".env")

import tts_engine  # noqa: E402  (mengisi HF_HOME / HF_HUB_CACHE dari DATA_DIR, sama persis dengan server)

if os.environ.get("MODEL_DIR", "").strip():
    print(f"    MODEL_DIR={os.environ['MODEL_DIR']} diset: model dibaca dari folder itu, unduhan dilewati.")
    sys.exit(0)

from huggingface_hub import snapshot_download  # noqa: E402

model_id = os.environ.get("MODEL_ID", "").strip() or tts_engine.DEFAULT_MODEL_ID
revision = os.environ.get("MODEL_REVISION", "").strip() or tts_engine.DEFAULT_MODEL_REVISION
print(f"    {model_id}@{revision[:12]} -> {os.environ.get('HF_HUB_CACHE')}", flush=True)
path = Path(snapshot_download(repo_id=model_id, revision=revision))
if not tts_engine.is_complete_model_dir(path):
    sys.exit(f"Unduhan tidak lengkap di {path}")
size_gb = sum(item.stat().st_size for item in path.rglob("*") if item.is_file()) / 1e9
print(f"    Model siap: {path} ({size_gb:.2f} GB)")
PYEOF
    ok "Model tersimpan di cache DATA_DIR; server/CLI memakainya tanpa mengunduh ulang."
}

install_service() {
    step "Service systemd $SERVICE_NAME"
    if [[ ! -d /run/systemd/system ]]; then
        warn "systemd tidak berjalan (mis. WSL tanpa systemd atau container); service dilewati. Jalankan manual: cd $APP_DIR && .venv/bin/python server.py"
        return 0
    fi
    if [[ $APP_DIR == *[[:space:]%\\\"\']* ]]; then
        die "Path $APP_DIR mengandung spasi atau karakter khusus; pindahkan folder (mis. ke ~/marclabs-tts) untuk --service."
    fi
    [[ -f $APP_DIR/server.py ]] || die "server.py tidak ditemukan di $APP_DIR."
    local template=$APP_DIR/$SERVICE_NAME.service tmp changed=1
    [[ -f $template ]] || die "Template $template tidak ditemukan."
    tmp=$(mktemp)
    render_unit "$template" "$tmp" || {
        rm -f "$tmp"
        die "Gagal membuat file service dari $template."
    }
    if [[ -f $UNIT_PATH ]] && cmp -s "$tmp" "$UNIT_PATH"; then
        changed=0
        ok "$UNIT_PATH sudah terbaru."
    else
        install -m 644 -o root -g root "$tmp" "$UNIT_PATH"
        ok "$UNIT_PATH dipasang."
    fi
    rm -f "$tmp"
    systemctl daemon-reload
    systemctl enable --quiet "$SERVICE_NAME"
    if systemctl is-active --quiet "$SERVICE_NAME"; then
        if ((changed)); then
            warn "Service sedang berjalan dengan setelan lama. Terapkan: sudo systemctl restart $SERVICE_NAME (job yang sedang berjalan dibatalkan)."
        else
            ok "Service sudah berjalan."
        fi
        info "Setelah update kode atau .env: sudo systemctl restart $SERVICE_NAME"
    else
        systemctl start "$SERVICE_NAME"
        ok "Service di-start dan aktif setiap boot."
        info "Start pertama: unduh model ~5 GB (bila belum ada), lalu memuat model beberapa menit."
    fi
}

print_summary() {
    step "Selesai"
    local cpu_model flags avail_kb swapfree_kb running=0
    local -a native=()
    cpu_model=$(awk -F: '/^model name/ { sub(/^[ \t]+/, "", $2); print $2; exit }' /proc/cpuinfo)
    flags=$(awk -F: '/^flags/ { print $2; exit }' /proc/cpuinfo)
    if [[ " $flags " == *" avx512_bf16 "* ]]; then
        native+=(avx512_bf16)
    fi
    if [[ " $flags " == *" amx_bf16 "* ]]; then
        native+=(amx_bf16)
    fi
    info "CPU: ${cpu_model:-tidak diketahui} ($(nproc) thread)"
    if ((${#native[@]} > 0)); then
        info "bf16 native: YA (${native[*]}). Kecepatan kemungkinan di ujung cepat perkiraan (sekitar 10x durasi audio)."
    else
        info "bf16 native: TIDAK (tanpa avx512_bf16/amx_bf16). Kecepatan kemungkinan lebih ke ujung lambat"
        info "perkiraan (sampai sekitar 20x durasi audio). Semua angka ini perkiraan; ukur sendiri dari RTF."
    fi
    if [[ -d /run/systemd/system ]] && systemctl is-active --quiet "$SERVICE_NAME" 2>/dev/null; then
        running=1
    fi
    if env_low_memory_on "$ENV_FILE"; then
        info "Mode hemat RAM: AKTIF (LOW_MEMORY=1 di .env). Dengarkan hasil pertama sebelum dipakai produksi."
    elif low_ram_host; then
        info "Mode hemat RAM: mati, padahal RAM fisik < 7,5 GB. Disarankan LOW_MEMORY=1 di .env (README)."
    fi
    avail_kb=$(meminfo_kb MemAvailable)
    swapfree_kb=$(meminfo_kb SwapFree)
    if ((running)); then
        info "RAM bebas $(kb_to_gb "$avail_kb") GB + swap bebas $(kb_to_gb "$swapfree_kb") GB (server sedang berjalan)."
    elif awk -v a="$avail_kb" -v s="$swapfree_kb" -v r="$REQUIRED_GB" 'BEGIN { exit !(a + s >= r * 1048576) }'; then
        ok "RAM bebas $(kb_to_gb "$avail_kb") GB + swap bebas $(kb_to_gb "$swapfree_kb") GB: cukup untuk memuat model (butuh ~$REQUIRED_GB GB)."
    else
        warn "RAM bebas $(kb_to_gb "$avail_kb") GB + swap bebas $(kb_to_gb "$swapfree_kb") GB < $REQUIRED_GB GB: model akan menolak dimuat. Tambah swap (sudo bash setup_vps.sh --swap-size 12G; bila $SWAPFILE sudah aktif, kekurangannya ditambahkan sebagai ${SWAPFILE}2) atau tutup aplikasi lain."
    fi
    cat <<EOF

    Folder aplikasi : $APP_DIR
    Python venv     : $VENV_PY
    DATA_DIR        : $DATA_DIR
    Suara referensi : $DATA_DIR/voices   (wajib: default.wav + default.txt)
    Konfigurasi     : $ENV_FILE
    API key         : grep '^TTS_API_KEY=' $ENV_FILE

Langkah berikutnya:
  1. Upload suara dari Windows (PowerShell; folder lokal bernama "voices" berisi pasangan .wav + .txt):
       scp -r D:\\vo\\voices $APP_USER@IP_VPS:$DATA_DIR/
EOF
    if ((OPT_SERVICE)) && [[ -f $UNIT_PATH ]]; then
        cat <<EOF
  2. Pantau server (start pertama: unduh model ~5 GB, lalu memuat model beberapa menit):
       journalctl -u $SERVICE_NAME -f
EOF
    else
        cat <<EOF
  2. Jalankan server (atau pasang service: sudo bash setup_vps.sh --service):
       cd $APP_DIR && .venv/bin/python server.py
EOF
    fi
    cat <<EOF
  3. Di Windows: isi TTS_API_KEY yang sama di .env client, buka SSH tunnel (biarkan terbuka):
       ssh -N -L 8000:127.0.0.1:8000 $APP_USER@IP_VPS
     lalu: python client_local.py --action warmup
  Langsung di server tanpa client (hentikan service dulu agar model tidak dimuat dua kali):
       sudo systemctl stop $SERVICE_NAME; cd $APP_DIR && .venv/bin/python tts_cli.py naskah.txt
EOF
    if ((${#WARNINGS[@]} > 0)); then
        printf '\nPeringatan (%d):\n' "${#WARNINGS[@]}"
        local item
        for item in "${WARNINGS[@]}"; do
            printf '  - %s\n' "$item"
        done
    fi
}

main() {
    parse_args "$@"
    if ((EUID != 0)); then
        die "Script ini mengubah paket & swap sistem. Jalankan dengan sudo: sudo bash $0${*:+ $*}"
    fi
    set -E
    trap 'on_error $LINENO' ERR
    cd -- "$APP_DIR"
    check_system
    resolve_user
    install_packages
    setup_swap
    setup_venv
    setup_env_and_data
    if ((OPT_DOWNLOAD)); then
        download_model
    fi
    if ((OPT_SERVICE)); then
        install_service
    fi
    print_summary
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    main "$@"
fi
