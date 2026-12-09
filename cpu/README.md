# marclabs-tts versi CPU — TTS Bahasa Indonesia + voice cloning di VPS / laptop (tanpa GPU)

Versi **tanpa GPU** dari marclabs-tts. Model, format naskah, tag emosi/jeda, normalisasi teks, dan hasil MP3
**sama** dengan versi GPU (`../gpu/`), tetapi semuanya berjalan di CPU biasa:

- **VPS Linux** (mis. 4 vCPU, 8 GB RAM, Ubuntu 22.04/24.04; RAM 6 GB juga bisa dengan
  [mode hemat RAM](#11-vps-ram-6-gb-mode-hemat-ram)) sebagai server antrean, dipakai dari Windows lewat
  **SSH tunnel**, atau
- **laptop Anda sendiri** lewat WSL2.

Isi folder ini:

- `server.py`: server HTTP + antrean job (1 job sekaligus); hasil disimpan di disk 72 jam
- `client_local.py`: client Windows (hanya standard library) untuk kirim naskah, memantau progres + ETA, dan
  menyimpan MP3; `--detach` / `--fetch` untuk job yang makan waktu berjam-jam
- `tts_cli.py`: langsung di server/laptop, naskah → MP3 tanpa HTTP
- `setup_vps.sh`: setup VPS dengan satu perintah (paket, swap, venv, `.env`, service systemd)

> **Semua angka kecepatan dan RAM di dokumen ini adalah PERKIRAAN** dari pembacaan source VoxCPM2 dan
> benchmark pihak lain. Angka itu **belum diukur** di VPS 4 core. Ukur sendiri dari baris RTF `tts_cli.py`, atau
> dari `stats.rtf` dan `engine.peak_ram_mb` di metadata hasil (`--save-meta`).

## Daftar isi

1. [CPU atau GPU?](#1-cpu-atau-gpu)
2. [Cara kerja](#2-cara-kerja)
3. [Struktur folder](#3-struktur-folder)
4. [Kebutuhan](#4-kebutuhan)
5. [Setup VPS](#5-setup-vps)
6. [Pemakaian dari Windows (SSH tunnel + client)](#6-pemakaian-dari-windows-ssh-tunnel--client)
7. [Langsung di server: tts_cli.py](#7-langsung-di-server-tts_clipy)
8. [Laptop / WSL2](#8-laptop--wsl2)
9. [Tuning kecepatan](#9-tuning-kecepatan)
10. [Memori: kenapa butuh swap](#10-memori-kenapa-butuh-swap)
11. [VPS RAM 6 GB: mode hemat RAM](#11-vps-ram-6-gb-mode-hemat-ram)
12. [Konfigurasi (.env)](#12-konfigurasi-env)
13. [Referensi API server](#13-referensi-api-server)
14. [Format naskah](#14-format-naskah)
15. [Troubleshooting](#15-troubleshooting)
16. [Keamanan](#16-keamanan)
17. [Update, pengujian, uninstall](#17-update-pengujian-uninstall)
18. [Lisensi & etika](#18-lisensi--etika)

---

## 1. CPU atau GPU?

**Perkiraan** (belum diukur). Di VPS, proses ±10–20× lebih lama dari durasi audionya:

| | **CPU** (folder ini, VPS 4 core) | **GPU** (`../gpu/`, RunPod Serverless 16 GB) |
|---|---|---|
| VO 1 menit | ±10–20 menit | ±1–3 menit (termasuk cold start) |
| VO 5 menit | ±50–100 menit | ±3–6 menit |
| Biaya | Sewa VPS bulanan (bila VPS sudah dibayar untuk keperluan lain: tambahan 0) | ±$0,02–0,04 per VO 5 menit + Network Volume $1,05/bulan |
| Kapasitas maksimum | ±15–30 VO × 5 menit per hari bila jalan nonstop | Praktis tidak terbatas |
| Setup | `sudo bash setup_vps.sh --service` | Docker image + Network Volume + Endpoint |
| Suara & naskah | Tetap di server Anda | Di Network Volume RunPod |

Istilah: **RTF** (*real-time factor*) = waktu proses ÷ durasi audio. RTF 12 berarti 1 menit audio butuh
12 menit proses, jadi VO 5 menit butuh ±1 jam.

**Kapan CPU masuk akal:**

- VPS sudah Anda bayar untuk keperluan lain, volume VO kecil, dan Anda tidak keberatan menunggu (mis. render
  semalaman). Biaya tambahannya nol.
- Bila VPS disewa khusus untuk ini, RunPod GPU biasanya tetap lebih murah untuk volume kecil sampai menengah
  (mis. 30 VO × 5 menit per bulan ±$2–3) dan jauh lebih cepat.
- Keduanya bisa dipakai bersamaan: CPU untuk antrean yang tidak mendesak, GPU untuk yang mendesak. Naskah,
  suara referensi, dan leksikon yang sama berlaku di keduanya.

**Yang perlu diketahui:**

- **CPU penuh:** selama sintesis semua core terpakai 100%, jadi layanan lain di VPS ikut melambat. Service
  berjalan dengan prioritas rendah (`Nice=10`), dan jumlah thread bisa dibatasi (bagian 9).
- **vCPU bersama:** sebagian provider membatasi pemakaian CPU penuh selama berjam-jam (CPU steal/throttling),
  sehingga proses lebih lambat.
- **Jenis CPU berpengaruh:** cek dengan
  `grep -o -m1 -E 'avx512_bf16|amx_bf16' /proc/cpuinfo` (atau `lscpu | grep -o -E 'avx512_bf16|amx_bf16'`).
  Bila keluar hasil (mis. AMD EPYC Zen 4, Intel Xeon generasi ke-4 / Sapphire Rapids ke atas), CPU menjalankan
  bf16 secara native dan kecepatannya kemungkinan di ujung cepat perkiraan. `setup_vps.sh` juga mencetak info ini.

## 2. Cara kerja

```
Windows                                    VPS (Ubuntu, 4 vCPU, 8 GB RAM + swap 8 GB)
client_local.py ──── SSH tunnel ─────────▶ server.py (127.0.0.1:8000, tidak terbuka ke internet)
  POST /run {"input": ...}                   ├─ antrean FIFO, 1 job sekaligus (tersimpan di DATA_DIR/jobs)
  GET /status/<id>: antrean, progres, ETA    ├─ pipeline: parse naskah → potongan ≤200 karakter
  ◀── MP3 (audio_base64)                     ├─ VoxCPM2 bf16 di CPU, clone suara dari voices/<emosi>.wav
                                             └─ trim + jeda + crossfade → loudnorm −16 LUFS → MP3 (ffmpeg)

tts_cli.py (di VPS / laptop): naskah → MP3 langsung, tanpa server dan tanpa HTTP

DATA_DIR (default: folder data/ di samping server.py)
├── voices/      default.wav + default.txt, santai.wav + santai.txt, ... (suara referensi Anda)
├── lexicon.json leksikon pelafalan (opsional)
├── hf-cache/    model VoxCPM2 ±5 GB (diunduh sekali)
├── jobs/        <id>.json + <id>.mp3 (hasil job, dihapus otomatis setelah 72 jam)
├── tmp/
└── engine.lock  kunci: hanya satu proses yang memuat model
```

Model dimuat **sekali** saat server start (beberapa menit) lalu tetap di RAM, sehingga job berikutnya langsung
diproses. Hanya **satu** proses per `DATA_DIR` yang boleh memuat model (file kunci `engine.lock`): server
**atau** `tts_cli.py`, tidak keduanya, karena RAM tidak cukup untuk dua salinan model.

## 3. Struktur folder

```
cpu/
├── server.py             # server HTTP + antrean (stdlib), 1 worker CPU
├── client_local.py       # client Windows (stdlib saja): kirim, pantau, simpan MP3, --detach/--fetch/--jobs
├── tts_cli.py            # CLI langsung di server/laptop: naskah → MP3 tanpa HTTP
├── pipeline.py           # validasi job, orkestrasi, MP3 (dipakai server & CLI)
├── tts_engine.py         # wrapper VoxCPM2 versi CPU: bf16, thread, cek RAM, kunci engine
├── int8_quant.py         # kuantisasi int8 bobot LM untuk mode hemat RAM (LOW_MEMORY=1, butuh torch)
├── script_parser.py      # tag emosi/jeda + normalisasi teks Indonesia   ┐ identik dengan gpu/
├── audio_utils.py        # trim, crossfade, loudnorm 2-pass, encode MP3  ┘ (dicek sync_shared.py)
├── requirements.txt      # dependensi Python (torch CPU & voxcpm dipasang terpisah, lihat isinya)
├── setup_vps.sh          # setup VPS / WSL dengan satu perintah
├── marclabs-tts.service  # template service systemd (dipasang oleh setup_vps.sh --service)
├── .env.example          # konfigurasi: bagian A client Windows, bagian B server
├── lexicon.example.json  # contoh leksikon pelafalan
├── examples/             # naskah_contoh.txt, segments_contoh.json
├── voices/               # template transkrip + panduan rekaman (rekaman .wav TIDAK disimpan di sini)
├── tests/                # unit test (engine palsu, tanpa model)
└── data/                 # DATA_DIR default, dibuat otomatis (suara, model, job). Jangan di-commit
```

## 4. Kebutuhan

| Komponen | Minimum | Catatan |
|---|---|---|
| CPU | 4 core / vCPU, x86_64 | Lebih banyak core = lebih cepat. bf16 native (`avx512_bf16` / `amx_bf16`) lebih cepat |
| RAM | **8 GB + swap 8 GB** | Puncak saat model dimuat ±11 GB (perkiraan). `setup_vps.sh` membuat swap otomatis. RAM 6 GB + swap 8 GB: pakai [mode hemat RAM](#11-vps-ram-6-gb-mode-hemat-ram) |
| Disk | ±20 GB kosong | Model ±5 GB, venv (PyTorch CPU dll.) ±1–2 GB, swap 8 GB, hasil job |
| OS | Ubuntu 22.04 / 24.04 64-bit | VPS berbasis **KVM**. VPS container (OpenVZ/LXC) biasanya tidak mengizinkan swap |
| Jaringan | Unduh ±6 GB sekali | Model dari Hugging Face + paket Python |
| Windows | Python 3.10+ dan OpenSSH client (bawaan Windows 10/11) | Client tidak butuh `pip install` |

## 5. Setup VPS

### 5.1 Upload folder `cpu/` ke VPS

Dari terminal **WSL** di laptop. rsync melewati folder `data/` (model & suara lokal), `.venv/`, dan `.env` milik
laptop:

```bash
rsync -av --exclude /data/ --exclude /.venv/ --exclude /.env --exclude __pycache__/ \
  ~/runpod/marclabs/cpu/ USER@IP_VPS:~/marclabs-tts/
```

Ganti `USER@IP_VPS` dengan user dan alamat IP VPS Anda. Tanpa rsync di VPS (`sudo apt-get install rsync`), bisa
juga `scp -r ~/runpod/marclabs/cpu USER@IP_VPS:~/marclabs-tts`, asalkan `cpu/data/` di laptop belum berisi
model 5 GB.

> Login ke VPS hanya sebagai root? Buat user biasa dulu: `adduser tts && usermod -aG sudo tts`, upload folder
> ke `/home/tts/marclabs-tts`, lalu login sebagai `tts`. Aplikasi sebaiknya tidak berjalan sebagai root.

### 5.2 Jalankan setup

```bash
ssh USER@IP_VPS
cd ~/marclabs-tts
sudo bash setup_vps.sh --service
```

Yang dikerjakan `setup_vps.sh` (±5–10 menit, aman dijalankan ulang):

1. `apt-get`: `python3`, `python3-venv`, `python3-dev`, `ffmpeg`.
2. **Swap** di `/swapfile` bila RAM bebas + swap bebas < 12,5 GB (11,5 GB yang dicek saat model dimuat + 1 GB
   cadangan untuk OS & layanan lain): minimal 8 GB, lebih besar bila kekurangannya lebih dari itu (fallocate,
   cadangan dd); bila `/swapfile` sudah dipakai (mis. swap bawaan provider), ditambahkan sebagai `/swapfile2`.
   Didaftarkan di `/etc/fstab` agar tetap aktif setelah reboot, plus `vm.swappiness=10`
   (`/etc/sysctl.d/99-marclabs-tts.conf`).
3. venv `.venv` milik user Anda: torch 2.10.0 **versi CPU** (index PyTorch CPU), `requirements.txt`, lalu
   `voxcpm==2.0.3 --no-deps`, kemudian cek semua import.
4. `.env` dari `.env.example` dengan `TTS_API_KEY` acak (chmod 600) bila `.env` belum ada, serta folder
   `data/voices/`. Di mesin dengan RAM fisik < 7,5 GB (mis. VPS 6 GB), `.env` baru juga berisi `LOW_MEMORY=1`
   ([mode hemat RAM](#11-vps-ram-6-gb-mode-hemat-ram): LM int8, cache KV 2048, potongan 120 karakter). `.env`
   yang sudah ada tidak diubah.
5. `--service`: memasang `/etc/systemd/system/marclabs-tts.service` dengan user dan path sungguhan, lalu
   enable + start.
6. Mencetak info CPU (bf16 native atau tidak), status mode hemat RAM, RAM + swap bebas, dan langkah berikutnya.

Opsi lain: `--download-model` (unduh model ±5 GB sekarang, sebelum service start), `--swap-size 12G`,
`--no-swap`, `--user NAMA`, `--help`.

### 5.3 Upload suara referensi

Siapkan rekaman mengikuti **[voices/README.md](voices/README.md)**. Di Windows, kumpulkan di satu folder bernama
`voices` (mis. `D:\vo\voices\` berisi `default.wav` + `default.txt`, `santai.wav` + `santai.txt`, dst.), lalu
dari PowerShell:

```powershell
scp -r D:\vo\voices USER@IP_VPS:~/marclabs-tts/data/
```

Hasilnya `~/marclabs-tts/data/voices/default.wav`, `default.txt`, dst. **`default` wajib ada.** Server memindai
ulang folder ini setiap job, jadi suara bisa ditambah atau diganti tanpa restart.

Leksikon pelafalan (opsional), di VPS: `cp lexicon.example.json data/lexicon.json`, lalu edit.

### 5.4 Start pertama: unduh & muat model

```bash
journalctl -u marclabs-tts -f
```

Urutan pada start pertama:

1. Cek RAM bebas + swap bebas (butuh ±11,5 GB untuk bf16).
2. `Mengunduh openbmb/VoxCPM2@... (sekali saja, ~5 GB)`: beberapa menit, tergantung bandwidth VPS.
3. Memuat model ke RAM: **beberapa menit** (sebagian lewat swap). Dengan `LOW_MEMORY=1` ada baris tambahan, antara
   lain `Uji kernel int8: ...` sebelum model dimuat dan `Kuantisasi int8 (lm): 252 layer, ...` sesudahnya (bagian 11).
4. Server siap. Start berikutnya melewati langkah 2.

Cek status di VPS (`"loading"` lalu `"ok"`):

```bash
KEY=$(grep '^TTS_API_KEY=' ~/marclabs-tts/.env | cut -d= -f2-)
curl -s -H "Authorization: Bearer $KEY" http://127.0.0.1:8000/health
```

| Perintah | Fungsi |
|---|---|
| `systemctl status marclabs-tts` | Status singkat |
| `journalctl -u marclabs-tts -f` | Log berjalan (Ctrl+C untuk keluar) |
| `sudo systemctl restart marclabs-tts` | Setelah update kode atau `.env`. Job yang sedang diproses berhenti di akhir potongan yang sedang dikerjakan (`CANCELLED`; bila semua potongan sudah selesai, hasilnya tetap disimpan); antrean tetap |
| `sudo systemctl stop marclabs-tts` | Mis. sebelum memakai `tts_cli.py` |

> Bila model **gagal dimuat** (mis. RAM + swap kurang, unduhan gagal, model sedang dipakai `tts_cli.py`), server
> tetap hidup dan melaporkan errornya di `/health` dan di log. Job yang sudah antre **tidak dijalankan dan tidak
> dihapus** (tetap `IN_QUEUE`), job TTS baru ditolak dengan HTTP 503 (`tts_engine_error`), dan server **mencoba
> memuat ulang otomatis** (setelah 1 menit, 5 menit, lalu setiap 15 menit). Setelah penyebabnya diperbaiki,
> percepat dengan `python client_local.py --action warmup` (atau `sudo systemctl restart marclabs-tts`); setelah
> model siap, antrean langsung diproses.

## 6. Pemakaian dari Windows (SSH tunnel + client)

### 6.1 Siapkan client

Client = `client_local.py` di folder `cpu/` (Python 3.10+, tanpa `pip install`). Jalankan dari folder proyek di
WSL atau dari salinannya di Windows:

```powershell
cd \\wsl.localhost\Ubuntu-26.04\home\socialcrab\runpod\marclabs\cpu
Copy-Item .env.example .env      # bila .env belum ada
notepad .env                     # isi TTS_API_KEY dengan nilai yang SAMA dengan .env di VPS
```

Lihat API key di VPS: `ssh USER@IP_VPS "grep '^TTS_API_KEY=' ~/marclabs-tts/.env"`.
`TTS_SERVER_URL` biarkan `http://127.0.0.1:8000` (ujung tunnel di laptop).

### 6.2 Buka SSH tunnel

Di jendela PowerShell **terpisah**, biarkan terbuka selama memakai client:

```powershell
ssh -N -o ServerAliveInterval=60 -L 8000:127.0.0.1:8000 USER@IP_VPS
```

Port 8000 di laptop diteruskan (terenkripsi) ke `127.0.0.1:8000` di VPS, jadi server tidak perlu dibuka ke
internet. Saran: login dengan SSH key (`ssh-keygen -t ed25519`, lalu tambahkan isi `id_ed25519.pub` ke
`~/.ssh/authorized_keys` di VPS) agar tidak mengetik password setiap kali.

Port 8000 di laptop sudah dipakai (mis. server di WSL)? Pakai port lain:
`ssh -N -L 8001:127.0.0.1:8000 USER@IP_VPS`, lalu di PowerShell client:
`$env:TTS_SERVER_URL = "http://127.0.0.1:8001"` (env asli didahulukan atas `.env`).

### 6.3 Cek server

```powershell
python client_local.py --server-health          # status model (loading/ok/error), antrean, worker
python client_local.py --action warmup          # tunggu sampai model selesai dimuat
python client_local.py --action list_voices     # pastikan default, santai, semangat, serius, pelan terbaca
```

### 6.4 Generate voice-over

```powershell
# Cek tag & normalisasi secara lokal dulu (tanpa server)
python client_local.py examples\naskah_contoh.txt --preview --lexicon lexicon.example.json

# 1 video: kirim, pantau antrean + progres + ETA, simpan examples\naskah_contoh.mp3
python client_local.py examples\naskah_contoh.txt

# Batch: semua masuk antrean, diproses satu per satu
python client_local.py ep01.txt ep02.txt ep03.txt --out-dir hasil

# Draft lebih cepat (kualitas sedikit turun)
python client_local.py naskah.txt --timesteps 8

# Segmen terstruktur (JSON) + simpan metadata timeline & statistik (RTF, puncak RAM)
python client_local.py examples\segments_contoh.json --save-meta
```

`--preview` memotong naskah dengan aturan server: `MAX_CHARS_PER_CHUNK`, atau 120 karakter bila `LOW_MEMORY=1`,
selain itu 200, dibaca dari `.env` client (di laptop, client dan server memakai `.env` yang sama). Untuk VPS yang
memakai [mode hemat RAM](#11-vps-ram-6-gb-mode-hemat-ram), tambahkan `--option max_chars_per_chunk=120` (atau
`LOW_MEMORY=1` di `.env` client) agar jumlah potongan dan jeda di pratinjau sama dengan hasil server.

Selama menunggu, client mencetak posisi antrean, lalu progres potongan (chunk) beserta perkiraan sisa waktu,
mis. `chunk 12/31 (39%) | berjalan 18m20s | sisa ~29m02s`. Setelah selesai, client mencetak durasi audio,
RTF, lama proses & antre, dan puncak RAM server.

### 6.5 Job panjang: `--detach`, `--fetch`, `--jobs`, `--cancel`

VO 5 menit bisa makan ±1–1,5 jam di CPU. Laptop tidak perlu menyala selama itu:

```powershell
python client_local.py ep01.txt ep02.txt --detach      # kirim lalu keluar; mencetak id job + perintah --fetch
# ... laptop boleh dimatikan, tunnel boleh putus: server tetap memproses antrean ...
python client_local.py --jobs                          # job terbaru & statusnya (tunnel harus aktif lagi)
python client_local.py --fetch cpu-1a2b... cpu-3c4d... --out-dir hasil   # tunggu bila belum selesai, lalu simpan MP3
python client_local.py --cancel cpu-1a2b...            # batalkan job
```

- Hasil disimpan di server selama `RESULT_TTL_HOURS` (default 72 jam) setelah job selesai.
- `--fetch` menamai file dari `output_name` job (default: nama file naskah). Tanpa `--out-dir` / `-o`, file
  disimpan di `TTS_OUTPUT_DIR`, atau di folder kerja saat ini.
- **Ctrl+C** saat menunggu (mode biasa maupun `--mode runsync`) membatalkan job yang belum selesai: job yang
  masih antre langsung batal, job yang sedang diproses berhenti di akhir potongan yang sedang dikerjakan (di CPU
  bisa beberapa menit). **Ctrl+C saat `--fetch` hanya berhenti menunggu**; job tetap diproses.
- Bila server tidak bisa dihubungi selama 30 menit (mis. tunnel putus), client berhenti menunggu **tanpa**
  membatalkan job. Ambil hasilnya nanti dengan `--fetch`.
- Bila model di server gagal dimuat, client berhenti menunggu job yang masih antre **tanpa** membatalkannya dan
  mencetak errornya. Job itu diproses setelah model berhasil dimuat ulang (lihat catatan di bagian 5.4).
- Bila server di-restart dengan rapi (`systemctl restart`/`stop`, reboot VPS), job yang antre tetap ada dan
  dilanjutkan. Job yang sedang diproses berhenti di akhir potongan yang sedang dikerjakan dan ditandai
  `CANCELLED` (`Job dibatalkan karena server berhenti; kirim ulang bila masih diperlukan.`); bila semua
  potongannya sudah selesai (tinggal encode MP3), hasilnya tetap disimpan (`COMPLETED`).
- Bila server mati paksa (OOM killer, listrik/VPS mati mendadak, atau berhenti lebih dari 10 menit lalu
  di-`SIGKILL` systemd), job yang sedang diproses ditandai `FAILED`
  (`Server dimulai ulang saat job diproses; kirim ulang.`) saat server start lagi.

### 6.6 Opsi client

| Opsi | Fungsi |
|---|---|
| `-o hasil.mp3` | Path output (tepat 1 file input atau 1 id `--fetch`) |
| `--out-dir DIR` | Folder output (default: env `TTS_OUTPUT_DIR`, lalu folder naskah; untuk `--fetch`: folder kerja) |
| `--mode run` / `--mode runsync` | `run` = kirim + polling (default). `runsync` = kirim, lalu server menahan cek status maks. 300 s sampai job selesai (job pendek langsung jadi), lalu polling |
| `--emotion santai` | Emosi awal bila naskah tidak diawali tag |
| `--bitrate 128k` | 48k / 64k / 96k / 128k / 160k / 192k |
| `--lufs -16` / `--lufs off` | Target loudness |
| `--crossfade-ms 30` | Crossfade antar potongan (disarankan 20–50) |
| `--seed 42` | Hasil bisa diulang (generasi model bersifat acak) |
| `--timesteps 8` | Langkah difusi 4–30 (default server 10). 6–8 lebih cepat, kualitas sedikit turun |
| `--lexicon file.json` | Leksikon pelafalan tambahan untuk request ini |
| `--inline-voices DIR` | Kirim `<nama>.wav` + `<nama>.txt` langsung di request (maks. 5 MB per suara) |
| `--option KEY=VALUE` | Opsi lanjutan, mis. `--option cfg_value=1.8 --option max_chars_per_chunk=150` |
| `--save-meta` | Simpan timeline segmen, statistik, & peringatan ke `<nama>.meta.json` |
| `--preview` | Parse naskah secara lokal saja (tanpa server). Panjang potongan: `MAX_CHARS_PER_CHUNK`, 120 bila `LOW_MEMORY=1`, selain itu 200 (dari `.env` client); server mode hemat RAM: tambah `--option max_chars_per_chunk=120` |
| `--detach` | Kirim lalu keluar (cetak id job + perintah `--fetch`) |
| `--fetch ID [ID ...]` | Tunggu job yang sudah dikirim, lalu simpan MP3-nya |
| `--jobs [N]` | Tampilkan N job terbaru di server (default 20) |
| `--cancel ID [ID ...]` | Batalkan job di server |
| `--timeout`, `--poll-interval` | Batas waktu PER JOB sejak mulai diproses (default 28800 s = 8 jam) & interval polling (default 10 s) |
| `--server-health` | Tampilkan `GET /health` server |
| `--action warmup\|list_voices\|health` | Aksi tanpa audio |
| `--env-file PATH` | File `.env` lain (default: `.env` di folder script, lalu folder kerja) |
| `-v` | Detail respons |

Dua file input yang menghasilkan nama output sama ditolak sebelum dikirim.
Exit code: 0 = semua sukses, 1 = ada yang gagal, 2 = salah pemakaian, 130 = dibatalkan (Ctrl+C).

## 7. Langsung di server: `tts_cli.py`

Tanpa HTTP dan tanpa client: cocok untuk render langsung di VPS, atau di laptop (bagian 8). Input sama dengan
client (`.txt` bertag atau `.json` segmen).

```bash
cd ~/marclabs-tts
sudo systemctl stop marclabs-tts       # WAJIB bila service berjalan: model hanya boleh dimuat satu proses
.venv/bin/python tts_cli.py examples/naskah_contoh.txt
.venv/bin/python tts_cli.py ep01.txt ep02.txt --out-dir hasil --save-meta
.venv/bin/python tts_cli.py naskah.txt --timesteps 8 --threads 3
sudo systemctl start marclabs-tts
```

Model dimuat **sekali per perintah** (beberapa menit), lalu semua file diproses berurutan. Sebelum model dimuat,
semua input sudah dicek: opsi, tag & isi naskah, panjang naskah, dan suara referensi yang dibutuhkan (mis.
`default` di `DATA_DIR/voices`). Input salah berhenti dengan exit 2 dan suara yang belum ada dengan exit 1
(`voice_not_found`), keduanya tanpa mengunduh atau memuat model. Selama proses, CLI mencetak progres potongan + ETA
(`chunk 12/31 (39%) | berjalan 18m20s | sisa ~29m02s`). Untuk setiap file, CLI mencetak baris ringkasan,
contohnya (angka ilustrasi, bukan hasil pengukuran):

```
   audio 90.0 s (1m30s) | proses 1080.0 s (18m00s) | RTF 12.00 | puncak RAM 6800 MB
```

**Membaca RTF:** RTF = waktu proses ÷ durasi audio. Pada contoh di atas, audio 1,5 menit selesai dalam
18 menit → RTF 12, sehingga VO 5 menit butuh ±1 jam. Puncak RAM sudah termasuk bobot model (beberapa GB itu
normal). Bila beberapa file diproses, baris terakhir merangkum total durasi, waktu proses, dan RTF.

| Opsi | Fungsi |
|---|---|
| `FILE [FILE ...]` | Naskah `.txt` (bertag) atau `.json` (segmen) |
| `-o OUT.mp3` / `--out-dir DIR` | Output (default: env `TTS_OUTPUT_DIR`, lalu di samping naskah) |
| `--emotion`, `--bitrate`, `--lufs`, `--crossfade-ms`, `--seed`, `--timesteps`, `--option KEY=VALUE` | Sama dengan client |
| `--lexicon file.json`, `--inline-voices DIR` | Leksikon tambahan (di atas `DATA_DIR/lexicon.json`) / suara dari folder lain |
| `--threads N` | Jumlah thread CPU (default: semua; sama dengan `TORCH_NUM_THREADS`) |
| `--low-memory` | Mode hemat RAM untuk VPS 6 GB (sama dengan `LOW_MEMORY=1`, bagian 11) |
| `--save-meta` | Simpan `<nama>.meta.json` |
| `--preview` | Parse saja, tanpa memuat model |
| `--action warmup\|list_voices\|health` | Aksi tanpa audio (`warmup` memuat model; `list_voices` & `health` tidak) |
| `--env-file PATH`, `-v` | File `.env` lain; log INFO engine & pipeline |

Ctrl+C membatalkan di batas potongan berikutnya (exit 130). Exit code: 0 = sukses, 1 = ada yang gagal,
2 = salah pemakaian, 130 = dibatalkan. Bila server sedang berjalan (kunci model dipegang), CLI berhenti dengan
pesan `Model sudah dimuat oleh proses lain ...` (exit 1).

Render panjang lewat SSH: pakai `tmux` agar proses tidak ikut berhenti saat koneksi SSH putus:

```bash
tmux new -s vo                  # jalankan tts_cli.py di dalamnya; lepas: Ctrl+B lalu D; kembali: tmux attach -t vo
nohup .venv/bin/python tts_cli.py ep01.txt ep02.txt --out-dir hasil > render.log 2>&1 &   # alternatif
```

Ambil hasil ke Windows (PowerShell): `scp "USER@IP_VPS:marclabs-tts/hasil/*.mp3" .`

## 8. Laptop / WSL2

Contoh: laptop i3-1220P (10 core / 12 thread), RAM Windows 15,7 GB. Secara default WSL hanya melihat ±7,6 GB RAM +
2 GB swap. Itu kurang dari ±11,5 GB yang dibutuhkan saat model dimuat, sehingga server/CLI menolak memuat model
dengan pesan `RAM + swap tidak cukup ...`.

### 8.1 Atur RAM & swap WSL

Buat atau edit `%UserProfile%\.wslconfig` (Notepad → Save as type "All files", nama persis `.wslconfig`):

```ini
[wsl2]
memory=10GB
swap=8GB
```

Lalu di PowerShell: `wsl --shutdown`, tunggu ±10 detik, buka Ubuntu lagi, dan cek `free -h` (Mem ±9,7 Gi,
Swap 8,0 Gi).

- `memory=10GB` menyisakan ±5,7 GB untuk Windows. Tutup aplikasi berat (browser dengan banyak tab, game) saat
  render.
- `wsl --shutdown` menghentikan semua distro WSL (termasuk Docker Desktop). Simpan pekerjaan di WSL dulu.
- Versi minimal: cukup `swap=8GB` (RAM tetap 7,6 GB). Cek RAM lolos, tetapi model (±6–7 GB saat sintesis)
  hampir memenuhi RAM, sehingga lebih sering swap dan lebih lambat.

### 8.2 Setup di WSL

```bash
cd ~/runpod/marclabs/cpu
sudo bash setup_vps.sh                 # tanpa --service: di laptop, server/CLI dijalankan manual saat perlu
cp /mnt/d/vo/voices/* data/voices/     # suara referensi (atau lewat Explorer, lihat di bawah)
```

- Di WSL, `setup_vps.sh` tidak membuat swap (swap diatur dari `.wslconfig`).
- Folder suara dari Windows Explorer:
  `\\wsl.localhost\Ubuntu-26.04\home\socialcrab\runpod\marclabs\cpu\data\voices`
- Simpan folder proyek dan `DATA_DIR` di filesystem WSL (`~/...`), **bukan** `/mnt/c`. Membaca model 5 GB dari
  `/mnt/c` jauh lebih lambat, dan kunci model (`engine.lock`) bisa tidak berfungsi di sana.

### 8.3 Render

**Opsi A, CLI langsung (paling sederhana):**

```bash
cd ~/runpod/marclabs/cpu
.venv/bin/python tts_cli.py examples/naskah_contoh.txt
.venv/bin/python tts_cli.py examples/naskah_contoh.txt --threads 4    # simulasi VPS 4 core: bandingkan RTF-nya
```

**Opsi B, server di WSL + client di Windows** (antrean, `--detach` / `--fetch`):

```bash
cd ~/runpod/marclabs/cpu && .venv/bin/python server.py        # terminal WSL; biarkan terbuka
```

```powershell
cd \\wsl.localhost\Ubuntu-26.04\home\socialcrab\runpod\marclabs\cpu
python client_local.py examples\naskah_contoh.txt
```

Tanpa tunnel: WSL2 meneruskan `127.0.0.1:8000` ke Windows secara default. Karena client dan server membaca
`.env` yang sama (folder `cpu/`), `TTS_API_KEY` otomatis cocok.

Tips laptop:

- Colok charger dan pilih mode daya **Best performance**. Jangan biarkan laptop sleep saat render (WSL ikut
  berhenti).
- i3-1220P punya 2 P-core + 8 E-core (12 thread). Default memakai semua thread. Coba `--threads 8` atau
  `--threads 4` dan bandingkan RTF; di CPU hybrid, lebih sedikit thread kadang tidak lebih lambat.

## 9. Tuning kecepatan

| Setelan | Efek (perkiraan) | Cara mengatur |
|---|---|---|
| Thread | Default: semua CPU yang bisa dipakai. Dikurangi = layanan lain lebih responsif, sintesis lebih lambat | `.env` server: `TORCH_NUM_THREADS=3`; CLI: `--threads 3` |
| Langkah difusi | Default 10. 6–8 = ±1,3–1,8× lebih cepat, kualitas sedikit turun | `.env` server: `VOXCPM_TIMESTEPS=8`; per job: `--timesteps 8` |
| Panjang potongan | Default 200 karakter (120 di mode hemat RAM). Lebih pendek: progres & pembatalan lebih responsif, sedikit overhead per potongan. Lebih panjang: risiko artefak naik | `MAX_CHARS_PER_CHUNK`, atau `--option max_chars_per_chunk=150` |
| Cache KV | Bawaan model 8192 posisi; tiap langkah decode memindai seluruh cache. 2048 (default mode hemat RAM) cukup untuk potongan ≤ 200 karakter + referensi ≤ 15 s. Diukur di laptop i3 (hanya bagian LM, bobot acak): langkah decode LM ±2× lebih cepat | `.env` server: `VOXCPM_MAX_LENGTH=2048` (juga tanpa `LOW_MEMORY`) |
| Ulang otomatis | `QUALITY_RETRIES=1`: potongan berdurasi tidak wajar diulang sekali (menambah waktu bila terjadi) | `--option quality_retries=0` untuk draft |
| dtype | bf16 (default) paling hemat RAM. float32 butuh RAM ≥ 16 GB; di CPU tanpa bf16 native mungkin lebih cepat, ukur RTF-nya | `VOXCPM_DTYPE=float32` (hanya bila RAM cukup) |

Kebiasaan yang paling menghemat waktu:

1. Cek naskah dengan `--preview` sebelum mengirim (gratis, instan).
2. Kirim batch dengan `--detach` di sore/malam hari, ambil dengan `--fetch` keesokan harinya.
3. Untuk draft pakai `--timesteps 6`–`8`; render final dengan default 10.
4. Jangan menjalankan pekerjaan berat lain di VPS saat render.

Ukur dari `stats.rtf`, `engine.threads`, dan `engine.peak_ram_mb` di `<nama>.meta.json` (`--save-meta`).

## 10. Memori: kenapa butuh swap

- Bobot model: 2,29 miliar parameter bf16 ±4,6 GB + AudioVAE ±0,38 GB.
- Saat dimuat, VoxCPM2 membangun model dalam float32 dulu (±9,2 GB), lalu mengubahnya ke bf16 dan memuat
  bobot: **puncak ±11 GB** (perkiraan). Setelah itu memori bekas dikembalikan ke OS; saat sintesis pemakaian
  ±6–7 GB (perkiraan).
- VPS 8 GB: puncak saat memuat melebihi RAM, jadi **swap 8 GB** menampung kelebihannya (sekali per start,
  beberapa menit). Saat sintesis model sebagian besar ada di RAM; `vm.swappiness=10` mencegah kernel
  memindahkan bobot model ke swap tanpa perlu.
- float32: ±10–11 GB saat sintesis, puncak ±14 GB. Tidak cocok untuk VPS 8 GB.
- **Cek otomatis sebelum unduh/muat**: RAM bebas + swap bebas harus ≥ 11,5 GB (bf16) atau ≥ 15 GB (float32),
  dalam GiB seperti `free -h`. Bila kurang, server/CLI berhenti dengan pesan berisi perintah menambah swap.
  Ambang bisa diubah dengan `MEMORY_REQUIRED_GB`, dan cek bisa dimatikan dengan `MEMORY_CHECK=0` (risiko proses
  dibunuh OOM killer). Batas memori cgroup/systemd (`MemoryMax`) tidak ikut dihitung.
- RAM fisik < 7 GB memunculkan peringatan: sebagian model akan berada di swap, sehingga sintesis sangat lambat.
  Di VPS 6 GB pakai mode hemat RAM (bagian 11; peringatan baru muncul di bawah 5 GB).
- Pantau dengan `free -h`, `htop`, atau `vmstat 5`. Bila kolom `si`/`so` terus di atas 0 **saat sintesis**, RAM
  kurang dan model bolak-balik ke swap, sehingga proses jadi sangat lambat.

Menambah swap manual (mis. 12 GB, bila `setup_vps.sh` tidak dipakai):

```bash
sudo fallocate -l 12G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

Bila `/swapfile` sudah ada dan aktif, jangan di-`swapoff` saat sedang dipakai (bisa memicu OOM); buat file kedua
`/swapfile2` dengan perintah yang sama, atau jalankan `sudo bash setup_vps.sh --swap-size 12G` yang otomatis
menambahkan kekurangannya sebagai `/swapfile2`.

## 11. VPS RAM 6 GB: mode hemat RAM

Mode ini (default **mati**) membuat versi CPU bisa berjalan di VPS dengan RAM 6 GB (RAM yang terbaca sekitar
5,3–5,8 GB) plus swap 8 GB. `setup_vps.sh` menyalakannya otomatis (`LOW_MEMORY=1`) saat membuat `.env` **baru** di
mesin dengan RAM fisik < 7,5 GB. `.env` yang sudah ada tidak pernah diubah; setup hanya memberi saran.

**Yang berubah:**

| | Normal | Mode hemat RAM (`LOW_MEMORY=1`) |
|---|---|---|
| Lapisan Linear di `base_lm` + `residual_lm` (1,70 miliar parameter, 252 layer) | bf16, ±3,4 GB | int8 + skala per kanal, ±1,7 GB. Diubah sekali setelah model dimuat (±10 detik) |
| Embedding teks di `base_lm` (0,15 miliar parameter) | bf16, ±0,3 GB | tetap bf16, jadi kedua LM (1,85 miliar parameter) turun dari ±3,7 GB ke ±2,0 GB |
| Cache KV (`VOXCPM_MAX_LENGTH`) | 8192 posisi, ±0,30 GB | 2048 posisi, ±0,08 GB |
| Panjang potongan teks default | 200 karakter | 120 karakter (`MAX_CHARS_PER_CHUNK` dan opsi job tetap menang) |
| Peringatan RAM fisik kecil | di bawah 7 GB | di bawah 5 GB |
| `feat_encoder`, `feat_decoder` (DiT), AudioVAE | tetap | tetap. Dengan `LOW_MEMORY_SCOPE=all`, `feat_encoder` + `feat_decoder` ikut int8 (hemat ±0,4 GB lagi, risiko kualitas lebih besar) |

Ukuran bobot dan cache di tabel ini dalam GB desimal (1 GB = 1.000.000.000 byte). Ambang RAM fisik (7 GB / 5 GB),
log, `/health`, dan `tts_cli.py` memakai GiB seperti `free -h`, jadi penghematan 1,70 GB tampil sebagai `1.58 GB`.

**Perkiraan RAM saat sintesis: ±4–4,5 GB** (normal ±6–7 GB). Angka ini **perkiraan** dari ukuran bobot dan
**belum diukur dengan model asli**. Potongan yang mencapai batas panjang voxcpm (model tidak berhenti, ±34 detik
audio) sesaat butuh ±1,4 GiB lagi, terutama untuk decode AudioVAE: total ±5,2 GiB, yang di VPS 6 GB ditampung swap
(perkiraan dari pengukuran dengan bobot acak). Yang sudah diukur di laptop i3-1220P (torch 2.15 CPU, kode asli
voxcpm 2.0.3, dua LM VoxCPM2 ukuran penuh dengan **bobot acak**, tanpa DiT/AudioVAE):

- kuantisasi 252 layer selesai dalam ±8 detik; RSS proses turun 1.618 MiB (±1,70 GB; bobot 3,40 GB → 1,70 GB);
- cache KV 2048 dibanding 8192: RAM turun 216 MiB (±0,23 GB), satu langkah decode LM 506 → 241 ms, dan dengan
  int8 217 ms. DiT difusi dan AudioVAE tidak berubah, jadi percepatan per VO lebih kecil (belum diukur).

**Risiko & batasan:**

- **Suara bisa sedikit berubah.** Pada uji di atas (bobot acak, input sama), keluaran LM int8 dan bf16 punya
  kemiripan kosinus 0,990–0,997; itu bukan ukuran kualitas suara. Versi GGUF VoxCPM2 buatan komunitas menyebut
  kualitas Q8_0 nyaris sama dengan aslinya, tetapi tanpa angka pengukuran. **Dengarkan dulu** beberapa VO
  (bandingkan dengan dan tanpa mode ini, lihat di bawah) sebelum dipakai untuk produksi.
- **Swap tetap wajib.** Kuantisasi baru berjalan SETELAH model dimuat, jadi puncak saat memuat tetap ±11 GB dan cek
  RAM tetap meminta RAM bebas + swap bebas ≥ 11,5 GB. VPS 6 GB: swap 8 GB (`sudo bash setup_vps.sh` membuatnya).
  Saat memuat, swap terpakai banyak selama beberapa menit; itu normal dan hanya sekali per start.
- Cache 2048 cukup untuk potongan ≤ 200 karakter dengan rekaman referensi ≤ 15 detik. Potongan sangat panjang atau
  referensi panjang bisa memenuhinya: job gagal dengan `Cache KV model penuh ...`. Kecilkan `max_chars_per_chunk`
  atau naikkan `VOXCPM_MAX_LENGTH=4096`. Aturan ukurannya: posisi ≈ 2 × (detik referensi × 6,25) + 4 + token
  transkrip referensi + token potongan + patch audio yang dihasilkan (6,25 per detik suara; di batas panjang voxcpm
  sampai 6 × token potongan + 10). Contoh (perkiraan, ±3,5 karakter per token): referensi 15 detik + potongan 120
  karakter ±290 posisi untuk prompt, ±340 di akhir normal, ±510 terburuk; referensi 60 detik ±1030 untuk prompt saja
  dan ±1250–1410 terburuk. Minimum `VOXCPM_MAX_LENGTH` 1024 (cukup untuk referensi ≤ 30 detik dengan potongan
  200 karakter); nilai di luar 1024–32768 diabaikan dengan peringatan.
- Perkalian int8 memakai kernel CPU PyTorch (`_weight_int8pack_mm`). Di laptop uji (AVX2), untuk bf16 kernel ini
  lebih cepat daripada perkalian bf16 biasa. Syarat kernel berbeda per jenis CPU: AVX2 butuh K kelipatan 8 dan baris
  aktivasi sejajar 16 byte; AVX512 (umum di CPU VPS) butuh K kelipatan 16, baris aktivasi sejajar 32 byte, dan baris
  bobot sejajar 16 byte. Di luar syarat itu kernel crash atau salah hitung tanpa error. Kode sengaja memakai syarat
  yang lebih ketat dari semua varian (K kelipatan 64, alamat sejajar 64 byte, selebihnya bobot di-dequantisasi saat
  dipakai); jangan dilonggarkan hanya karena lolos uji di CPU AVX2. Di CPU x86 tanpa AVX2 kernel itu tidak
  tervektorisasi (lebih lambat), jadi otomatis tidak dipakai.
- Varian AVX512 belum pernah dijalankan di mesin pengembang. Karena itu, sebelum model dimuat, server menguji kernel
  di proses terpisah dengan bentuk bobot LM sungguhan (beberapa detik; journal: `Uji kernel int8: ...`). Bila proses
  uji crash, macet lebih dari 120 detik, atau hasilnya salah, server tetap jalan dengan dequantisasi
  (`int8_matmul: fallback`, peringatan di `/health`). Bila server tetap mati saat sintesis di mode ini (journal:
  `code=killed, status=11/SEGV` atau `code=dumped`, lalu `Failed with result 'signal'`/`'core-dump'`; `sudo dmesg`:
  `segfault at ... in libtorch_cpu.so`; job menjadi `FAILED` dengan `Server dimulai ulang saat job diproses`; di
  terminal: `Segmentation fault`), pasang `LOW_MEMORY_FAST_MATMUL=0` (langkah LM ±2× lebih lambat).

**Mengaktifkan:**

```bash
cd ~/marclabs-tts
printf '\nLOW_MEMORY=1\n' >> .env       # server: tambahkan baris ini, lalu restart
sudo systemctl restart marclabs-tts
journalctl -u marclabs-tts -f           # tunggu baris "Kuantisasi int8 (lm): 252 layer, ... (hemat 1.58 GB)"
```

CLI langsung: `.venv/bin/python tts_cli.py naskah.txt --low-memory` (service dihentikan dulu). Cek dari Windows:
`python client_local.py --server-health` → `engine.info` berisi `low_memory: true`, `quantized_layers`,
`quantized_saved_gb` (GiB seperti `free -h`; ±1,58 untuk scope `lm`), `max_length`, dan `int8_matmul` (`fast` =
kernel int8 dipakai). Metadata hasil (`--save-meta`) mencatat `engine.low_memory`. Pratinjau
`client_local.py --preview` di Windows baru memakai potongan 120 karakter bila `.env` client juga berisi
`LOW_MEMORY=1`; atau tambahkan `--option max_chars_per_chunk=120`.

**Membandingkan dengan dan tanpa mode hemat RAM** (paling nyaman di laptop atau VPS 8 GB; di VPS 6 GB mode normal
sangat lambat karena model bolak-balik ke swap):

```bash
sudo systemctl stop marclabs-tts       # model hanya boleh dimuat oleh satu proses
LOW_MEMORY=0 .venv/bin/python tts_cli.py examples/naskah_contoh.txt --seed 7 \
  --option max_chars_per_chunk=120 --save-meta --out-dir banding/normal
.venv/bin/python tts_cli.py examples/naskah_contoh.txt --seed 7 \
  --option max_chars_per_chunk=120 --save-meta --out-dir banding/hemat --low-memory
sudo systemctl start marclabs-tts
```

Seed dan panjang potongan sama, jadi bedanya hanya bobot int8 dan ukuran cache. Dengarkan kedua MP3, lalu
bandingkan baris ringkasan (`RTF`, `puncak RAM`) atau `stats.rtf` dan `engine.peak_ram_mb` di `*.meta.json`. Hasil
tidak akan identik sampel demi sampel (difusi memakai noise acak), jadi nilai dengan telinga.

| Variabel | Default | Keterangan |
|---|---|---|
| `LOW_MEMORY` | `0` | `1` = mode hemat RAM (CLI: `--low-memory`) |
| `LOW_MEMORY_SCOPE` | `lm` | `lm` = `base_lm` + `residual_lm`; `all` = juga `feat_encoder` + `feat_decoder` |
| `VOXCPM_MAX_LENGTH` | kosong: 2048 bila `LOW_MEMORY=1`, selain itu 8192 | Ukuran cache KV (1024–32768; aturan ukuran di atas); boleh dipakai tanpa `LOW_MEMORY` |
| `LOW_MEMORY_FAST_MATMUL` | `1` | `1` = kernel int8, diuji dulu di proses terpisah setiap start; `0` = tanpa kernel int8 dan tanpa uji (jalan keluar bila crash) |

## 12. Konfigurasi (.env)

Semua variabel ada di **[.env.example](.env.example)** beserta default-nya: bagian A untuk client Windows,
bagian B untuk server dan CLI. Server dan CLI membaca `.env` di folder `cpu/`. Environment variable asli selalu
didahulukan. Setelah mengubah `.env` server: `sudo systemctl restart marclabs-tts`.

| Variabel (server) | Default | Keterangan |
|---|---|---|
| `TTS_HOST` / `TTS_PORT` | `127.0.0.1` / `8000` | Selain loopback wajib `TTS_API_KEY` (server menolak start tanpa key) |
| `TTS_API_KEY` | (acak dari setup) | Bearer token; harus sama di client |
| `DATA_DIR` | `cpu/data` | Suara, leksikon, model, job. Pakai path absolut bila diubah |
| `TORCH_NUM_THREADS` | semua CPU | Thread inferensi |
| `VOXCPM_DTYPE` | `auto` (= bfloat16) | `float32` butuh RAM jauh lebih besar |
| `VOXCPM_TIMESTEPS` / `VOXCPM_CFG` / `VOXCPM_CLONE_MODE` | `10` / `2.0` / `ref_continuation` | Kualitas & kecepatan |
| `MEMORY_CHECK` / `MEMORY_REQUIRED_GB` | `1` / `11.5` (bf16), `15` (float32) | Cek RAM + swap sebelum memuat model |
| `LOW_MEMORY` / `LOW_MEMORY_SCOPE` / `VOXCPM_MAX_LENGTH` | `0` / `lm` / kosong | Mode hemat RAM untuk VPS 6 GB (bagian 11) |
| `MAX_QUEUE` / `RESULT_TTL_HOURS` / `MAX_REQUEST_MB` | `20` / `72` / `64` | Antrean, umur hasil, batas body request |
| `MAX_OUTPUT_MB` | `200` (1–1000) | Batas ukuran hasil per job (base64 + metadata) |
| `MP3_BITRATE` / `TARGET_LUFS` / `CROSSFADE_MS` / `TTS_DEFAULT_EMOTION` | `128k` / `-16` / `30` / `default` | Default audio bila client tidak mengirim nilainya |
| `LOG_LEVEL` | `INFO` | Log tidak pernah berisi teks naskah atau audio |

Variabel versi GPU yang tidak berlaku di sini: `VOXCPM_OPTIMIZE`, `VOXCPM_DEVICE` (diabaikan), `VOLUME_ROOT`,
`RUNPOD_*`, `COMPILE_CACHE_ON_VOLUME`.

## 13. Referensi API server

Base URL `http://127.0.0.1:8000` (lewat tunnel). Header: `Authorization: Bearer <TTS_API_KEY>` (wajib bila
`TTS_API_KEY` diisi; salah/tidak ada → HTTP 401). Semua route juga tersedia di bawah `/v2/<id>/` (gaya RunPod,
`<id>` diabaikan), sehingga kode yang dibuat untuk endpoint RunPod cukup diganti base URL-nya.

| Route | Fungsi |
|---|---|
| `POST /run` | Body `{"input": {...}}` → `{"id": "cpu-...", "status": "IN_QUEUE"}`. Naskah langsung di-parse: input salah (termasuk naskah kosong, segmen tanpa `text`, naskah terlalu panjang) → 400 (`invalid_input`), antrean penuh → 429, body terlalu besar → 413, model gagal dimuat → 503 (`tts_engine_error`, job yang sudah antre tetap disimpan) |
| `POST /runsync?wait=60000` | Kirim lalu tunggu maks. `min(wait, 300000)` ms (default 60000). Belum selesai → status `IN_QUEUE`/`IN_PROGRESS` + `id`, lanjutkan dengan `/status` |
| `GET /status/<id>` | `IN_QUEUE` (+ `queuePosition`, `engine_state`; bila model gagal dimuat juga `engine_error`), `IN_PROGRESS` (+ `output`: `stage`, `done`, `total`, `elapsed_sec`, `eta_sec`), `COMPLETED` (+ `output` berisi `audio_base64`; dengan `?audio=0` → `audio_url`), `FAILED` (+ `error`, `error_type`), `CANCELLED`. Juga `delayTime` & `executionTime` (ms). `?wait=MS` = long-poll: server menunggu maks. `min(wait, 300000)` ms sampai job selesai (dipakai `--mode runsync`). Id tidak dikenal → 404 |
| `POST /cancel/<id>` | Job antre langsung batal; job yang berjalan berhenti di batas potongan berikutnya |
| `GET /health` | `status` (`ok` / `loading` / `error`), `engine`, jumlah job per status, `workers`, `load_retry_in_sec` (detik sampai model dicoba dimuat ulang, saat `error`) |
| `GET /jobs?limit=N` | Job terbaru: id, status, output_name, waktu dibuat/selesai, durasi |
| `GET /result/<id>.mp3` | File MP3 (`audio/mpeg`); 404 bila tidak ada, 409 bila belum selesai |

**Input** (`input`) sama dengan versi GPU: `action` (`tts` default, `warmup`, `list_voices`, `health`),
`script` **atau** `segments`, `output_name`, `voices_inline`, dan `options` (`default_emotion`, `normalize_text`,
`lexicon`, `max_chars_per_chunk`, `sentence_pause`, `clause_pause`, `paragraph_pause`, `crossfade_ms`, `cfg_value`,
`inference_timesteps`, `clone_mode`, `seed`, `quality_retries`, `trim_silence`, `target_lufs`, `true_peak_db`,
`mp3_bitrate`, `output_sample_rate`, `max_output_mb`, `return_timeline`). Opsi yang tidak dikenal ditolak.
Perbedaan: `max_output_mb` default 200 (1–1000). Aksi `warmup` / `list_voices` / `health` tidak antre di belakang
job TTS.

**Output sukses** sama dengan versi GPU (`audio_base64`, `duration_sec`, `segments` dengan `start_sec`/`end_sec`
untuk timeline editing, `stats` termasuk `rtf`, `loudness`, `warnings`, `timings`), dengan perbedaan:

- `engine` berisi `threads` dan `peak_ram_mb` (puncak RSS proses, termasuk bobot model), bukan `gpu_name` /
  `optimize` / `peak_vram_mb`;
- `worker` = `{"hostname", "cold_start", "jobs_handled"}`;
- `timings` juga berisi `engine_wait_sec`.

**Error:** `error` (pesan berbahasa Indonesia) + `error_type`: `invalid_input`, `voice_not_found`, `cancelled`,
`tts_engine_error`, `audio_processing_error`, `internal_error` (termasuk RAM habis, dengan saran).

Contoh `curl` di VPS:

```bash
KEY=$(grep '^TTS_API_KEY=' ~/marclabs-tts/.env | cut -d= -f2-)
curl -s -X POST http://127.0.0.1:8000/run -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"input": {"script": "[santai] Halo, ini tes suara.", "output_name": "tes"}}'
curl -s "http://127.0.0.1:8000/status/JOB_ID?audio=0" -H "Authorization: Bearer $KEY"
curl -s -o tes.mp3 "http://127.0.0.1:8000/result/JOB_ID.mp3" -H "Authorization: Bearer $KEY"
```

Hasil disimpan di `DATA_DIR/jobs/<id>.json` + `<id>.mp3` dan dihapus `RESULT_TTL_HOURS` jam setelah selesai.

## 14. Format naskah

Sama persis dengan versi GPU (parser yang sama). Ringkasan:

| Tag | Arti |
|---|---|
| `[default]` `[santai]` `[semangat]` `[serius]` `[pelan]` | Ganti suara/emosi untuk teks berikutnya (`voices/<nama>.wav`) |
| `[/santai]` atau `[/]` | Kembali ke emosi default |
| `[jeda 0.5s]` `[jeda 2s]` `[jeda 1,5 detik]` `[jeda 500ms]` `[jeda]` | Hening sungguhan (tanpa angka = 0,5 s; maksimal 10 s) |
| Baris kosong | Jeda paragraf otomatis 0,6 s |
| Tag nama suara kustom, mis. `[marah]` | Bila `marah.wav` + `marah.txt` ada di `DATA_DIR/voices` |
| Tag lain (`[B-roll: ...]`) | Dibuang, dicatat di `warnings` |

```
[semangat] Pernah kepikiran enggak sih kenapa harga server bisa beda jauh? [jeda 1.2s] [serius] Di video ini kita bedah hitungannya satu per satu.
```

Angka, rupiah, persen, tanggal, jam, dan singkatan dinormalisasi otomatis ke ucapan Bahasa Indonesia. Atur
pelafalan istilah asing lewat leksikon (`DATA_DIR/lexicon.json` atau `--lexicon`). Daftar lengkap alias tag dan
tabel normalisasi ada di `../gpu/README.md`, bagian 12 "Format naskah".

## 15. Troubleshooting

| Gejala | Penyebab & solusi |
|---|---|
| `RAM + swap tidak cukup untuk memuat VoxCPM2 ...` | Tambah swap: `sudo bash setup_vps.sh --swap-size 12G` (total swap file 12 GB; bila `/swapfile` sudah aktif, kekurangannya ditambahkan sebagai `/swapfile2` tanpa `swapoff`), atau perintah di pesan error. WSL: `swap=8GB` di `.wslconfig`, lalu `wsl --shutdown`. Setelah itu `python client_local.py --action warmup` (server mencoba memuat ulang sekarang) atau restart server |
| `Model sudah dimuat oleh proses lain ...` | Server/service sedang memegang model. `sudo systemctl stop marclabs-tts` sebelum `tts_cli.py`, atau kirim lewat `client_local.py` |
| `/health` lama berstatus `loading` | Start pertama: unduh ±5 GB + memuat beberapa menit. Pantau `journalctl -u marclabs-tts -f` |
| `/health` berstatus `error`, job baru ditolak HTTP 503 `[tts_engine_error] Model gagal dimuat: ...` | Model gagal dimuat. Job yang antre tetap disimpan dan server mencoba memuat ulang otomatis (`load_retry_in_sec` di `/health`). Baca pesannya (`--server-health` atau journal), perbaiki, lalu `--action warmup` agar langsung dicoba lagi |
| Proses mati tiba-tiba, log `Killed` / `status=9/KILL`, `sudo dmesg` berisi `Out of memory` | OOM killer: swap kurang atau aplikasi lain memakai RAM. Tambah swap, kurangi layanan lain, jangan memakai `MEMORY_CHECK=0` |
| Jauh lebih lambat dari perkiraan, `vmstat 5` kolom `si`/`so` terus tinggi | RAM kurang saat sintesis sehingga model bolak-balik ke swap. Tutup layanan lain, jangan `float32`, pakai mode hemat RAM (`LOW_MEMORY=1`, bagian 11), atau pakai VPS dengan RAM lebih besar |
| Job gagal `[tts_engine_error] Cache KV model penuh (VOXCPM_MAX_LENGTH=2048) ...` | Potongan teks atau rekaman referensi terlalu panjang untuk cache KV. Kecilkan `--option max_chars_per_chunk=100`, pakai referensi 5–10 detik, atau naikkan `VOXCPM_MAX_LENGTH=4096` lalu restart |
| Service mati saat sintesis, hanya dengan `LOW_MEMORY=1`: `systemctl status` / journal `code=killed, status=11/SEGV` (atau `code=dumped`), `Failed with result 'signal'` (atau `'core-dump'`); di terminal: `Segmentation fault` | Kernel int8 PyTorch bermasalah di CPU ini (`sudo dmesg`: `segfault at ... in libtorch_cpu.so`). Pasang `LOW_MEMORY_FAST_MATMUL=0` di `.env` lalu restart (lebih lambat), atau matikan `LOW_MEMORY` |
| Peringatan `Uji kernel int8 di proses terpisah gagal (...)` di journal / `/health` | Kernel int8 crash, macet, atau salah hitung di CPU ini; server otomatis memakai dequantisasi (`int8_matmul: fallback`, lebih lambat, hasil tetap benar). Agar uji tidak diulang setiap start: `LOW_MEMORY_FAST_MATMUL=0` |
| Lambat dan kolom `st` di `top` tinggi | CPU steal: provider membatasi vCPU bersama. Coba di jam lain, atau paket CPU dedicated |
| `swapon failed: Operation not permitted` / setup menyebut container | VPS OpenVZ/LXC tidak mengizinkan swap. Pilih VPS KVM, atau minta provider menambah swap |
| Service gagal start dengan `status=226/NAMESPACE` | VPS container. Hapus baris `PrivateTmp` dan `ProtectSystem` di `marclabs-tts.service`, lalu `sudo bash setup_vps.sh --service` dan `sudo systemctl restart marclabs-tts` |
| Server menolak start: host bukan loopback tanpa API key | Isi `TTS_API_KEY`, atau kembalikan `TTS_HOST=127.0.0.1` dan pakai SSH tunnel |
| Client tidak bisa terhubung ke `127.0.0.1:8000` | Tunnel belum dibuka atau putus: jalankan lagi `ssh -N -L 8000:127.0.0.1:8000 USER@IP_VPS`. Atau server mati: `systemctl status marclabs-tts` |
| `bind [127.0.0.1]:8000: Address already in use` saat membuka tunnel | Port 8000 di laptop dipakai (mis. server WSL). Pakai `-L 8001:127.0.0.1:8000` + `$env:TTS_SERVER_URL = "http://127.0.0.1:8001"` |
| HTTP 401 | `TTS_API_KEY` di `.env` Windows tidak sama dengan di VPS |
| HTTP 403 `[forbidden] ... Host ... ditolak` / `Request dari halaman web lain ditolak` | Server tanpa `TTS_API_KEY` hanya melayani client di mesin itu (Host `127.0.0.1`/`localhost`, tanpa header Origin dari situs lain). Pakai `TTS_SERVER_URL=http://127.0.0.1:8000`, atau isi `TTS_API_KEY` (wajib untuk reverse proxy / nama host lain) |
| HTTP 429 / 413 | Antrean penuh (`MAX_QUEUE`, default 20) / request lebih besar dari `MAX_REQUEST_MB` (biasanya `--inline-voices`) |
| Job `CANCELLED`: `Job dibatalkan karena server berhenti; kirim ulang bila masih diperlukan.` | Service di-restart/di-stop atau VPS reboot dengan rapi saat job berjalan (job berhenti di akhir potongan yang sedang dikerjakan). Job yang antre tetap diproses setelah server start lagi. Kirim ulang naskah yang dibatalkan |
| Job `FAILED`: `Server dimulai ulang saat job diproses; kirim ulang.` | Server mati paksa saat job berjalan: OOM killer (`sudo dmesg`), listrik/VPS mati mendadak, Ctrl+C dua kali, atau berhenti lebih dari 10 menit lalu di-`SIGKILL` systemd (`TimeoutStopSec`). Dengan `LOW_MEMORY=1` dan journal `status=11/SEGV`: kemungkinan kernel int8, pasang `LOW_MEMORY_FAST_MATMUL=0` (baris di atas). Kirim ulang naskahnya |
| `--fetch` mendapat 404 | Hasil sudah kedaluwarsa (`RESULT_TTL_HOURS`, default 72 jam) atau id salah. Cek `--jobs` |
| `Suara referensi 'default' tidak ditemukan ...` | Upload `default.wav` + `default.txt` ke `DATA_DIR/voices` (bagian 5.3). Cek `--action list_voices` |
| `Gagal mengunduh model ...` | Koneksi ke huggingface.co bermasalah atau disk penuh (`df -h`). Ulangi `sudo bash setup_vps.sh --download-model`, lalu restart service |
| pip mengunduh torch berukuran gigabyte (versi CUDA) | torch terpasang tanpa index CPU: `.venv/bin/pip install --force-reinstall torch==2.10.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cpu` |
| `$'\r': command not found` saat menjalankan `setup_vps.sh` | File tersimpan dengan baris CRLF (Windows): `sed -i 's/\r$//' setup_vps.sh` |
| WSL: `free -h` tidak berubah setelah mengedit `.wslconfig` | Nama file harus persis `.wslconfig` (bukan `.wslconfig.txt`) di `%UserProfile%`; jalankan `wsl --shutdown`, tunggu ±10 detik |
| `python` tidak dikenal di Windows | Install Python 3.10+ (centang "Add to PATH"), atau pakai `py client_local.py ...` |
| Suara kurang mirip, tempo aneh, dengung di kalimat panjang | Sama dengan versi GPU: rekaman referensi lebih bersih (8–12 s, transkrip persis), `--option max_chars_per_chunk=150`, `--option cfg_value=1.8` |

## 16. Keamanan

- Default server hanya mendengarkan `127.0.0.1`, jadi **tidak bisa diakses dari internet**. Akses dari laptop
  lewat SSH tunnel (terenkripsi, memakai login SSH Anda).
- `TTS_API_KEY` acak tetap diisi oleh `setup_vps.sh` untuk melindungi dari user/proses lain di VPS. Semua route
  butuh `Authorization: Bearer <key>`.
- Tanpa `TTS_API_KEY` (hanya boleh di loopback, mis. laptop), server menolak (HTTP 403) request yang header
  `Origin`-nya bukan localhost atau `Host`-nya bukan `127.0.0.1`/`localhost`/`[::1]`. Jadi halaman web yang dibuka
  di browser (termasuk lewat trik DNS rebinding) tidak bisa memakai server lokal Anda. Tetap disarankan mengisi
  `TTS_API_KEY`.
- **Jangan buka port 8000** di firewall. Dengan ufw: `sudo ufw allow OpenSSH && sudo ufw enable` (port lain tetap
  tertutup).
- SSH: pakai SSH key. Setelah login dengan key berhasil, matikan login password (`PasswordAuthentication no` di
  `/etc/ssh/sshd_config`, lalu `sudo systemctl restart ssh`).
- Bila API memang harus diakses publik (mis. dari server lain), biarkan server di `127.0.0.1` dan pasang
  **HTTPS reverse proxy** di depannya, mis. Caddy (sertifikat TLS otomatis):

  ```
  tts.domainanda.com {
      reverse_proxy 127.0.0.1:8000
  }
  ```

  Untuk nginx, naikkan batasnya: `client_max_body_size 64m;` dan `proxy_read_timeout 360s;` (`/runsync` bisa
  menunggu sampai 300 s). Jangan pernah membuka server lewat HTTP biasa ke internet: API key dan audio akan
  terlihat di jaringan. Bila `TTS_HOST` bukan loopback, server menolak start tanpa `TTS_API_KEY`.
- `.env` (berisi API key) dibuat dengan izin 600. Log hanya mencatat panjang teks, tidak pernah isi naskah atau
  audio.
- Rekaman suara adalah data biometrik pribadi: `DATA_DIR` dibuat dengan izin 750, dan `data/` sudah masuk
  `.gitignore`.

## 17. Update, pengujian, uninstall

**Update kode di VPS:** jalankan lagi perintah rsync dari bagian 5.1, lalu:

```bash
cd ~/marclabs-tts
sudo bash setup_vps.sh --service      # bila requirements.txt / template service berubah (aman diulang)
sudo systemctl restart marclabs-tts
```

**Unit test** (engine palsu, tanpa model; butuh ffmpeg):

```bash
cd ~/marclabs-tts          # atau ~/runpod/marclabs/cpu
.venv/bin/python -m unittest discover -s tests -v
```

`tests/test_int8_quant.py` (kuantisasi int8 mode hemat RAM) butuh torch: dengan `.venv` dari `setup_vps.sh` ikut
diuji, dengan Python tanpa torch otomatis di-skip.

**Uji rantai server + client tanpa model** (mis. di laptop, sebelum mengunduh 5 GB): engine palsu menghasilkan
audio sintetis, tetapi tetap butuh `default.wav` + `default.txt` di folder suaranya:

```bash
mkdir -p /tmp/tts-fake/voices && cp data/voices/default.* /tmp/tts-fake/voices/
TTS_ENGINE=fake FAKE_CHUNK_DELAY=1 DATA_DIR=/tmp/tts-fake .venv/bin/python server.py --port 8010
```

```powershell
$env:TTS_SERVER_URL = "http://127.0.0.1:8010"; python client_local.py examples\naskah_contoh.txt
```

**Uninstall** (VPS):

```bash
sudo systemctl disable --now marclabs-tts
sudo rm /etc/systemd/system/marclabs-tts.service /etc/sysctl.d/99-marclabs-tts.conf && sudo systemctl daemon-reload
rm -rf ~/marclabs-tts            # termasuk data/ (suara, model, hasil job)
# Swap (opsional): sudo swapoff /swapfile && sudo rm /swapfile, lalu hapus baris /swapfile di /etc/fstab
```

## 18. Lisensi & etika

- **VoxCPM2**: kode & bobot Apache-2.0 ("free for commercial use"). Kartu model **melarang** penggunaan untuk
  peniruan identitas, penipuan, atau disinformasi, dan meminta konten AI diberi label.
- Hanya kloning **suara Anda sendiri** (atau dengan izin tertulis pemilik suara).
- Ikuti kebijakan platform: YouTube mewajibkan pengungkapan konten sintetis yang realistis.
- Dependensi lain: PyTorch (BSD), librosa (ISC), ffmpeg dari repo Ubuntu (LGPL/GPL, dipakai sebagai program
  terpisah). Jangan commit file `.env` (berisi API key) maupun rekaman suara pribadi.
