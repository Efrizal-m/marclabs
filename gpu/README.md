# marclabs-tts — TTS Bahasa Indonesia + Voice Cloning di RunPod Serverless (ultra hemat)

API Text-to-Speech untuk voice-over (VO) konten komersial berbahasa Indonesia dengan **suara Anda sendiri**
(zero-shot voice cloning), berjalan di **RunPod Serverless GPU 16 GB** dengan biaya hanya saat dipakai.

- Model: **VoxCPM2** (`openbmb/VoxCPM2`, lisensi **Apache-2.0**, bebas dipakai komersial)
- Satu video = **satu panggilan API** (cold start dibayar sekali per video/batch)
- Tag emosi `[santai]` `[semangat]` `[serius]` `[pelan]` + tag jeda `[jeda 1.2s]`
- Output **MP3 mono 128 kbps** (base64), loudness ternormalisasi (−16 LUFS), crossfade 30 ms

> Semua harga/angka performa di dokumen ini dicek per 2026-12-01. Angka kecepatan & biaya per video adalah
> **perkiraan** — ukur sendiri dari field `timings`, `engine.load_sec`, dan `stats.rtf` di setiap respons.

## Daftar isi

1. [Ringkasan arsitektur](#1-ringkasan-arsitektur)
2. [Kenapa VoxCPM2 (bukan Qwen3-TTS)](#2-kenapa-voxcpm2-bukan-qwen3-tts)
3. [Struktur proyek](#3-struktur-proyek)
4. [Prasyarat](#4-prasyarat)
5. [Langkah 1 — Rekam suara referensi](#5-langkah-1--rekam-suara-referensi)
6. [Langkah 2 — Build & push Docker image](#6-langkah-2--build--push-docker-image)
7. [Langkah 3 — Buat Network Volume 15 GB](#7-langkah-3--buat-network-volume-15-gb)
8. [Langkah 4 — Upload suara & leksikon ke volume](#8-langkah-4--upload-suara--leksikon-ke-volume)
9. [Langkah 5 — Buat Serverless Endpoint (setelan paling hemat)](#9-langkah-5--buat-serverless-endpoint-setelan-paling-hemat)
10. [Langkah 6 — Siapkan client di Windows](#10-langkah-6--siapkan-client-di-windows)
11. [Langkah 7 — Generate voice-over](#11-langkah-7--generate-voice-over)
12. [Format naskah](#12-format-naskah)
13. [Referensi API](#13-referensi-api)
14. [Optimasi biaya](#14-optimasi-biaya)
15. [Pengujian lokal (tanpa GPU)](#15-pengujian-lokal-tanpa-gpu)
16. [Troubleshooting](#16-troubleshooting)
17. [Lisensi & etika](#17-lisensi--etika)

---

## 1. Ringkasan arsitektur

```
Windows (client_local.py)                       RunPod Serverless (GPU 16 GB, 1 worker)
┌──────────────────────────┐   POST /run     ┌───────────────────────────────────────────────────┐
│ naskah.txt (tag Claude)  │ ──────────────▶ │ handler.py                                        │
│  [semangat] ... [jeda 1s]│   {"input":...} │  1. validasi input                                │
│                          │                 │  2. script_parser: tag emosi/jeda + normalisasi   │
│                          │   GET /status   │     angka, Rp, %, singkatan -> chunk ≤200 karakter│
│ simpan naskah.mp3  ◀──── │ ◀────────────── │  3. VoxCPM2 (bf16, sudah hangat di VRAM):         │
│ (decode base64)          │  audio_base64   │     clone suara per emosi dari voices/<emosi>.wav │
└──────────────────────────┘                 │  4. trim hening + jeda + crossfade 30 ms          │
                                             │  5. loudnorm 2-pass (-16 LUFS) -> MP3 128k (ffmpeg)│
                                             │  6. base64 (bitrate turun otomatis bila > 10 MB)  │
                                             └──────────────┬────────────────────────────────────┘
                                                            │ /runpod-volume (Network Volume 15 GB)
                                                            ├── huggingface/  (model ±4,96 GB, sekali unduh)
                                                            ├── cache/        (cache torch.compile)
                                                            ├── voices/       (default.wav+txt, santai..., dst.)
                                                            └── lexicon.json  (opsional: pelafalan kustom)
```

Model dimuat **sekali** per worker sebelum job pertama diambil (warm loading). Semua segmen dalam satu job,
dan job berikutnya selama worker masih hidup, memakai bobot yang sama di VRAM.

## 2. Kenapa VoxCPM2 (bukan Qwen3-TTS)

| Kriteria | **VoxCPM2** (dipakai) | Qwen3-TTS |
|---|---|---|
| Lisensi kode & bobot | Apache-2.0, "free for commercial use" | Apache-2.0 |
| **Bahasa Indonesia** | **Resmi** (1 dari 30 bahasa). MiniMax-MLS Indonesia: WER 1,084 / kemiripan suara 80,0 (dilaporkan pembuat model) | **Tidak didukung**: hanya 10 bahasa (zh, en, ja, ko, de, fr, ru, pt, es, it). `language="Indonesian"` ditolak dengan `ValueError`, hanya mode `Auto`. Evaluasi pihak ketiga menunjukkan kualitas turun drastis di luar 10 bahasa tersebut |
| Ukuran | 2B parameter (±4,96 GB) | 0,6B / 1,7B |
| VRAM | ±8 GB (puncak), muat di 16 GB | ±6 GB (1,7B) |
| Output | 48 kHz | 24 kHz |
| Kecepatan | RTF ±0,30 di RTX 4090 (dengan torch.compile) | Jalur standar `qwen-tts` ±0,82x realtime di RTX 4090 |
| Voice cloning | Referensi + transkrip ("ultimate cloning"), meniru emosi & tempo rekaman | 3 detik referensi |
| Dependensi | `voxcpm==2.0.3` (bisa dipasang ramping) | `qwen-tts` mem-pin `transformers==4.57.3` |

**OmniVoice** tidak dipakai karena bobotnya berlisensi **CC-BY-NC** (non-komersial).

Kesimpulan: untuk VO Bahasa Indonesia di GPU 16 GB, VoxCPM2 adalah satu-satunya dari kedua kandidat yang
resmi mendukung Bahasa Indonesia, berlisensi komersial, dan muat di VRAM 16 GB.

## 3. Struktur proyek

```
marclabs/
├── Dockerfile               # base pytorch runtime 2.10.0-cuda12.8 + ffmpeg statis (multi-stage)
├── .dockerignore
├── .gitignore
├── requirements.txt         # dependensi worker (voxcpm dipasang --no-deps di Dockerfile)
├── handler.py               # entrypoint RunPod: validasi, orkestrasi, MP3, base64, error handling
├── tts_engine.py            # wrapper VoxCPM2, cache /runpod-volume, voice registry, perakitan audio
├── script_parser.py         # parser tag emosi/jeda + normalisasi teks Indonesia + chunking
├── voice_catalog.py         # katalog pembicara: generator voice_id, validasi, CLI (stdlib saja)
├── audio_utils.py           # trim, crossfade, loudnorm 2-pass, encode MP3 (ffmpeg)
├── client_local.py          # client Windows (stdlib saja): /run + polling atau /runsync -> .mp3
├── .env.example             # contoh konfigurasi client (+ referensi env worker)
├── test_input.json          # input uji lokal RunPod (`python handler.py`)
├── lexicon.example.json     # contoh leksikon pelafalan (salin ke /runpod-volume/lexicon.json)
├── examples/
│   ├── naskah_contoh.txt    # contoh naskah bertag ±1,3 menit
│   └── segments_contoh.json # contoh input segmen terstruktur
├── voices/                  # template transkrip + panduan rekaman (rekaman .wav TIDAK di repo)
│   ├── README.md
│   ├── catalog.example.json # contoh katalog pembicara (voice_id dari generator)
│   ├── default.txt  santai.txt  semangat.txt  serius.txt  pelan.txt   # set keuangan
│   └── topik/codivox/  topik/menggebu/   # set per topik, nama file sama (5 gaya)
└── tests/                   # unit test (parser, audio, engine palsu, handler, client)
```

## 4. Prasyarat

- Akun **RunPod** dengan saldo (minimal beberapa dolar sudah cukup untuk berbulan-bulan pemakaian ringan).
- Akun **Docker Hub** (atau GHCR) untuk menyimpan image.
- **Docker Desktop** di Windows dengan integrasi WSL2 aktif (Settings → Resources → WSL Integration →
  centang distro Ubuntu Anda). Build bisa dijalankan dari terminal WSL.
- **Python 3.10+** di Windows untuk client (`winget install Python.Python.3.12`). Client tidak butuh
  `pip install` apa pun.
- **ffmpeg** di Windows (opsional, untuk mengonversi rekaman suara): `winget install Gyan.FFmpeg`.

## 5. Langkah 1 — Rekam suara referensi

Ikuti **[voices/README.md](voices/README.md)**. Ringkasnya:

1. Rekam 5 klip pendek (±7–8 detik; batas aman 5–15 detik) dengan membacakan teks template di `voices/*.txt`
   sesuai gayanya: `default`, `santai`, `semangat`, `serius`, `pelan`. **`default` wajib ada.**
2. Konversi ke WAV mono 48 kHz 16-bit dengan ffmpeg.
3. Siapkan folder lokal, misalnya `D:\vo\voices-final\` berisi `default.wav` + `default.txt`,
   `santai.wav` + `santai.txt`, dan seterusnya. Isi `.txt` harus persis sama dengan ucapan di `.wav`.

## 6. Langkah 2 — Build & push Docker image

Dari terminal **WSL** (Ubuntu), di folder proyek:

```bash
cd ~/runpod/marclabs
docker login
docker build --platform linux/amd64 -t USERNAME_DOCKERHUB/marclabs-tts:v1.0.0 .
docker push USERNAME_DOCKERHUB/marclabs-tts:v1.0.0
```

Catatan:
- `--platform linux/amd64` **wajib** (RunPod hanya menjalankan amd64).
- Pakai tag versi (`v1.0.0`, `v1.0.1`, ...), **jangan `:latest`**. Worker bisa memakai image lama yang
  ter-cache, dan tag versi memudahkan rollback.
- Image berbasis `pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime` (±4,4 GB terkompresi), ditambah ffmpeg
  statis dan dependensi ramping. Bobot model **tidak** dimasukkan ke image.
- Saat build, Dockerfile memverifikasi semua import inferensi, keberadaan encoder `libmp3lame`, dan `gcc`
  (untuk torch.compile). Bila ada yang hilang, build gagal di sini, bukan di RunPod.

## 7. Langkah 3 — Buat Network Volume 15 GB

1. RunPod Console → **Storage** → **New Network Volume**.
2. Pilih **data center** yang:
   - punya GPU serverless kelas **16 GB** (RTX A4000 / A4500 / RTX 4000 Ada / RTX 2000 Ada), dan
   - (disarankan) mendukung **S3-compatible API** untuk upload: `EU-CZ-1`, `EU-RO-1`, `EUR-IS-1`,
     `EUR-NO-1`, `US-CA-2`, `US-GA-2`, `US-IL-1`, `US-KS-2`, `US-MD-1`, `US-MO-1`, `US-MO-2`, `US-NC-1`,
     `US-NC-2`, `US-NE-1`, `US-WA-1`.
3. Nama: `marclabs-tts`, ukuran **15 GB** → Create. Catat **Volume ID**-nya.

Biaya: $0,07/GB/bulan → 15 GB ≈ **$1,05/bulan** (ditagih walau tidak dipakai). Volume bisa diperbesar,
tetapi tidak bisa diperkecil. Isi: model ±4,96 GB + cache torch.compile + suara (beberapa MB).

> Endpoint yang memakai network volume hanya akan berjalan di data center volume tersebut. Pilih DC yang
> stok GPU 16 GB-nya bagus. Cek ketersediaan (opsional, PowerShell):
>
> ```powershell
> Invoke-RestMethod -Uri "https://api.runpod.io/v2/catalog/gpus?include=AVAILABILITY&product=SERVERLESS" `
>   -Headers @{ Authorization = "Bearer $env:RUNPOD_API_KEY" } | ConvertTo-Json -Depth 6
> ```

## 8. Langkah 4 — Upload suara & leksikon ke volume

Struktur target di volume (path di serverless = `/runpod-volume/...`):

```
/runpod-volume/voices/default.wav   /runpod-volume/voices/default.txt
/runpod-volume/voices/santai.wav    /runpod-volume/voices/santai.txt   ... dst.
/runpod-volume/lexicon.json         (opsional)
```

### Opsi A — AWS CLI via S3 API (paling praktis dari Windows)

1. Console → **Credentials → tab S3 API Keys → Create an S3 API key**. Simpan *access key* (`user_...`) dan
   *secret* (`rps_...`); secret hanya tampil sekali. Key ini terpisah dari RunPod API key.
2. Install AWS CLI: `winget install Amazon.AWSCLI`.
3. Upload (ganti `VOLUME_ID` dan DC, contoh `EU-RO-1`; endpoint memakai huruf kecil):

```powershell
$env:AWS_ACCESS_KEY_ID = "user_XXXXXXXX"
$env:AWS_SECRET_ACCESS_KEY = "rps_XXXXXXXX"
$S3 = "https://s3api-eu-ro-1.runpod.io/"

aws s3 cp D:\vo\voices-final\ s3://VOLUME_ID/voices/ --recursive --region EU-RO-1 --endpoint-url $S3
aws s3 cp .\lexicon.example.json s3://VOLUME_ID/lexicon.json --region EU-RO-1 --endpoint-url $S3
aws s3 ls s3://VOLUME_ID/voices/ --region EU-RO-1 --endpoint-url $S3
```

Bucket = Volume ID, key = path di dalam volume (`s3://VOLUME_ID/voices/default.wav` =
`/runpod-volume/voices/default.wav`).

### Opsi B — runpodctl (v3.1.0 ke atas)

```powershell
$env:RUNPOD_S3_ACCESS_KEY = "user_XXXXXXXX"
$env:RUNPOD_S3_SECRET_KEY = "rps_XXXXXXXX"
runpodctl network-volume upload VOLUME_ID D:\vo\voices-final voices/
```

### Opsi C — Pod CPU sementara

Deploy Pod CPU termurah (Secure Cloud) dengan network volume di-attach (di Pod volume ter-mount di
`/workspace`, bukan `/runpod-volume`). Upload lewat JupyterLab atau `runpodctl send <folder>` (lokal) →
`runpodctl receive <kode>` (di Pod), pindahkan ke `/workspace/voices/`, lalu **terminate** Pod.

> Suara bisa ditambah/diganti kapan saja tanpa build ulang: worker memindai ulang folder suara setiap job.

## 9. Langkah 5 — Buat Serverless Endpoint (setelan paling hemat)

Console → **Serverless → New Endpoint → Import from Docker Registry**, image
`docker.io/USERNAME_DOCKERHUB/marclabs-tts:v1.0.0` (image privat? tambahkan kredensial di
Credentials → Container Registry Auth). Tipe endpoint: **Queue**.

| Setelan | Nilai | Alasan |
|---|---|---|
| GPU | **16 GB** (A4000/A4500/RTX 4000/RTX 2000), opsional prioritas ke-2: 24 GB | 16 GB = tier termurah, $0,00016/detik (±$0,58/jam). 24 GB (±$0,00019–0,00021/detik) hanya sebagai cadangan ketersediaan |
| Active (min) workers | **0** | Worker aktif ditagih terus walau menganggur |
| Max workers | **1** | Batas biaya; job antre dan dikerjakan berurutan oleh 1 worker hangat |
| GPUs per worker | 1 | |
| Idle timeout | **3 detik** | Worker mati 3 detik setelah antrean kosong (default konsol 5 detik) |
| FlashBoot | **Enabled** | Gratis; menyimpan state worker supaya start berikutnya jauh lebih cepat bila belum di-evict |
| Execution timeout | 600 detik (naikkan ke 1200–1800 untuk naskah > 10 menit) | Pengaman biaya bila ada job macet |
| CUDA version | **12.8 dan yang lebih baru** | Image memakai CUDA 12.8 (driver ≥ 570) |
| Network volume | `marclabs-tts` (15 GB) | Model, cache, suara |
| Container disk | 20 GB | Ruang sementara worker (nilai default template `runpodctl`; fitness check RunPod butuh ≥ 10% ruang kosong) |

Environment variables (Edit Endpoint → Environment Variables), semuanya **opsional**:

| Variable | Default | Keterangan |
|---|---|---|
| `RUNPOD_INIT_TIMEOUT` | 420 | Disarankan **900** untuk deploy pertama (unduh model ±5 GB + kompilasi) |
| `VOXCPM_OPTIMIZE` | `1` | `1` = torch.compile (jauh lebih cepat untuk naskah > ±1–2 menit), `0` = eager (cold start lebih singkat) |
| `VOXCPM_DTYPE` | `auto` | `auto` = bfloat16 bila GPU mendukung (semua GPU 16 GB di atas mendukung) |
| `VOXCPM_CLONE_MODE` | `ref_continuation` | `ref_continuation` (paling mirip), `continuation`, `reference` |
| `VOXCPM_CFG` / `VOXCPM_TIMESTEPS` | `2.0` / `10` | CFG 1.0–3.0; timesteps 4–30 (lebih kecil = lebih cepat) |
| `MODEL_ID` / `MODEL_REVISION` | `openbmb/VoxCPM2` / `7936080b41163874f38610f46f438e2c0757f9fd` | Pin commit Hugging Face (reproducible) |
| `MAX_CHARS_PER_CHUNK` | `200` | Panjang potongan teks per inferensi |
| `MAX_SCRIPT_CHARS` | `20000` | Batas panjang naskah per job |
| `MAX_OUTPUT_MB` | `9.5` | Batas ukuran output default (client mengirim 9.5 untuk `/run`, 19 untuk `/runsync`) |
| `MP3_BITRATE` / `TARGET_LUFS` / `CROSSFADE_MS` | `128k` / `-16` / `30` | Default audio (`TARGET_LUFS=off` = normalisasi peak saja). Nilai yang dikirim client (`.env` / opsi CLI) selalu didahulukan |
| `QUALITY_RETRIES` | `1` | Ulangi chunk otomatis bila durasinya tidak wajar |
| `COMPILE_CACHE_ON_VOLUME` | `1` | Simpan cache torch.compile di volume (mempercepat cold start berikutnya) |
| `LOG_LEVEL` / `RUNPOD_LOG_LEVEL` | `INFO` | `RUNPOD_LOG_LEVEL` hanya menerima `DEBUG`/`INFO`/`WARN`/`ERROR` (`WARNING` otomatis diubah ke `WARN`). Jangan pakai `DEBUG`: base64 audio akan ikut tercatat di log |

Biarkan **Max workers = 1**. Catatan: RunPod menurunkan max workers endpoint yang tidak menerima request
selama 3 hari menjadi 2, dan setelah 7 hari menjadi **0**. Bila job terus `IN_QUEUE` setelah lama tidak
dipakai, set Max workers kembali ke 1.

## 10. Langkah 6 — Siapkan client di Windows

```powershell
cd \\wsl.localhost\Ubuntu-26.04\home\socialcrab\runpod\marclabs   # atau salin folder proyek ke Windows
Copy-Item .env.example .env
notepad .env        # isi RUNPOD_API_KEY dan RUNPOD_ENDPOINT_ID
```

Pemanasan pertama (sekali saja; worker mengunduh model ±4,96 GB ke volume, bisa memakan beberapa menit):

```powershell
python client_local.py --action warmup
python client_local.py --action list_voices     # pastikan default, santai, semangat, serius, pelan terbaca
python client_local.py --endpoint-health        # status antrean & worker
```

## 11. Langkah 7 — Generate voice-over

```powershell
# Cek tag & normalisasi secara lokal dulu (gratis, tanpa GPU)
python client_local.py examples\naskah_contoh.txt --preview --lexicon lexicon.example.json

# 1 video -> examples\naskah_contoh.mp3
python client_local.py examples\naskah_contoh.txt

# Batch beberapa video: semua dikirim sekaligus ke antrean -> 1 worker hangat, 1 cold start
python client_local.py ep01.txt ep02.txt ep03.txt --out-dir hasil

# Segmen terstruktur (JSON) + simpan metadata timeline (examples\segments_contoh.meta.json)
python client_local.py examples\segments_contoh.json --save-meta

# Mode sinkron (menunggu langsung, batas payload 20 MB; hasil hanya disimpan 1 menit di RunPod)
python client_local.py naskah.txt --mode runsync
```

Opsi client yang sering dipakai:

| Opsi | Fungsi |
|---|---|
| `-o hasil.mp3` | Path output (1 file input) |
| `--out-dir DIR` | Folder output (default: folder naskah / env `TTS_OUTPUT_DIR`) |
| `--emotion santai` | Emosi awal bila naskah tidak diawali tag |
| `--bitrate 128k` | 48k / 64k / 96k / 128k / 160k / 192k |
| `--lufs -16` / `--lufs off` | Target loudness |
| `--crossfade-ms 30` | Crossfade antar potongan (disarankan 20–50) |
| `--seed 42` | Hasil bisa diulang (generasi model bersifat acak) |
| `--lexicon file.json` | Leksikon pelafalan tambahan untuk request ini |
| `--inline-voices DIR` | Kirim `<nama>.wav` + `<nama>.txt` langsung di request (uji tanpa volume; maks. 5 MB per suara) |
| `--option KEY=VALUE` | Opsi lanjutan, mis. `--option inference_timesteps=8 --option cfg_value=1.8` |
| `--save-meta` | Simpan timeline segmen & peringatan ke `<nama>.meta.json` |
| `--timeout`, `--poll-interval` | Batas waktu PER JOB sejak mulai diproses (default 1800 s; juga batas antrean tanpa kemajuan) & interval polling (default 3 s) |

Tekan **Ctrl+C** saat menunggu untuk membatalkan job di RunPod: job yang masih antre langsung batal, dan job
yang sedang diproses berhenti di akhir potongan (chunk) yang sedang dikerjakan (biasanya beberapa detik),
jadi GPU tidak terus ditagih. Pengecualian: pada `--mode runsync`, Ctrl+C sebelum respons pertama datang
tidak bisa membatalkan job karena ID-nya belum diketahui. Dua file input yang menghasilkan nama output sama
(mis. `a\ep01.txt` dan `b\ep01.txt` dengan `--out-dir` yang sama) ditolak sebelum dikirim.
Exit code: 0 = semua sukses, 1 = ada yang gagal, 2 = salah pemakaian, 130 = dibatalkan.

## 12. Format naskah

### 12.1 Naskah bertag (output Claude)

```
[semangat] Pernah kepikiran enggak sih kenapa harga server bisa beda jauh? [jeda 1.2s] [serius] Di video ini kita bedah hitungannya satu per satu.
```

| Tag | Arti |
|---|---|
| `[default]` `[santai]` `[semangat]` `[serius]` `[pelan]` | Ganti suara/emosi untuk teks berikutnya (memakai `voices/<nama>.wav`) |
| Alias | `[normal]` `[netral]` → default; `[casual]` `[rileks]` → santai; `[excited]` `[antusias]` `[energik]` → semangat; `[tegas]` `[formal]` → serius; `[slow]` `[lambat]` `[tenang]` → pelan |
| `[emosi: santai]`, `[emosi santai]`, `[gaya: serius]`, `[mood: ...]` | Bentuk lain tag emosi |
| `[/santai]` atau `[/]` | Kembali ke emosi default |
| `[jeda 0.5s]` `[jeda 2s]` `[jeda 1,5 detik]` `[jeda 500ms]` `[jeda]` | Hening sungguhan (tanpa angka = 0,5 s; maksimal 10 s). Juga `[pause 1s]`, `[break 1s]`, `[hening 2s]` |
| `[jeda sebentar]` `[jeda singkat]` `[jeda sedang]` `[jeda panjang]` `[jeda lama]` | 0,5 / 0,5 / 1 / 1,5 / 2 detik |
| Baris kosong (ganti paragraf) | Jeda otomatis 0,6 s |
| Ganti emosi di akhir kalimat tanpa tag jeda | Jeda kalimat otomatis 0,3 s (pakai `[jeda 0s]` bila ingin tanpa jeda) |
| Tag nama suara kustom, mis. `[marah]` | Bila `marah.wav` + `marah.txt` ada di volume |
| `[suara: fandi2]` `[suara: TmWzLcQe]` (nama atau voice_id; alias `voice`, `voice_id`, `pembicara`, `speaker`; wajib `:` atau `=`) | Ganti **pembicara** untuk teks berikutnya (lihat [12.4](#124-katalog-suara-beberapa-pembicara)). Gaya yang aktif tetap berlaku |
| `[/suara]` | Kembali ke pembicara job (`voice_id` atau default katalog) |
| Tag lain (`[B-roll: ...]`, `[musik masuk]`) | Dibuang, dicatat di `warnings` |

Bila jeda diletakkan di tengah kalimat (mis. `Harganya cuma [jeda 1s] 50 ribu!`), potongan sebelum jeda
diberi koma agar intonasinya tetap "menggantung", bukan intonasi akhir kalimat. Ini dideteksi dari kata
setelah jeda (huruf kecil, angka, mata uang, akronim seperti GPU) atau kata penghubung sebelum jeda
(`adalah`, `ke`, `cuma`, `yaitu`, ...).

### 12.2 Segmen terstruktur (JSON)

```json
{
  "output_name": "video-01",
  "segments": [
    {"text": "Halo semuanya!", "emotion": "semangat", "pause_after": 0.5},
    {"text": "Kita mulai dari dasar.", "emotion": "santai", "pause_after": 1.0}
  ]
}
```

`emosi` dan `jeda` diterima sebagai alias. Teks di dalam segmen juga boleh berisi tag. Tiap segmen boleh
memilih pembicara dengan `"speaker"` (alias `"suara"`, `"voice_id"`, `"pembicara"`), mis.
`{"text": "Hai!", "speaker": "TmWzLcQe"}`.

### 12.4 Katalog suara (beberapa pembicara)

Satu volume bisa berisi beberapa pembicara. Daftarnya ada di `/runpod-volume/voices/catalog.json`, satu
subfolder per pembicara berisi gaya-gaya miliknya:

```
/runpod-volume/voices/
├── catalog.json
├── efrizal1/   default.wav + default.txt, santai.*, semangat.*, serius.*, pelan.*
└── fandi2/     default.wav + default.txt (gaya lain opsional)
```

```json
{
  "default": "kPqRzXaB",
  "voices": [
    {"id": "kPqRzXaB", "name": "efrizal1", "label": "Efrizal"},
    {"id": "TmWzLcQe", "name": "fandi2", "label": "Fandi"}
  ]
}
```

- **voice_id dibuat generator**, bukan diketik sendiri: 8 huruf acak campuran besar dan kecil (contoh di
  atas hanya ilustrasi). Kapitalisasi disimpan apa adanya, tetapi pencocokan id dan nama **tidak peduli
  kapitalisasi** (`kpqrzxab` = `kPqRzXaB`), dan generator menjamin id baru tidak bentrok dengan id atau nama
  lain. Kelola katalog dengan [voice_catalog.py](voice_catalog.py) (stdlib, bisa di Windows):

  ```bash
  python voice_catalog.py add voices/catalog.json --name fandi2 --label Fandi   # id dibuat otomatis
  python voice_catalog.py regen-id voices/catalog.json --name efrizal1         # ganti id seorang pembicara (*)
  python voice_catalog.py check voices/catalog.json --voices-dir voices        # validasi seperti worker
  python voice_catalog.py new-id                                               # cetak id baru saja
  ```

  (*) Begitu `catalog.json` hasil `regen-id` di-upload, **id lama langsung tidak berlaku** (job dengan id lama
  gagal `voice_not_found`; job yang memakai nama tetap jalan). Setelah upload `add` maupun `regen-id`, panggil
  `refresh_voices` sekali dari Claude agar server MCP memakai id terbaru.

- `name` (huruf, angka, `-`, `_`; ditampilkan huruf kecil) dan `id` harus unik tanpa peduli kapitalisasi. Worker
  tetap menerima id tulisan tangan (huruf, angka, `-`, `_`), tetapi `check` menandainya "bukan format generator".
  `folder` opsional; default sama dengan `name` persis seperti ditulis (nama folder di volume peka kapitalisasi). `default` = id atau nama pembicara bila `voice_id` tidak diisi
  (kosong = entri pertama).
- Pilih pembicara seluruh job dengan field `"voice_id": "TmWzLcQe"` (atau nama `"fandi2"`), atau ganti di
  tengah naskah dengan `[suara: fandi2]` ... `[/suara]`. Tanpa keduanya dipakai pembicara default.
- Gaya yang belum direkam untuk seorang pembicara memakai `default.wav` **milik pembicara itu**, tidak
  pernah suara orang lain. Pembicara yang tidak ada di katalog membuat job gagal `voice_not_found`.
- Menambah pembicara: rekam minimal `default.wav` + `default.txt` (idealnya kelima gaya), upload ke
  `voices/<nama>/`, unduh `catalog.json`, jalankan `voice_catalog.py add`, lalu upload kembali. Worker membaca
  ulang file itu otomatis; tidak perlu build ulang image. Contoh: [voices/catalog.example.json](voices/catalog.example.json).
- `catalog.json` yang rusak (bukan JSON, tanpa entri valid, `default` tidak cocok) membuat **semua** job TTS
  gagal `voice_catalog_error` sampai diperbaiki, supaya tidak diam-diam memakai suara orang yang salah. Entri
  tunggal yang tidak valid hanya dilewati dengan peringatan. Cek setelah mengubah: `--action list_voices`.
- Tanpa `catalog.json` worker memakai mode lama: satu pembicara dari file datar `voices/<gaya>.wav`, dan
  `voice_id` selain `default` ditolak. File datar itu diabaikan begitu `catalog.json` ada.

Dari client: `python client_local.py naskah.txt --voice-id TmWzLcQe` (atau env `TTS_VOICE_ID`), dan
`python client_local.py --action list_voices --voice-id fandi2` untuk melihat gaya milik satu pembicara.

### 12.3 Normalisasi otomatis (Bahasa Indonesia)

| Input | Diucapkan |
|---|---|
| `Rp15.000` / `Rp 1,5 juta` / `Rp2 M` | lima belas ribu rupiah / satu koma lima juta rupiah / dua miliar rupiah |
| `Rp 5-10 juta` / `Rp99rb/bulan` | lima sampai sepuluh juta rupiah / sembilan puluh sembilan ribu rupiah per bulan |
| `$5` / `$1,299` / `$0.39/jam` | lima dolar / seribu dua ratus sembilan puluh sembilan dolar / nol koma tiga sembilan dolar per jam |
| `50%` / `2,5%` / `5%-10%` | lima puluh persen / dua koma lima persen / lima sampai sepuluh persen |
| `2024` / `1.500.000` / `3,14` | dua ribu dua puluh empat / satu juta lima ratus ribu / tiga koma satu empat |
| `ke-3` / `ke-1` | ketiga / pertama |
| `10:30` / `17/08/1945` / `2025-01-15` | sepuluh lewat tiga puluh menit / tujuh belas Agustus seribu sembilan ratus empat puluh lima / lima belas Januari dua ribu dua puluh lima |
| `19.00-21.00 WIB` / `durasi 1:30:45` | pukul sembilan belas sampai dua puluh satu we i be / durasi satu jam tiga puluh menit empat puluh lima detik |
| `24/7` / `1/2` / `2/3` / `16:9` | dua puluh empat jam sehari, tujuh hari seminggu / setengah / dua per tiga / enam belas banding sembilan |
| `Python 3.12` / `v2.0` / `4K` / `1.2M views` | Python tiga titik dua belas / versi dua titik nol / empat K (konteks video) / satu koma dua juta views |
| `0812-3456-7890` | nol delapan satu dua, tiga empat lima enam, ... |
| `10-20 menit` / `2x` / `10K` | sepuluh sampai dua puluh menit / dua kali / sepuluh ribu |
| `16GB` / `100 km/jam` / `25°C` | enam belas gigabait / seratus kilometer per jam / dua puluh lima derajat Celsius |
| `yg`, `dgn`, `dll.`, `s.d.`, `vs` | yang, dengan, dan lain-lain, sampai dengan, versus |
| `PT`, `BUMN`, `KTP` | pe te, be u em en, ka te pe |
| `(catatan)` | , catatan, (kurung dibuang agar tidak memicu mode voice-design VoxCPM2) |
| emoji, `**markdown**`, `!!!` | dibuang / dirapikan |

Singkatan teknis berbahasa Inggris (GPU, API, AI, ...) **tidak** diubah secara default. Atur pelafalannya
lewat **leksikon**:

- Permanen: upload JSON ke `/runpod-volume/lexicon.json` (lihat `lexicon.example.json`), contoh
  `{"GPU": "ji pi yu", "YouTube": "yutub"}`. Pencocokan per kata utuh, kunci terpanjang didahulukan.
  **Kunci yang mengandung huruf besar dicocokkan persis** (`"API"` hanya mengganti `API`, tidak menyentuh
  kata Indonesia "kereta api"); kunci huruf kecil semua (`"voice over"`) dicocokkan tanpa peduli kapital.
  Spasi di kunci juga cocok tanpa spasi (`"RTX 4090"` juga mengganti `RTX4090`).
- Per request: `"options": {"lexicon": {"RunPod": "ran pod"}}` (menimpa leksikon volume).

## 13. Referensi API

Base URL: `https://api.runpod.ai/v2/<ENDPOINT_ID>`, header `Authorization: Bearer <RUNPOD_API_KEY>`.

| Endpoint | Fungsi |
|---|---|
| `POST /run` | Kirim job async → `{"id", "status": "IN_QUEUE"}`. Hasil disimpan **30 menit**. Batas payload **10 MB** (termasuk output) |
| `GET /status/{id}` | `IN_QUEUE` / `IN_PROGRESS` / `COMPLETED` / `FAILED` / `CANCELLED` / `TIMED_OUT` (+ `output`, `delayTime`, `executionTime`) |
| `POST /runsync?wait=300000` | Tunggu langsung (default 90 s, maks. 570000 ms). Bila belum selesai → status `IN_PROGRESS` + `id`, lanjutkan polling `/status`. Hasil hanya disimpan **1 menit**. Batas **20 MB** |
| `POST /cancel/{id}` | Batalkan job |
| `GET /health` | Jumlah job & worker |

### Request (`input`)

```jsonc
{
  "input": {
    "action": "tts",                    // tts (default) | warmup | list_voices | health
    "script": "[semangat] ... [jeda 1.2s] [serius] ...",   // ATAU "segments": [...]
    "output_name": "video-01",
    "voice_id": "kPqRzXaB",             // opsional: pembicara dari voices/catalog.json (id atau nama)
    "voices_inline": {"santai": {"audio_base64": "...", "text": "transkrip persis"}},   // opsional, pembicara job saja
    "options": {
      "default_emotion": "default", "normalize_text": true, "lexicon": {"GPU": "ji pi yu"},
      "max_chars_per_chunk": 200, "sentence_pause": 0.3, "clause_pause": 0.15, "paragraph_pause": 0.6,
      "crossfade_ms": 30, "cfg_value": 2.0, "inference_timesteps": 10, "clone_mode": "ref_continuation",
      "seed": null, "quality_retries": 1, "trim_silence": true,
      "target_lufs": -16, "true_peak_db": -1.5, "mp3_bitrate": "128k", "output_sample_rate": null,
      "max_output_mb": 9.5, "return_timeline": true
    }
  }
}
```

Opsi yang tidak dikenal ditolak (mencegah salah ketik diam-diam).

### Response sukses (`output`)

```jsonc
{
  "status": "success", "output_name": "video-01", "voice_id": "kPqRzXaB", "voice_name": "efrizal1",
  "audio_base64": "SUQzBAAAAAAA...", "audio_format": "mp3", "mime_type": "audio/mpeg",
  "bitrate": "128k", "sample_rate": 48000, "channels": 1, "duration_sec": 183.42, "size_bytes": 2934567,
  "segments": [{"index": 0, "emotion": "semangat", "voice": "semangat", "speaker": "efrizal1",
                "voice_id": "kPqRzXaB", "text": "...", "start_sec": 0.0, "end_sec": 4.6, "pause_after": 1.2,
                "chunks": 1, "gen_sec": 1.9}],
  "stats": {"segments": 12, "chunks": 31, "characters": 2480, "speech_sec": 170.1, "silence_sec": 13.3,
            "audio_sec": 183.4, "gen_sec": 75.2, "rtf": 0.44, "voices_used": ["default", "santai"],
            "speakers_used": ["efrizal1"]},
  "loudness": {"mode": "loudnorm_2pass", "input_lufs": -19.2, "target_lufs": -16.0, "true_peak_db": -1.5},
  "warnings": ["Tag tidak dikenal diabaikan: [B-roll: grafik]"],
  "timings": {"parse_sec": 0.01, "tts_sec": 76.0, "postprocess_sec": 2.3, "total_sec": 78.5},
  "engine": {"engine": "voxcpm", "model_id": "openbmb/VoxCPM2", "dtype": "bfloat16", "optimize": true,
             "gpu_name": "NVIDIA RTX A4000", "load_sec": 41.2, "peak_vram_mb": 7123.4},
  "worker": {"cold_start": true, "jobs_handled": 1}
}
```

`segments[].start_sec/end_sec` = timestamp tiap segmen di MP3, berguna untuk menyusun timeline editing video.

### Error

Job berstatus `FAILED` dengan `error` berisi pesan berbahasa Indonesia, misalnya
`"Suara referensi 'default' tidak ditemukan di /runpod-volume/voices. Upload default.wav + default.txt ..."`.
Jenis: `invalid_input`, `voice_not_found`, `voice_catalog_error`, `tts_engine_error`,
`audio_processing_error`, `cancelled`, `internal_error`. Untuk error GPU (VRAM habis, error CUDA fatal), worker otomatis di-restart (`refresh_worker`).

### Contoh PowerShell tanpa client

```powershell
$env:RUNPOD_API_KEY = "rpa_..."; $env:RUNPOD_ENDPOINT_ID = "abc123"
$dir = (Get-Location).ProviderPath      # path asli (juga benar bila sedang di folder UNC \\wsl.localhost\...)
$body = '{"input": {"script": "[santai] Halo, ini tes suara.", "output_name": "tes"}}'
# Tulis UTF-8 TANPA BOM (Set-Content -Encoding utf8 di PowerShell 5.1 menambah BOM yang merusak JSON)
[IO.File]::WriteAllText((Join-Path $dir "request.json"), $body)

# Async: kirim lalu cek status (ganti JOB_ID dengan id dari respons /run)
curl.exe -s -X POST "https://api.runpod.ai/v2/$env:RUNPOD_ENDPOINT_ID/run" `
  -H "Authorization: Bearer $env:RUNPOD_API_KEY" -H "Content-Type: application/json" --data-binary "@request.json"
curl.exe -s "https://api.runpod.ai/v2/$env:RUNPOD_ENDPOINT_ID/status/JOB_ID" -H "Authorization: Bearer $env:RUNPOD_API_KEY"

# Sinkron + simpan MP3 (bila belum selesai dalam waktu tunggu, lanjutkan polling /status/<id>)
$r = Invoke-RestMethod -Method Post -Uri "https://api.runpod.ai/v2/$env:RUNPOD_ENDPOINT_ID/runsync?wait=300000" `
  -Headers @{ Authorization = "Bearer $env:RUNPOD_API_KEY" } -ContentType "application/json" -Body $body
if ($r.status -eq "COMPLETED") {
  [IO.File]::WriteAllBytes((Join-Path $dir "tes.mp3"), [Convert]::FromBase64String($r.output.audio_base64))
} else { "Status: $($r.status) - job id: $($r.id)" }
```

## 14. Optimasi biaya

**Cara RunPod menagih:** per detik, dari worker menyala sampai mati = *cold start* (muat model) +
eksekusi job + *idle timeout*. Penarikan (pull) image biasanya terjadi saat worker belum aktif dan tidak
ditagih. Network volume ditagih per bulan.

**Perkiraan** (ukur sendiri; angka bergantung GPU yang didapat dan panjang naskah):

| Komponen | Perkiraan |
|---|---|
| Cold start biasa | ±30–60 s (import + memuat 5 GB dari volume) + warm-up torch.compile (±40–90 s pertama kali, lebih cepat berikutnya berkat cache di volume) |
| Deploy pertama sekali saja | + unduh model ±4,96 GB ke volume |
| Kecepatan generasi (A4000) | RTF ±0,3–0,6 dengan torch.compile; eager ±1,0–1,5 |
| VO 5 menit | ±2–4 menit GPU ≈ **$0,02–0,04** |
| Network volume 15 GB | $1,05 / bulan |

Tips paling berpengaruh:

1. **Satu video = satu request**, dan **batch** beberapa naskah sekaligus
   (`python client_local.py ep1.txt ep2.txt ep3.txt`). Semua masuk antrean, dikerjakan satu worker hangat,
   cold start dibayar sekali.
2. Active workers 0, Max workers 1, Idle timeout 3 s, FlashBoot on.
3. Cek naskah dengan `--preview` sebelum mengirim (gratis).
4. `VOXCPM_OPTIMIZE=1` (default) menguntungkan untuk naskah > ±1–2 menit. Bila Anda hanya membuat klip
   sangat pendek, uji `VOXCPM_OPTIMIZE=0` dan bandingkan `timings` + `engine.load_sec`.
5. Untuk draft, `--option inference_timesteps=6` mempercepat generasi (kualitas sedikit turun).
6. Batalkan job yang salah dengan Ctrl+C (client memanggil `/cancel`; job yang sedang berjalan berhenti di
   akhir chunk yang sedang dikerjakan).
7. Alternatif lanjutan: fitur **cached models** RunPod (model HF di-cache di host, unduhan tidak ditagih,
   tanpa kunci data center). Worker ini otomatis mendeteksi `/runpod-volume/huggingface-cache/hub`, tetapi
   suara referensi tetap butuh volume (atau `voices_inline`).

## 15. Pengujian lokal (tanpa GPU)

Unit test di WSL/Linux. Test parser & client hanya butuh Python; test audio/engine/handler butuh numpy,
soundfile, dan ffmpeg:

```bash
cd ~/runpod/marclabs
python3 -m venv .venv && . .venv/bin/activate
pip install numpy soundfile runpod==2.4.0
sudo apt-get install -y ffmpeg          # atau set FFMPEG_BIN=/path/ke/ffmpeg
python -m unittest discover -s tests -v
```

Uji handler end-to-end dengan **engine palsu** (audio sintetis) dan mode uji lokal SDK RunPod:

```bash
mkdir -p .local-volume/voices && cp /path/rekaman/default.wav voices/default.txt .local-volume/voices/
TTS_ENGINE=fake VOLUME_ROOT=./.local-volume python handler.py \
  --test_input '{"input": {"script": "[semangat] Halo semuanya! [jeda 0.5s] Ini tes.", "output_name": "tes"}}'
```

Uji image sungguhan di PC ber-GPU NVIDIA (≥ 12 GB VRAM, driver ≥ 570):

```bash
docker run --rm --gpus all -v "$PWD/.local-volume:/runpod-volume" USERNAME_DOCKERHUB/marclabs-tts:v1.0.0 \
  python -u /app/handler.py --test_input '{"input": {"script": "[santai] Halo, ini tes suara."}}'
```

## 16. Troubleshooting

| Gejala | Penyebab & solusi |
|---|---|
| Job lama `IN_QUEUE` | GPU 16 GB di DC volume sedang habis → tambahkan 24 GB sebagai prioritas ke-2; atau Max workers turun ke 0 karena endpoint lama tidak dipakai → set lagi ke 1 |
| Request pertama sangat lama / init timeout | Worker sedang mengunduh model ke volume (sekali saja). Set `RUNPOD_INIT_TIMEOUT=900`, jalankan `--action warmup` |
| `Suara referensi 'default' tidak ditemukan` | Upload `default.wav` + `default.txt` ke folder yang disebut di pesan error: `voices/<folder pembicara>/` bila memakai `catalog.json` (S3 key mis. `voices/efrizal1/default.wav`), atau `voices/` tanpa katalog. Cek dengan `--action list_voices` atau `python voice_catalog.py check` |
| `Pembicara '...' tidak ada di katalog suara` | voice_id/nama salah, atau id sudah diganti `regen-id`. Lihat `--action list_voices`; di Claude panggil `refresh_voices` |
| `Suara 'serius' tidak ditemukan, memakai 'default'` | File `serius.wav` belum ada; tambahkan bila perlu |
| `Model gagal dimuat ...` | Lihat log worker di konsol (unduhan HF gagal, volume penuh, dsb.). Worker otomatis di-restart |
| Error CUDA / driver | Pastikan filter **CUDA 12.8+** di endpoint |
| `Error torch.compile ...` | Set env `VOXCPM_OPTIMIZE=0` di endpoint |
| `Naskah terlalu panjang untuk satu payload` | Pecah naskah, atau `--mode runsync` (batas 20 MB). Bitrate otomatis turun sampai 48 kbps sebelum menyerah |
| Pelafalan istilah Inggris/akronim aneh | Tambahkan ke `lexicon.json` di volume atau `--lexicon` |
| Suara kurang mirip | Rekaman referensi lebih bersih (tanpa noise/gema), transkrip persis; `clone_mode` = `ref_continuation`. Bila masih kurang mirip, rekam ulang gaya yang bermasalah lebih panjang (10–15 s) dan samakan `.txt`-nya; tiap gaya memakai rekamannya sendiri |
| Tempo terlalu cepat/lambat | Model meniru tempo rekaman referensi; rekam ulang gaya tersebut dengan tempo yang diinginkan |
| Dengung/artefak di kalimat panjang | Kecilkan `max_chars_per_chunk` (mis. 150) atau `cfg_value` 1,6–1,8 |
| HTTP 401 / 404 | API key salah/tidak punya akses endpoint; Endpoint ID salah atau hasil job sudah kedaluwarsa (30 menit untuk `/run`, 1 menit untuk `/runsync`) |
| `python` tidak dikenal di Windows | Install Python 3.10+, centang "Add to PATH", atau pakai `py client_local.py ...` |
| `... tampaknya UTF-16 tanpa BOM` | Simpan ulang naskah sebagai UTF-8 (Notepad: Save As → Encoding UTF-8). File UTF-16 ber-BOM dari PowerShell (`Get-Clipboard > naskah.txt`) sudah otomatis didukung |
| Setelan `MP3_BITRATE`/`TARGET_LUFS` di endpoint tidak berpengaruh | Client mengirim nilai dari `.env`/opsi CLI dan nilai itu didahulukan. Kosongkan `TTS_MP3_BITRATE` dkk. di `.env` bila ingin memakai setelan endpoint |

## 17. Lisensi & etika

- **VoxCPM2**: kode & bobot Apache-2.0 ("free for commercial use"). Kartu model **melarang** penggunaan
  untuk peniruan identitas, penipuan, atau disinformasi, dan meminta konten AI diberi label.
- Hanya kloning **suara Anda sendiri** (atau dengan izin tertulis pemilik suara).
- Ikuti kebijakan platform: YouTube mewajibkan pengungkapan konten sintetis yang realistis.
- Dependensi lain: PyTorch (BSD), RunPod SDK (MIT), librosa (ISC), ffmpeg statis (GPL, dipakai sebagai
  program terpisah). Jangan commit file `.env` (berisi API key) maupun rekaman suara pribadi.
