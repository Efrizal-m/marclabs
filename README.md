# marclabs-tts — TTS Bahasa Indonesia + voice cloning (VoxCPM2), versi GPU & CPU

Text-to-Speech untuk voice-over (VO) konten berbahasa Indonesia dengan **suara Anda sendiri** (zero-shot voice
cloning), memakai **VoxCPM2** (`openbmb/VoxCPM2`, lisensi Apache-2.0, boleh dipakai komersial).

Proyek ini punya **dua versi di dua folder yang berdiri sendiri**. Masing-masing bisa disalin atau di-deploy
tanpa folder lainnya:

| Folder | Berjalan di | Dokumentasi |
|---|---|---|
| [`gpu/`](gpu/) | **RunPod Serverless GPU 16 GB**, bayar per detik hanya saat dipakai | [gpu/README.md](gpu/README.md) |
| [`cpu/`](cpu/) | **VPS Linux tanpa GPU** (mis. 4 vCPU, 8 GB RAM) atau **laptop** lewat WSL2 | [cpu/README.md](cpu/README.md) |

Kedua versi memakai model, format naskah (`[semangat] ... [jeda 1.2s] [serius] ...`), normalisasi teks,
suara referensi, dan leksikon yang sama, dan menghasilkan MP3 yang setara (mono, −16 LUFS).

## Pilih yang mana?

Angka di bawah adalah **perkiraan**. Versi CPU belum diukur di VPS 4 core; ukur sendiri dari RTF
(waktu proses ÷ durasi audio).

| | GPU (`gpu/`) | CPU (`cpu/`) |
|---|---|---|
| VO 1 menit | ±1–3 menit (termasuk cold start) | ±10–20 menit (VPS 4 core) |
| VO 5 menit | ±3–6 menit | ±50–100 menit |
| Biaya | ±$0,02–0,04 per VO 5 menit + Network Volume $1,05/bulan | Sewa VPS (tambahan 0 bila VPS sudah dibayar untuk keperluan lain) |
| Kapasitas | Praktis tidak terbatas | ±15–30 VO × 5 menit per hari bila jalan nonstop |
| Cocok untuk | VO mendesak, volume berapa pun | Antrean tidak mendesak, render semalaman, VPS yang sudah ada |
| Kebutuhan | Akun RunPod + Docker Hub, Docker Desktop | VPS Ubuntu 22.04/24.04, 8 GB RAM + swap 8 GB, ±20 GB disk |
| Client Windows | `gpu/client_local.py` (RunPod API) | `cpu/client_local.py` (lewat SSH tunnel) |

- VPS sudah dibayar, volume kecil, dan tidak keberatan menunggu? **CPU**: biaya tambahannya nol.
- VPS disewa khusus untuk ini? **GPU** biasanya lebih murah untuk volume kecil sampai menengah (mis. 30 VO ×
  5 menit per bulan ±$2–3) dan jauh lebih cepat.
- Keduanya bisa dipakai bersamaan: CPU untuk antrean yang tidak mendesak, GPU untuk yang mendesak.
- VPS hanya 6 GB RAM? Versi CPU punya **mode hemat RAM** (`LOW_MEMORY=1`: bobot LM int8, cache KV lebih kecil;
  swap 8 GB tetap wajib), lihat [cpu/README.md](cpu/README.md) bagian 11.

## Mulai cepat

**1. Rekam suara referensi** (sama untuk kedua versi): 5 klip `default`, `santai`, `semangat`, `serius`,
`pelan` (WAV mono 48 kHz, 8–12 detik, transkrip `.txt` persis). Panduan: [gpu/voices/README.md](gpu/voices/README.md)
atau [cpu/voices/README.md](cpu/voices/README.md).

**2a. Versi GPU (RunPod)**, dari terminal WSL. Build context Docker = folder `gpu/`:

```bash
cd ~/runpod/marclabs/gpu
docker build --platform linux/amd64 -t USERNAME_DOCKERHUB/marclabs-tts:v1.0.0 .
docker push USERNAME_DOCKERHUB/marclabs-tts:v1.0.0
```

Lalu Network Volume, upload suara, endpoint, dan client: [gpu/README.md](gpu/README.md) bagian 6–11.

**2b. Versi CPU di VPS**, dari terminal WSL:

```bash
rsync -av --exclude /data/ --exclude /.venv/ --exclude /.env --exclude __pycache__/ \
  ~/runpod/marclabs/cpu/ USER@IP_VPS:~/marclabs-tts/
ssh USER@IP_VPS
cd ~/marclabs-tts && sudo bash setup_vps.sh --service
```

Lalu upload suara, buka SSH tunnel, dan jalankan client: [cpu/README.md](cpu/README.md) bagian 5–6.

**2c. Versi CPU di laptop (WSL2)**: atur `%UserProfile%\.wslconfig` (`memory=10GB`, `swap=8GB`), lalu
`wsl --shutdown`, kemudian:

```bash
cd ~/runpod/marclabs/cpu
sudo bash setup_vps.sh
cp /mnt/d/vo/voices/* data/voices/     # suara referensi dari langkah 1 (minimal default.wav + default.txt)
.venv/bin/python tts_cli.py --action list_voices
.venv/bin/python tts_cli.py examples/naskah_contoh.txt
```

`tts_cli.py` mengecek suara referensi sebelum memuat model: bila suara yang dibutuhkan naskah (mis. `default`)
belum ada, CLI langsung berhenti dengan pesan `voice_not_found` tanpa mengunduh atau memuat model.
Detail: [cpu/README.md](cpu/README.md) bagian 8.

## Struktur

```
marclabs/
├── README.md         # dokumen ini
├── sync_shared.py    # cek/salin file bersama antara gpu/ dan cpu/
├── .gitignore
├── gpu/              # RunPod Serverless: Dockerfile, handler.py, tts_engine.py, client_local.py, tests/, ...
└── cpu/              # CPU: server.py, tts_cli.py, client_local.py, pipeline.py, tts_engine.py,
                      #      setup_vps.sh, marclabs-tts.service, tests/, ...
```

## File bersama & `sync_shared.py`

File berikut ada di **kedua** folder dan harus **identik byte demi byte**:

| File | Isi |
|---|---|
| `script_parser.py` | Tag emosi/jeda + normalisasi teks Indonesia + pemotongan teks |
| `audio_utils.py` | Trim, crossfade, loudnorm 2-pass, encode MP3 (ffmpeg) |
| `lexicon.example.json` | Contoh leksikon pelafalan |
| `examples/naskah_contoh.txt`, `examples/segments_contoh.json` | Contoh input |
| `voices/default.txt`, `santai.txt`, `semangat.txt`, `serius.txt`, `pelan.txt` | Template transkrip rekaman |
| `tests/test_script_parser.py`, `tests/test_audio_utils.py` | Unit test modul bersama |

Ubah file bersama di **satu** folder, lalu salin ke folder lainnya dan jalankan test di keduanya:

```bash
python sync_shared.py                            # sama dengan --check: bandingkan sha256, exit 1 bila ada yang beda/hilang
python sync_shared.py --copy-from gpu            # salin gpu/ -> cpu/ (hanya file yang berbeda), lalu cek ulang
python sync_shared.py --copy-from cpu            # salin cpu/ -> gpu/
python sync_shared.py --copy-from gpu --dry-run  # tampilkan saja file yang akan disalin
```

Dari Windows bisa juga `python sync_shared.py` di folder `\\wsl.localhost\Ubuntu-26.04\home\socialcrab\runpod\marclabs`.
Script ini hanya memakai standard library Python 3.10+.

File lain **sengaja berbeda** per versi: `tts_engine.py` (GPU vs CPU), `handler.py` (GPU) vs `pipeline.py` +
`server.py` + `tts_cli.py` (CPU), `client_local.py`, `requirements.txt`, `.env.example`, `README.md`,
`voices/README.md`, dan test lainnya.

## Pengujian

Test memakai engine palsu (audio sintetis), jadi tidak butuh GPU maupun model. Butuh numpy, soundfile, dan
ffmpeg (`sudo apt-get install ffmpeg`, atau set `FFMPEG_BIN`); versi GPU juga butuh `runpod==2.4.0`.

```bash
cd ~/runpod/marclabs/gpu && python -m unittest discover -s tests
cd ~/runpod/marclabs/cpu && python -m unittest discover -s tests
cd ~/runpod/marclabs && python3 sync_shared.py
```

## Lisensi & etika

- **VoxCPM2**: kode & bobot Apache-2.0. Kartu model **melarang** penggunaan untuk peniruan identitas,
  penipuan, atau disinformasi, dan meminta konten AI diberi label.
- Hanya kloning **suara Anda sendiri** (atau dengan izin tertulis pemilik suara). YouTube mewajibkan
  pengungkapan konten sintetis yang realistis.
- Jangan commit file `.env` (berisi API key), rekaman suara, maupun folder data (`cpu/data/`); semuanya sudah
  ada di `.gitignore`.
