# Layer MCP marclabs-tts (Claude web ↔ VPS ↔ Runpod)

Server kecil yang menghubungkan **Claude di claude.ai** dengan endpoint GPU **Runpod Serverless**
(`bz6nkxluehwer0`, worker di `gpu/`). Claude cukup memanggil tool MCP. API key Runpod hanya ada di VPS,
dan hasil MP3 disimpan di VPS lalu diberikan sebagai **link unduhan**, bukan base64 berukuran megabyte
(hasil tool di claude.ai dibatasi ±150.000 karakter).

```
 Claude (claude.ai)                      VPS (194.233.77.133)                         Runpod Serverless
 ───────────────────                     ──────────────────────────────────           ─────────────────
 tool MCP  ──HTTPS + token──▶  Caddy :443 ─▶ marclabs-mcp :8787 ──API key──▶  POST /run (+ webhook URL)
                                              │  simpan MP3 di                            │
 link MP3  ◀──https://HOST/files/…────────────┤  /var/lib/marclabs-mcp                    │ worker GPU
                                              ◀──── webhook "job selesai" (HTTPS) ◀───────┘
                                              └── ambil hasil resmi: GET /status (webhook tidak bertanda tangan)
                                                  + polling cadangan bila webhook tak sampai
```

## Isi folder

| Path | Fungsi |
|---|---|
| `marclabs_mcp/server.py` | Server MCP (Streamable HTTP, stateless) + route webhook, unduhan, `/healthz`, cek token |
| `marclabs_mcp/jobs.py` | Validasi naskah & opsi (gratis), kirim job, ambil hasil, simpan MP3, bersihkan file lama |
| `marclabs_mcp/runpod_client.py` | Klien API Runpod (`/run`, `/status`, `/cancel`, `/health`) |
| `marclabs_mcp/store.py` | Status job di SQLite (bertahan saat restart; kolom baru ditambahkan otomatis) |
| `marclabs_mcp/voices.py` | Salinan katalog pembicara worker (`DATA_DIR/voices_catalog.json`) untuk menolak `voice_id` asing gratis |
| `marclabs_mcp/script_parser.py` | Salinan **identik** `gpu/script_parser.py` untuk preview gratis (dijaga oleh tes) |
| `lexicon.json` | Salinan leksikon yang ada di volume (`/runpod-volume/lexicon.json`) untuk preview |
| `Dockerfile`, `docker-compose.yml`, `deploy/docker-deploy.sh` | Deploy Docker di belakang nginx-proxy (bagian 2A) |
| `deploy/install.sh` | Installer VPS tanpa Docker: user, venv, systemd, Caddy (HTTPS otomatis), firewall (bagian 2B) |
| `deploy/upload.sh` | Upload folder ini ke VPS (+ opsi langsung `--docker` atau `--install`) |
| `scripts/smoke_test.py` | Uji server dengan client MCP resmi (gratis, atau `--generate` untuk uji GPU) |
| `tests/` | Tes otomatis dengan Runpod palsu (tanpa biaya) |

## Tool untuk Claude

| Tool | Biaya | Fungsi |
|---|---|---|
| `preview_script` | gratis | Cek tag, normalisasi angka/leksikon, estimasi durasi & biaya, naskah yang akan ditolak |
| `generate_voiceover` | GPU | Kirim 1 naskah → `job_id` (langsung kembali, tidak menunggu audio) |
| `generate_voiceover_batch` | GPU | Kirim banyak naskah sekaligus; semua dicek dulu, cold start dibayar sekali |
| `get_voiceover` | gratis | Status + `download_url`/`play_url` MP3; bisa menunggu sampai 120 detik |
| `list_voiceovers` | gratis | Job terbaru beserta link |
| `cancel_voiceover` | gratis | Batalkan job yang masih antre/berjalan |
| `endpoint_status` | gratis | Antrean & worker di Runpod |
| `list_voices` | gratis | Katalog pembicara (`voice_id`, nama) + gaya yang sudah direkam tiap pembicara |
| `refresh_voices` | GPU kecil | Baca katalog & daftar suara langsung dari volume lalu simpan di server (±$0,012 bila worker mati) |

**Pembicara (`voice_id`).** `preview_script`, `generate_voiceover`, dan `generate_voiceover_batch` (juga per
item) menerima `voice_id`: id atau nama dari katalog suara worker (`voices/catalog.json` di volume, lihat
`gpu/README.md` bagian "Katalog suara"). voice_id dibuat generator di worker: 8 huruf acak besar+kecil, mis.
`kPqRzXaB`; kapitalisasi tidak berpengaruh saat dicocokkan. Kosong = pembicara default katalog, dan
server tidak mengirim `voice_id` ke worker. Dialog dalam satu naskah memakai tag `[suara: fandi2]` ...
`[/suara]`. `voice_id` atau tag pembicara yang tidak ada di katalog ditolak **tanpa** job Runpod.

Server menyimpan salinan katalog di `DATA_DIR/voices_catalog.json`. Sebelum `refresh_voices` pertama, isinya
satu pembicara bernama `DEFAULT_VOICE_NAME` (default `efrizal1`) dengan gaya dari `KNOWN_VOICES`; voice_id-nya
`DEFAULT_VOICE_ID` bila diisi, selain itu nama tadi dipakai sementara. Setelah menambah pembicara atau mengganti
voice_id (`voice_catalog.py regen-id`) di volume, panggil `refresh_voices` sekali; tidak perlu restart. Server
meneruskan `voice_id` persis seperti diketik pemanggil, jadi pemilihan lewat nama tetap jalan walau salinan
katalog di server belum diperbarui. Sebelum `refresh_voices` pertama, server hanya mengenal pembicara default:
`voice_id` miliknya diterima tetapi tidak diteruskan, dan tag `[suara: ...]` ditolak gratis sampai katalog dibaca.

**Batas per job** (sama dengan worker, dicek gratis sebelum GPU dipakai): maksimal 20.000 karakter
**ucapan setelah normalisasi** (angka dieja, leksikon diterapkan; lihat `total_karakter` di preview) dan
audio ±24 menit. Di atas ±7 menit bitrate turun otomatis. Timeout eksekusi diatur per job (10–30 menit).
Opsi `max_output_mb` maksimal 9,5 karena server ini memakai `/run` (batas 10 MB), dan `options.lexicon` maksimal
200 entri per request (leksikon permanen ada di `lexicon.json`).

## 1. Siapkan Runpod API key khusus

Console Runpod → **Credentials** → tab **API Keys** → **Create API Key**:

- **Serverless**: hanya endpoint `bz6nkxluehwer0`, **Read + Write**.
- **REST v2** dan **GraphQL**: tanpa akses.
- Isi tanggal kedaluwarsa bila tersedia. Key hanya tampil sekali.

## 2A. Deploy Docker di belakang nginx-proxy (`ai.efrizal.my.id`)

Port 80/443 VPS `194.233.77.133` sudah dipegang **nginx-proxy + acme-companion** (network `proxy-net`,
pola yang sama dengan `logokithub-server`), jadi di VPS ini server dijalankan sebagai container, bukan
lewat installer Caddy di bagian 2B.

| File | Fungsi |
|---|---|
| `Dockerfile` | Image Python 3.12-slim, user non-root, healthcheck `/healthz` |
| `docker-compose.yml` | Container `marclabs-mcp` di `proxy-net` dengan `VIRTUAL_HOST`/`LETSENCRYPT_HOST` = domain, data di volume `marclabs-mcp_data` |
| `deploy/nginx-proxy-location.conf` | Disalin ke `vhost.d/<domain>_location` nginx-proxy: body 20 MB (webhook), timeout 300 s, tanpa access log |
| `deploy/docker-deploy.sh` | Dijalankan di VPS: siapkan `/etc/marclabs-mcp/env` (token acak), pasang snippet nginx, build & jalankan, cek HTTPS |

Dari folder repo:

```bash
bash handler/deploy/upload.sh root@194.233.77.133 --docker            # domain default ai.efrizal.my.id
DOMAIN=lain.efrizal.my.id bash handler/deploy/upload.sh root@194.233.77.133 --docker
```

Skrip meminta `RUNPOD_API_KEY` sekali (input disembunyikan) lalu menyimpannya di `/etc/marclabs-mcp/env`
(chmod 600, di luar folder kode, jadi upload ulang tidak menghapus rahasia). Upload ulang + jalankan lagi
= update kode. Connector claude.ai: URL `https://ai.efrizal.my.id/mcp`, token dari
`grep MCP_AUTH_TOKEN /etc/marclabs-mcp/env` (lihat bagian 3).

**DNS & Cloudflare.** `ai.efrizal.my.id` harus mengarah ke `194.233.77.133`. Bila record di Cloudflare
**proxied** (awan oranye), sebaiknya ubah ke **DNS only**: Cloudflare memutus request yang lebih dari
100 detik (error 524), padahal `get_voiceover` bisa menunggu sampai 150 s dan batch/`refresh_voices` sampai
180 s. Bila tetap proxied, pakai SSL/TLS mode **Full (strict)** dan jangan aktifkan *Always Use HTTPS*
sebelum sertifikat terbit (acme-companion memakai HTTP-01 di port 80).

| Keperluan | Perintah (di VPS) |
|---|---|
| Log | `docker logs -f marclabs-mcp` |
| Restart | `docker restart marclabs-mcp` |
| Ganti Runpod key / token | edit `/etc/marclabs-mcp/env`, lalu `bash /root/marclabs-handler/deploy/docker-deploy.sh` |
| Smoke test (gratis) | `docker exec marclabs-mcp python scripts/smoke_test.py --url http://127.0.0.1:8787/mcp` |
| Uninstall | `docker compose -f /root/marclabs-handler/docker-compose.yml down -v; rm -rf /etc/marclabs-mcp` lalu hapus `vhost.d/ai.efrizal.my.id_location` di nginx-proxy |

## 2B. Alternatif tanpa Docker: systemd + Caddy (VPS tanpa web server lain)

Syarat VPS: **Ubuntu 24.04+ atau Debian 12+** (disarankan), port 80 & 443 terbuka, dan belum ada web
server lain di port tersebut (lihat bagian nginx di bawah). Ubuntu 22.04 bisa jalan (installer memasang
`python3.11`), tetapi paket itu masih versi pra-rilis 3.11.0rc1 tanpa perbaikan keamanan; lebih baik pakai
python3.11 dari PPA deadsnakes (`PYTHON=python3.11`) atau upgrade OS.

Dari mesin Linux/macOS/WSL (folder repo):

```bash
bash handler/deploy/upload.sh root@194.233.77.133 --install
# dengan domain sendiri / email sertifikat:
DOMAIN=tts.domainanda.com ACME_EMAIL=anda@email.com bash handler/deploy/upload.sh root@194.233.77.133 --install
```

Dari Windows PowerShell (OpenSSH bawaan). Hapus folder lama dulu agar update tidak tertumpuk:

```powershell
ssh root@194.233.77.133 "rm -rf /root/marclabs-handler"
scp -r .\handler root@194.233.77.133:/root/marclabs-handler
ssh -t root@194.233.77.133 "sed -i 's/\r$//' /root/marclabs-handler/deploy/*.sh && bash /root/marclabs-handler/deploy/install.sh"
```

(`sed` membuang akhir baris CRLF bila repo di-checkout di Windows tanpa `.gitattributes`.)

Installer meminta `RUNPOD_API_KEY` (input disembunyikan) dan email sertifikat (opsional), lalu:

1. memasang Python venv + dependensi (versi dipin di `requirements.txt`) ke `/opt/marclabs-mcp`;
2. membuat `/etc/marclabs-mcp/env` (izin 640) dengan `MCP_AUTH_TOKEN` dan `WEBHOOK_SECRET` acak;
3. memasang service systemd `marclabs-mcp` (user `marclabs`, hanya bisa menulis `/var/lib/marclabs-mcp`);
4. memasang/memperbarui **Caddy ≥ 2.11.8** (repo resmi) dengan HTTPS otomatis, membuka 80/443 di ufw.

Caddyfile utama yang masih bawaan paket diganti dengan versi yang dikelola installer (situs tambahan cukup
ditaruh sebagai `/etc/caddy/sites/<nama>.caddy`). Caddyfile yang sudah Anda ubah hanya ditambah satu baris
`import /etc/caddy/sites/*.caddy`, dan situs lain tetap jalan. Cadangan disimpan di `/var/backups/marclabs-mcp/`.
Bila validasi Caddy gagal, semua perubahan Caddy dibatalkan.
Installer aman dijalankan ulang untuk update kode; konfigurasi di `/etc/marclabs-mcp/env` dipertahankan.

**Domain.** claude.ai butuh HTTPS di port 443 dengan sertifikat publik dan **nama host** (bukan IP).
Paling andal: domain/subdomain sendiri dengan A record ke `194.233.77.133` (`DOMAIN=...`).
Tanpa domain, installer memakai `194-233-77-133.sslip.io`. Kekurangannya: sslip.io berbagi satu kuota
Let's Encrypt dengan semua penggunanya (kadang habis) dan pernah mengalami gangguan DNS; isi
`ACME_EMAIL` agar Caddy bisa memakai cadangan ZeroSSL.

**Cek dari VPS** (gratis, lalu opsional uji GPU ±$0,02):

```bash
export MCP_AUTH_TOKEN=$(grep -oP '^MCP_AUTH_TOKEN=\K.*' /etc/marclabs-mcp/env)
/opt/marclabs-mcp/venv/bin/python /opt/marclabs-mcp/scripts/smoke_test.py --url https://194-233-77-133.sslip.io/mcp
/opt/marclabs-mcp/venv/bin/python /opt/marclabs-mcp/scripts/smoke_test.py --url https://194-233-77-133.sslip.io/mcp --generate --out /tmp/tes.mp3
journalctl -u marclabs-mcp -n 30 | grep "via webhook"   # bukti hasil datang lewat webhook Runpod
```

## 3. Hubungkan ke claude.ai

Installer mencetak **link prefill**, misalnya:
`https://claude.ai/customize/connectors?modal=add-custom-connector&connectorName=Marclabs%20TTS&connectorUrl=https%3A%2F%2F194-233-77-133.sslip.io%2Fmcp`

Atau manual. Plan individual: **Customize → Connectors → + Add → Add custom connector** (sebagian akun:
*Add → Custom → Web*). Team/Enterprise: Owner di *Organization settings → Connectors → Add → Custom → Web*.

1. **URL**: `https://194-233-77-133.sslip.io/mcp` (tanpa garis miring di akhir) → *Continue*.
2. **Name**: `Marclabs TTS`.
3. **Autentikasi** (ambil token: `grep MCP_AUTH_TOKEN /etc/marclabs-mcp/env`):
   - Bila ada **Sign-in method → API key**: pilih itu, *Send as* `Authorization: Bearer`, isi token.
   - Bila dialognya berisi *Authentication* (Sign in now / Sign in when needed / No sign in): pilih
     **No sign in**, lalu di **Request headers** (buka *Advanced* bila tersembunyi) tambahkan
     `authorization` = `Bearer <token>`.
   - Bila claude.ai menandai OAuth sebagai *Detected*, ganti ke pilihan di atas (server ini tidak memakai OAuth).
4. Cadangan tanpa header: URL `https://194-233-77-133.sslip.io/mcp/<token>` dengan *No sign-in*.
   Kurang disarankan: token menjadi bagian URL.

Catatan: pengaturan connector tidak bisa diedit setelah dibuat (hapus lalu tambah ulang untuk mengganti
token); plan Free hanya boleh 1 connector kustom; claude.ai bisa meminta persetujuan sebelum tool yang
memakai GPU dijalankan.

## 4. Contoh pemakaian di chat

> Pakai connector Marclabs TTS. Buat naskah voiceover 1 menit tentang cara mencatat pengeluaran harian,
> gaya [semangat] di pembuka, [santai] di isi, [serius] di penutup. Cek dulu dengan preview_script,
> lalu generate dengan nama `ep05` dan berikan link MP3-nya.

Untuk banyak video sekaligus, minta Claude memakai `generate_voiceover_batch`.

Dengan pembicara tertentu atau dialog:

> Generate naskah ini dengan voice_id TmWzLcQe (salin dari list_voices).
>
> Buat dialog: Efrizal membuka, lalu `[suara: fandi2]` Fandi menjawab, lalu `[/suara]` Efrizal menutup.

## Operasional

| Keperluan | Perintah (di VPS) |
|---|---|
| Log | `journalctl -u marclabs-mcp -f` (Caddy: `journalctl -u caddy -f`) |
| Restart | `systemctl restart marclabs-mcp` |
| Ganti Runpod key / token | edit `/etc/marclabs-mcp/env`, lalu `systemctl restart marclabs-mcp` (token baru → tambah ulang connector) |
| Update kode | upload ulang folder ini, jalankan `install.sh` lagi |
| Suara / pembicara baru | upload ke volume (pembicara baru: folder `voices/<nama>/` + entri di `catalog.json`), lalu panggil `refresh_voices` dari Claude; tidak perlu restart |
| Leksikon | edit `handler/lexicon.json` sebelum upload (installer menimpa salinan di `/opt`), atau arahkan `LEXICON_FILE` ke file di luar `/opt`; samakan dengan `/runpod-volume/lexicon.json` |
| Ruang disk | MP3 dihapus otomatis setelah `FILE_RETENTION_DAYS` (default 14 hari) |
| Uninstall | `systemctl disable --now marclabs-mcp; rm -rf /opt/marclabs-mcp /etc/marclabs-mcp /var/lib/marclabs-mcp /etc/systemd/system/marclabs-mcp.service /etc/caddy/sites/marclabs-mcp.caddy; systemctl reload caddy` |

## Keamanan

- `/mcp` butuh token (header atau path); tanpa token → 401 tanpa `WWW-Authenticate` (agar claude.ai tidak
  memaksakan OAuth); semua `/.well-known/*` → 404.
- Webhook Runpod tidak bertanda tangan: server hanya menerima `POST /runpod/webhook/<WEBHOOK_SECRET>`, tidak
  memercayai isinya, dan mengambil hasil resmi lewat `GET /status` dengan key Runpod sendiri.
- Link MP3 memakai token acak 192-bit per file dan kedaluwarsa sesuai `FILE_RETENTION_DAYS`. Siapa pun yang
  memegang link bisa mengunduh file itu, jadi bagikan seperlunya.
- Aplikasi tidak mencatat path request maupun request ke Runpod. Bila Caddyfile utama dikelola installer,
  Caddy menangani error lewat `handle_errors` dan log WARN `reverse_proxy` dimatikan, sehingga URI berisi
  token (`/mcp/<token>`, `/runpod/webhook/<secret>`, `/files/<token>`) tidak masuk journal. Bila Caddyfile
  berisi situs lain, keduanya tidak dipasang (agar log situs lain tetap utuh) dan URI tersebut bisa tercatat
  saat error. Header `Authorization` selalu disensor Caddy, jadi metode header Bearer adalah yang paling aman.
- Opsi dan naskah dicek gratis dengan aturan yang sama dengan worker; `MAX_PENDING_JOBS` dan `MAX_BATCH`
  membatasi job yang bisa diantrekan sekaligus (juga untuk request paralel), dan endpoint Runpod tetap
  `max workers = 1`.
- **Bila token bocor**: ganti `MCP_AUTH_TOKEN` di env, restart, tambah ulang connector, lalu kosongkan antrean
  Runpod (Console → Serverless → endpoint → *Purge queue*, atau `POST /v2/bz6nkxluehwer0/purge-queue`)
  agar job titipan penyusup tidak terus berjalan.
- Opsional: batasi `/mcp` hanya untuk IP keluar Anthropic (cek daftar terbaru di dokumentasi Anthropic; IP
  yang berubah akan memutus connector tanpa pesan jelas). Jangan batasi `/runpod/webhook` dan `/files`:

  ```caddyfile
  @mcp_bukan_anthropic {
  	path /mcp /mcp/*
  	not remote_ip 160.79.104.0/21 153.61.208.0/20
  }
  respond @mcp_bukan_anthropic 403
  ```

## Troubleshooting

| Gejala | Penyebab / solusi |
|---|---|
| Connector gagal ditambahkan | Cek `curl https://HOST/healthz` dari luar; port 443 terbuka; sertifikat valid (`journalctl -u caddy`) |
| Connector minta login / 401 | Token salah atau metode autentikasi OAuth terpilih; tambah ulang connector (lihat bagian 3). Uji token dengan `smoke_test.py` |
| Connector tersambung tetapi tool tidak muncul | Ada laporan terbuka di claude.ai (sejak 2026-11) untuk connector kustom baru; hapus & tambah ulang, catat waktu UTC, laporkan ke github.com/anthropics/claude-ai-mcp |
| Sertifikat sslip.io tidak terbit | Kuota Let's Encrypt bersama habis: isi `ACME_EMAIL` (cadangan ZeroSSL) dan jalankan installer lagi, atau pakai domain sendiri |
| Job lama `IN_QUEUE` | Cold start (1–2 menit) normal. Cek `endpoint_status`; bila worker 0 terus, cek stok GPU di Runpod |
| Status `EXPIRED` | Hasil tidak terambil dalam 30 menit dan webhook tidak sampai. Pastikan `https://HOST` bisa diakses dari internet; kirim ulang naskah |
| `get_voiceover` memberi `error` "disk VPS penuh" | Kosongkan ruang (`df -h`), lalu panggil `get_voiceover` lagi dalam 30 menit |
| `Runpod menolak API key` | Key salah / tidak punya Read + Write ke endpoint; ganti di env lalu restart |
| Port 80/443 dipakai nginx | Lihat bagian di bawah |

**Sudah punya nginx?** Jangan pakai Caddy. Tambahkan server block HTTPS (certbot) berikut, lalu jalankan
installer tanpa Caddy: `SKIP_CADDY=1 DOMAIN=tts.domainanda.com bash deploy/install.sh`.

```nginx
location / {
    proxy_pass http://127.0.0.1:8787;
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    client_max_body_size 20m;
    proxy_read_timeout 180s;
    proxy_buffering off;
}
```

Bila mengaktifkan `ALLOWED_HOSTS`, isinya harus sama persis dengan Host yang diteruskan proxy.

## Pengembangan lokal

```bash
cd handler
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt pytest pytest-asyncio   # Python >= 3.11
.venv/bin/python -m pytest -q          # tes dengan Runpod palsu, tanpa biaya
```

Jalankan lokal (tanpa webhook, hasil diambil lewat polling):

```bash
export RUNPOD_API_KEY=... RUNPOD_ENDPOINT_ID=bz6nkxluehwer0 PUBLIC_BASE_URL=http://127.0.0.1:8787 \
       MCP_AUTH_TOKEN=$(python3 -c 'import secrets;print(secrets.token_urlsafe(32))') DATA_DIR=./data
.venv/bin/python -m marclabs_mcp
```

Bila `gpu/script_parser.py` atau opsi di `gpu/handler.py` berubah, salin ulang parser ke
`handler/marclabs_mcp/script_parser.py` dan perbarui `OPTION_SPECS` di `jobs.py` (tes
`test_vendored_parser_matches_worker` dan `test_option_specs_match_worker` akan gagal sampai sinkron).
