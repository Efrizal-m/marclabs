# Panduan Rekaman Suara Referensi

Folder ini berisi **template transkrip**. Rekaman `.wav` milik Anda sendiri **tidak** disimpan di repo
(sudah di-`.gitignore`/`.dockerignore`). Pasangan file final di-upload ke Network Volume:

```
/runpod-volume/voices/
├── default.wav   + default.txt    ← WAJIB (fallback untuk semua gaya)
├── santai.wav    + santai.txt
├── semangat.wav  + semangat.txt
├── serius.wav    + serius.txt
└── pelan.wav     + pelan.txt
```

Nama file = nama tag di naskah (huruf kecil). `[santai]` memakai `santai.wav` + `santai.txt`.
Gaya yang file-nya tidak ada otomatis memakai `default` (dengan peringatan di respons).

**Beberapa pembicara (katalog suara).** Untuk lebih dari satu orang, simpan gaya tiap pembicara di
subfolder sendiri dan daftarkan di `catalog.json` (contoh: [catalog.example.json](catalog.example.json)):

```
/runpod-volume/voices/
├── catalog.json                    {"default": "kPqRzXaB", "voices": [{"id": "kPqRzXaB", "name": "efrizal1"}, ...]}
├── efrizal1/  default.wav + default.txt, santai.*, semangat.*, serius.*, pelan.*
└── fandi2/    default.wav + default.txt   ← minimal default; gaya lain opsional
```

voice_id dibuat generator (8 huruf acak besar+kecil): `python ../voice_catalog.py add catalog.json --name
fandi2 --label Fandi`. Begitu `catalog.json` ada, file datar di `voices/` diabaikan. Gaya yang belum direkam seorang pembicara
memakai `default` milik pembicara itu sendiri. Detail: README utama bagian "Katalog suara".

## 1. Spesifikasi audio

| Item | Nilai |
|---|---|
| Format | WAV PCM 16-bit (atau 24-bit), **mono** |
| Sample rate | 48 kHz (disarankan) atau 24 kHz. Model me-resample referensi ke 16 kHz secara internal |
| Durasi | **±7–8 detik** (template di folder ini). Batas aman 5–15 detik: di luar itu worker memberi peringatan; di bawah 1 detik / di atas 60 detik ditolak |
| Isi | Hanya suara Anda sendiri, satu pembicara |
| Lingkungan | Ruangan sunyi, tanpa musik/kipas/AC bising, tanpa gema (ruangan berisi kain/lemari lebih baik) |
| Level | Tidak clipping; puncak sekitar −3 dBFS |
| Awal & akhir | Sisakan hening ±0,2–0,3 detik |

**Penting:** VoxCPM2 meniru **emosi dan tempo** rekaman. Rekam `pelan.wav` benar-benar pelan dan tenang,
`semangat.wav` dengan energi tinggi, `santai.wav` seperti ngobrol, `serius.wav` tegas dan jelas.
Jarak mulut–mikrofon dibuat konstan (±15–20 cm) di semua rekaman agar warna suara konsisten.

## 2. Transkrip (.txt) harus PERSIS

- Isi `.txt` = kata demi kata yang benar-benar Anda ucapkan di `.wav` (satu baris, UTF-8).
- Tulis angka sebagai kata **persis seperti diucapkan** ("dua ribu dua puluh empat", bukan "2024").
- Tanpa tag `[...]`, tanpa tanda kurung, tanpa emoji.
- Transkrip yang tidak cocok dengan audio bisa menyebabkan artefak di awal/akhir, bahkan generasi yang
  tidak berhenti. Cara termudah: **bacakan teks template di folder ini apa adanya**.
- Bila `.txt` tidak ada, worker tetap jalan dengan mode cloning `reference` (kemiripan sedikit lebih rendah).

Template di folder ini sengaja pendek: dua kalimat, 28–36 suku kata, **±7–8 detik** bila dibaca sesuai
gayanya (rekaman referensi efrizal1 yang sekarang 11–15 detik). Itu masih di dalam rentang yang disarankan
dokumentasi VoxCPM (5–30 detik) dan cukup untuk menangkap warna suara, emosi, dan tempo.
Topiknya keuangan pribadi supaya intonasinya cocok dengan naskah kanal, tanpa angka, singkatan, atau kata
Inggris, sehingga transkripnya bisa dibaca persis seperti tertulis.

| File | Gaya | Kalimat |
|---|---|---|
| `default.txt` | Narasi netral, jelas | Dana darurat itu bukan tabungan biasa. Fungsinya menjaga hidupmu tetap tenang kalau kondisi berubah. |
| `santai.txt` | Santai, seperti ngobrol | Dulu aku juga boros banget. Tapi setelah dicoba, ternyata nabung itu seru kok. |
| `semangat.txt` | Hook YouTube yang energik | Siap-siap, karena hari ini kita bongkar cara nabung paling gampang! Tonton sampai habis, ya! |
| `serius.txt` | Tegas, menjelaskan dengan otoritas | Utang konsumtif adalah jebakan yang sering diremehkan. Lunasi dulu, baru pikirkan investasi. |
| `pelan.txt` | Tenang, lambat, reflektif | Tidak apa-apa kalau hasilnya belum terasa. Tarik napas, lalu lanjutkan perlahan. |

- Pembicara baru minimal merekam `default` (dipakai juga untuk gaya yang belum direkam).
- Bila Anda mengucapkan sebuah kata berbeda dari teks (mis. "menabung" untuk "nabung", "nggak" untuk
  "tidak", atau "abis" untuk "habis"), samakan isi `.txt` dengan ucapan Anda, atau rekam ulang.
- Bila hasil cloning suatu gaya kurang mirip, rekam ulang gaya itu lebih panjang (10–15 detik) dengan
  menambah satu kalimat sejenis, lalu tambahkan kalimat yang sama ke `.txt`-nya. Tiap gaya memakai
  rekamannya sendiri, jadi memperpanjang `default` hanya membantu bagian `default` dan gaya yang belum
  direkam.

### Template per topik

VoxCPM2 meniru nada rekaman, jadi suara yang direkam dengan kalimat sejenis konten tujuannya terdengar paling
pas. Selain set keuangan di atas, ada dua set dengan aturan yang sama (dua kalimat, 28–36 suku kata, ±7–8
detik) di [topik/](topik/). Rekam satu set per pembicara dan daftarkan sebagai pembicara tersendiri di
`catalog.json`, mis. `python ../voice_catalog.py add catalog.json --name efrizal-codivox --label
Efrizal-Codivox`, supaya naskah topik itu bisa memakai voice_id-nya sendiri. Tulis label tanpa spasi dan tanda
kurung: tag pembicara hanya menerima huruf, angka, `-` dan `_`, jadi tag hasil salin label seperti
`[suara: Efrizal (Codivox)]` diabaikan (hanya peringatan) dan bagian itu dibacakan pembicara job.

**`topik/codivox/`**: konten produk codivox.id (jasa pembuatan website, aplikasi, dan toko online). Isinya
mengikuti copy situs, tanpa klaim harga atau angka. "Codivox" sengaja ditulis tanpa ".id" karena normalizer
membaca ".id" sebagai "titik id".

| Gaya | Kalimat |
|---|---|
| `default` | Codivox membuat website, aplikasi, dan toko online. Semuanya dirancang khusus untuk bisnis Anda. |
| `santai` | Masih rekap pesanan satu-satu tiap malam? Mending dibikin otomatis, biar bisa tidur nyenyak. |
| `semangat` | Ayo, jangan tunggu besok lagi! Wujudkan rencana usaha Anda sekarang, bersama Codivox! |
| `serius` | Bukan tim Anda yang harus berubah. Di Codivox, sistemlah yang mengikuti cara kerja Anda. |
| `pelan` | Tenang, Anda cukup bercerita. Kami dengarkan dulu, baru memberi saran yang sesuai. |

**`topik/menggebu/`**: konten penuh semangat menggebu-gebu (motivasi, reel pembakar semangat). Kelima gaya
tetap dalam nada berapi-api: `default` bertenaga tapi terkendali, `santai` seperti teman yang
menyemangati, `semangat` puncaknya (hampir berteriak), `serius` berat dan tegas, `pelan` tenang dan
tertahan sebelum meledak.

| Gaya | Kalimat |
|---|---|
| `default` | Setiap orang hebat pernah jatuh dan ditertawakan. Bedanya, mereka selalu bangkit dan terus berjuang. |
| `santai` | Eh, jangan kelamaan mikir! Mimpi segede itu sayang banget cuma jadi wacana doang. |
| `semangat` | Ayo, hari ini kita hajar habis-habisan! Pantang mundur, pantang pulang sebelum kita menang! |
| `serius` | Tidak ada jalan pintas menuju sukses. Pilih sakitnya disiplin, atau sakitnya penyesalan. |
| `pelan` | Tenang dulu. Rasakan bara itu masih menyala di dadamu, menunggu saatnya berkobar. |

Saat merekam `semangat` yang hampir berteriak, jauhkan HP (±30 cm) atau turunkan volume rekaman supaya
tidak clipping (lihat batas level di bagian 1).

## 3. Konversi rekaman HP ke format yang benar (ffmpeg)

Rekam di HP (m4a/mp3/wav stereo tidak masalah), lalu konversi + potong + normalisasi ringan.
`-ss` = mulai detik ke berapa, `-t` = durasi yang diambil. Dengarkan dulu rekamannya dan catat detik awal
dan akhir ucapan (di HP ucapan biasanya baru mulai ±0,5–1 detik setelah tombol rekam ditekan). Isi
`-ss` = awal ucapan − 0,3 dan `-t` = akhir ucapan + 0,3 − nilai `-ss`, supaya tersisa ±0,3 detik hening di
kedua ujung. Hening ini tidak dipotong otomatis oleh model, jadi jangan sisakan lebih. Contoh di bawah untuk
ucapan dari detik 0,8 sampai 7,6:

**Windows PowerShell** (install ffmpeg: `winget install Gyan.FFmpeg`, lalu buka terminal baru):

```powershell
ffmpeg -i rekaman-default.m4a -ss 0.5 -t 7.4 -ac 1 -ar 48000 -sample_fmt s16 `
  -af "highpass=f=70,loudnorm=I=-20:TP=-2:LRA=7" default.wav
```

**Linux / WSL:**

```bash
ffmpeg -i rekaman-default.m4a -ss 0.5 -t 7.4 -ac 1 -ar 48000 -sample_fmt s16 \
  -af "highpass=f=70,loudnorm=I=-20:TP=-2:LRA=7" default.wav
```

Cek hasilnya (durasi, sample rate, jumlah kanal):

```powershell
ffprobe -v error -show_entries format=duration:stream=sample_rate,channels -of default=nw=1 default.wav
```

Lalu **dengarkan** file hasil konversi: pastikan tidak terpotong di tengah kata, tidak ada noise,
dan ucapannya sama persis dengan isi `.txt`.

## 4. Gaya tambahan (custom)

Tambahkan pasangan file baru, misalnya `marah.wav` + `marah.txt` (di folder pembicara bila memakai
katalog suara), lalu pakai tag `[marah]` di naskah.
Nama hanya boleh huruf kecil, angka, `-` dan `_` (maks. 40 karakter). Worker memindai ulang folder
suara secara otomatis setiap job, jadi tidak perlu build ulang image.

## 5. Etika & hukum

- Hanya kloning **suara Anda sendiri**, atau suara orang lain dengan **izin tertulis**.
- Kartu model VoxCPM2 melarang penggunaan untuk peniruan identitas (impersonation), penipuan, atau
  disinformasi, dan meminta konten AI diberi label.
- Platform seperti YouTube mewajibkan pengungkapan (disclosure) untuk konten sintetis yang realistis.
