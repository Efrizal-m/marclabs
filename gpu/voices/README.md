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

## 1. Spesifikasi audio

| Item | Nilai |
|---|---|
| Format | WAV PCM 16-bit (atau 24-bit), **mono** |
| Sample rate | 48 kHz (disarankan) atau 24 kHz. Model me-resample referensi ke 16 kHz secara internal |
| Durasi | **5–15 detik** (ideal 8–12 detik). Di bawah 1 detik / di atas 60 detik ditolak |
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

Template di folder ini (±9–12 detik bila dibaca sesuai gayanya):

| File | Gaya |
|---|---|
| `default.txt` | Narasi netral, jelas |
| `santai.txt` | Santai, seperti ngobrol |
| `semangat.txt` | Hook YouTube yang energik |
| `serius.txt` | Tegas, menjelaskan dengan otoritas |
| `pelan.txt` | Tenang, lambat, reflektif |

## 3. Konversi rekaman HP ke format yang benar (ffmpeg)

Rekam di HP (m4a/mp3/wav stereo tidak masalah), lalu konversi + potong + normalisasi ringan.
`-ss` = mulai detik ke berapa, `-t` = durasi yang diambil.

**Windows PowerShell** (install ffmpeg: `winget install Gyan.FFmpeg`, lalu buka terminal baru):

```powershell
ffmpeg -i rekaman-default.m4a -ss 0.3 -t 12 -ac 1 -ar 48000 -sample_fmt s16 `
  -af "highpass=f=70,loudnorm=I=-20:TP=-2:LRA=7" default.wav
```

**Linux / WSL:**

```bash
ffmpeg -i rekaman-default.m4a -ss 0.3 -t 12 -ac 1 -ar 48000 -sample_fmt s16 \
  -af "highpass=f=70,loudnorm=I=-20:TP=-2:LRA=7" default.wav
```

Cek hasilnya (durasi, sample rate, jumlah kanal):

```powershell
ffprobe -v error -show_entries format=duration:stream=sample_rate,channels -of default=nw=1 default.wav
```

Lalu **dengarkan** file hasil konversi: pastikan tidak terpotong di tengah kata, tidak ada noise,
dan ucapannya sama persis dengan isi `.txt`.

## 4. Gaya tambahan (custom)

Tambahkan pasangan file baru, misalnya `marah.wav` + `marah.txt`, lalu pakai tag `[marah]` di naskah.
Nama hanya boleh huruf kecil, angka, `-` dan `_` (maks. 40 karakter). Worker memindai ulang folder
suara secara otomatis setiap job, jadi tidak perlu build ulang image.

## 5. Etika & hukum

- Hanya kloning **suara Anda sendiri**, atau suara orang lain dengan **izin tertulis**.
- Kartu model VoxCPM2 melarang penggunaan untuk peniruan identitas (impersonation), penipuan, atau
  disinformasi, dan meminta konten AI diberi label.
- Platform seperti YouTube mewajibkan pengungkapan (disclosure) untuk konten sintetis yang realistis.
