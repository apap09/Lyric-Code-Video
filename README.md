# lyric-code-video

Audio + lirik `.txt` -> video vertikal 1080x1920 dengan lirik "diketik" di code editor, sinkron dengan lagu.
Semua proses jalan di komputermu. Lirik hanya dibaca dari file yang kamu berikan.

## Persiapan (sekali saja)

1. Pasang Python 3.9+ dan FFmpeg (pastikan perintah `ffmpeg` bisa dipanggil dari terminal).
2. Pasang paket:

       pip install -r requirements.txt

   (stable-ts akan mengunduh model Whisper saat pertama dipakai; butuh internet.)

## Cara pakai

Taruh `lagu.mp3` dan `lirik.txt` di folder ini, lalu:

    python lyric_code_video.py --audio lagu.mp3 --lyrics lirik.txt --start 35 --end 83 --out video.mp4

- `--start` / `--end`: potongan lagu dalam detik (35 = 0:35, 83 = 1:23).
- Waktu per kata dideteksi otomatis dari audio, jadi `lirik.txt` boleh berisi lirik seluruh lagu.
  Hanya baris yang jatuh di rentang waktu itu yang masuk video.

Opsi lain:

| Opsi | Fungsi |
|---|---|
| `--model medium` | Alignment lebih akurat (lebih lambat). Default `small`. |
| `--language id` | Bahasa lirik (default `en`). |
| `--title nama` | Nama fungsi di baris pertama editor. |
| `--no-align --lines 1-12` | Tanpa deteksi AI: baris 1-12 dibagi rata sepanjang potongan. Kurang presisi. |

## Catatan

- Lagu dengan musik sangat ramai kadang membuat alignment meleset. Coba `--model medium`.
- Font: Open Sans (lisensi OFL, ada di folder `fonts/`).
- Render CPU: sekitar 0,5 detik per detik video.

## Mode ringan (.lrc) - untuk Alpine Linux / HP

Deteksi otomatis memakai PyTorch, yang umumnya tidak bisa dipasang di Alpine (musl).
Pakai mode `.lrc`: kamu berikan file waktu per baris, tanpa AI.

Format `lagu.lrc` (satu baris = satu timestamp, menit:detik.sepersekian):

    [00:35.20]teks baris pertama
    [00:38.00]teks baris kedua
    [00:41.50]

Baris kosong setelah timestamp = jeda (baris kosong di editor). Jalankan:

    python lyric_code_video.py --audio lagu.mp3 --lrc lagu.lrc --start 35 --end 83 --out video.mp4

Hanya paket `pillow` dan `numpy` yang dibutuhkan (plus ffmpeg).

### Alpine (terminal Acode)

    apk update
    apk add python3 py3-pillow py3-numpy ffmpeg git
    git clone https://github.com/USERNAME/lyric-code-video.git
    cd lyric-code-video
    python3 lyric_code_video.py --audio /sdcard/Download/lagu.mp3 --lrc /sdcard/Download/lagu.lrc \
        --start 35 --end 83 --out /sdcard/Download/video.mp4
