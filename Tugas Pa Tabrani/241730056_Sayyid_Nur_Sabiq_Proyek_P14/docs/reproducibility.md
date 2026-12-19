# Panduan Teknis Reproduksibilitas Proyek P14

**Sayyid Nur Sabiq — 241730056 — 5 INF B**

Panduan ini merupakan pelengkap [README utama](../README.md). Jalur utama yang praktis adalah mengunggah notebook saja ke Google Colab sesuai README. Dokumen ini menjelaskan alternatif lokal untuk mereproduksi versi referensi dan membangun ulang seluruh berkas proyek. Pemeriksaan output yang sudah tersimpan tidak memerlukan training ulang. Gunakan salinan kerja dari folder Google Drive agar berkas yang dibagikan tidak berubah selama eksperimen.

## Persiapan dan eksekusi

### Langkah 1 — Persiapan lingkungan
Salin folder proyek dari Google Drive ke direktori kerja baru agar hasil lama tidak tercampur. Gunakan Python 3.13.18; simpan `.venv` hanya di komputer lokal dan jangan unggah ke folder Drive. Windows PowerShell:
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```
Linux/macOS:
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```
Di VS Code, pasang ekstensi Python dan Jupyter, buka folder proyek lengkap, lalu pilih Select Kernel → Python Environments → interpreter `.venv` proyek. Gunakan Restart Kernel & Run All. Jika perintah `py` tidak tersedia, gunakan path lengkap interpreter Python 3.13.18, misalnya `& "C:\path\to\python.exe" -m venv .venv` (ganti path dengan lokasi aktual). Runner CLI menggunakan kernel bernama `python3`; pastikan kernelspec tersebut menunjuk ke interpreter yang sesuai sebelum menggunakannya. Jangan menimpa kernel global dosen. Untuk Windows gunakan interpreter `.venv` atau aktifkan environment sebelum menjalankan perintah berikut.

### Langkah 2 — Data dan provenance
Unduh CSV dari URL resmi yang tercantum pada DATA_PROVENANCE_DAN_LISENSI.md. Simpan sebagai `data/raw/Telco-Customer-Churn.csv`. Notebook bisa mencoba unduhan otomatis; apabila jaringan dibatasi, unduh manual. Jangan mengganti dataset dengan versi Kaggle lain tanpa memeriksa checksum. SHA-256 kanonis: `16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91`. Jika checksum berbeda, hentikan proses; periksa nama, sumber, dan perubahan file. Jangan mematikan assertion. Data asli tidak dimodifikasi dan tidak disertakan dalam folder Google Drive yang dibagikan. Setiap pengguna memperoleh data melalui sumber yang didokumentasikan.

Setelah CSV tersedia, jalankan `python scripts/check_environment.py` menggunakan interpreter lingkungan yang dipilih. Pada Windows tanpa aktivasi: `.\.venv\Scripts\python.exe scripts/check_environment.py`. Pemeriksaan ini tidak melakukan training; jika versi atau checksum berbeda, hentikan reproduksi referensi.

### Langkah 3 — Eksekusi dari awal
```bash
python -m src.run_end_to_end
```
Jalankan dari root, bukan folder `src/`. Runner memakai kernel baru, menghasilkan tabel, grafik, model, dokumen, dan menyimpan notebook dengan output. Alternatif buka notebook root di VS Code/Jupyter, pilih interpreter environment aktif, Restart Kernel & Run All. Untuk Google Colab, gunakan prosedur pada bagian berikut; versi runtime dapat berbeda sehingga kesamaan skor perlu diverifikasi. Jangan hanya menjalankan sel tengah. Pelatihan nested CV dapat memerlukan beberapa menit atau lebih bergantung perangkat. Warning MLP dicatat, bukan disembunyikan.

### Google Colab — notebook mandiri (cara utama)

Ikuti empat langkah pada [README](../README.md): ekstrak ZIP, buka Colab, unggah hanya notebook final, lalu Runtime → Run all. Tidak perlu mount Drive atau mengunggah folder proyek. Notebook membuat direktori kerja dan mencoba mengunduh CSV sendiri, memeriksa checksum, serta menulis artefak ke `outputs/`. Sinkronisasi dokumen Word/root hanya dilakukan jika folder proyek lengkap tersedia. Gunakan CPU.

Jika runtime tidak menyediakan pustaka yang diperlukan atau gagal mengunduh dataset, periksa pesan error. Untuk reproduksi versi referensi dan regenerasi seluruh dokumen, gunakan langkah lokal 1–4 di dokumen ini. Colab belum diuji secara independen pada runtime baru; versi berbeda dapat menghasilkan metrik berbeda. Simpan hasil Colab secara terpisah dari ZIP referensi.

### Langkah 4 — Verifikasi tanpa training
```bash
python -m src.verify_artifacts
python -m pytest -q
```
Periksa tabel fold, biaya, cap Top-K, model final, manifest, dan keberadaan dokumen. Untuk membuat kembali dokumen mendalam tanpa training: `python -m src.refresh_documentation` (dari output yang sama). Jangan mengedit tabel hasil secara manual. Run ulang dapat menghasilkan durasi berbeda. Periksa log dan versi untuk mendeteksi perbedaan. Jika package `docx` tidak tersedia, instal `python-docx` sesuai requirements (bukan paket bernama docx).

### Alternatif CLI dan sumber kode

`python -m src.experiment` menjalankan ekspor kode eksperimen dari notebook tanpa menyimpan output notebook. Notebook final adalah sumber kanonik kode eksperimen; jika kode berubah, ekspor ulang dengan `python -m scripts.export_source`. Jangan mengedit kode notebook dan ekspor secara terpisah. Gunakan runner utama apabila ingin menyimpan output notebook.

## Pembagian folder Google Drive

Pertahankan struktur subfolder dan path relatif. Bagikan folder kepada dosen dengan izin baca sesuai kebijakan akses. Jangan unggah CSV mentah, `.venv`, cache, `.env`, token, kata sandi atau kredensial. Gunakan salinan kerja pribadi untuk menulis output. Ketentuan asli Google Classroom meminta ZIP. Untuk membuat arsip sesuai format dosen, jalankan `python -m scripts.package_submission` setelah verifikasi. Penyampaian melalui tautan folder sebagai pengganti memerlukan persetujuan dosen.

## Troubleshooting
- `FileNotFoundError`: pastikan root dan path CSV benar; unduh manual dari sumber yang sama.
- `Checksum tidak sesuai`: jangan lanjutkan; data berbeda atau format sumber berubah. Periksa sumber.
- `ModuleNotFoundError`: aktifkan interpreter yang benar dan instal requirements; jalankan pip check.
- `NoSuchKernel`: daftarkan kernel dari environment aktif.
- `ConvergenceWarning`: tercatat pada eksperimen; bukan alasan menghapus hasil. Uji tambahan hanya pada development.
- Metrik berbeda: bandingkan checksum, seed, versi, fold log dan manifest; jangan mencampur run. Jalankan kembali sinkronisasi dan verifikasi.
- Dokumen Word tidak terbaru: jalankan refresh_documentation dari root setelah training. Jangan mengubah CSV untuk menyesuaikan teks. Skrip sinkronisasi memperbarui README akademik dari template docs/readme_template.md dan tabel hasil aktual; gunakan salinan kerja.

## Status verifikasi dan batasan

Eksperimen referensi adalah hasil Colab yang diserahkan mahasiswa, menggunakan dataset dengan checksum valid dan Python 3.13.18. Untuk reproduksi referensi gunakan versi yang dipatok, bandingkan hasil dengan CSV tersimpan, dan jangan mencampur artefak dari run lain. Status eksekusi Run All dan pengujian paket final tercatat dalam docs/verification_report.md. Instalasi bersih, unduhan otomatis, dan prosedur Colab belum diuji secara independen. Historical holdout bukan test independen. Lihat `docs/verification_report.md` pada folder proyek untuk rincian.
