# Sumber data dan lisensi
Dataset IBM Telco Customer Churn, snapshot fiktif historis (7.043 baris, 21 kolom, 19 fitur, target Churn, customerID dikeluarkan). Periode pencatatan fitur relatif terhadap churn tidak diketahui.

- [Repositori IBM](https://github.com/IBM/telco-customer-churn-on-icp4d)
- [CSV sumber](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)
- [Dokumentasi IBM Cognos](https://www.ibm.com/docs/en/cognos-analytics/12.1.x?topic=samples-telco-customer-churn)
- [Kaggle BlastChar](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

Lisensi Apache-2.0 untuk code pattern IBM terkonfirmasi pada README resmi; repositori resmi menyediakan CSV untuk contoh pembelajaran. Tidak ditemukan pernyataan lisensi khusus CSV yang terpisah dalam sumber yang diperiksa. Data mentah tetap tidak didistribusikan. Data mentah dikecualikan dari ZIP. Gunakan sumber resmi dan periksa ketentuan pemakaian. Jangan membagikan ID, data pribadi, atau kredensial.

Unduh CSV ke `data/raw/Telco-Customer-Churn.csv` atau jalankan notebook untuk mengunduh otomatis. SHA-256 kanonis setelah CRLF dinormalisasi menjadi LF: `16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91`. Notebook menolak checksum berbeda sebelum fit. Contoh verifikasi lintas platform: `python -c "import hashlib,pathlib; print(hashlib.sha256(pathlib.Path('data/raw/Telco-Customer-Churn.csv').read_bytes().replace(bytes([13,10]),bytes([10]))).hexdigest())"`. Unduhan otomatis belum diuji secara independen; CSV lokal dengan checksum valid digunakan pada audit.

Tanggal pemeriksaan ulang salinan CSV lokal dan checksum: 12 Desember 2026. Tanggal unduhan awal tidak tercatat; pemeriksaan ini tidak membuktikan izin redistribusi.

## Verifikasi sumber publik — 17 Desember 2026
- README IBM menyediakan dataset CSV untuk code pattern dan menyatakan lisensi Apache 2.0 untuk code pattern: https://github.com/IBM/telco-customer-churn-on-icp4d#license . Dokumen lisensi: https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/LICENSE . Ini bukan konfirmasi lisensi tersendiri untuk CSV.
- Dokumentasi IBM Cognos menjelaskan sampel perusahaan fiktif; versi Cognos berbeda dari CSV 21 kolom, sehingga tidak dipakai sebagai bukti kesamaan skema atau waktu fitur: https://www.ibm.com/docs/en/cognos-analytics/12.1.x?topic=samples-telco-customer-churn .
- Identitas publikasi diperiksa pada laman penerbit: Pedregosa dkk. (2011), https://jmlr.org/papers/v12/pedregosa11a.html ; Grinsztajn dkk. (2022), https://proceedings.neurips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract-Datasets_and_Benchmarks.html ; Sculley dkk. (2015), https://proceedings.neurips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html . Verifikasi ini mencakup identitas bibliografi, bukan telaah seluruh isi artikel.
