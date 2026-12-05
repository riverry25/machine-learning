# Rekomendasi Threshold Operasional untuk Artikel UAS
**Mahasiswa:** Sayyid Nur Sabiq (NIM: 241730056) | **Kelas:** 5 INF B  
**Model Klasifikasi Utama:** Logistic Regression Pipeline (Terintegrasi & Terkalibrasi)  
**Dataset:** Telco Customer Churn (N = 7.043; Validasi = 1.127; Test Lockbox = 1.409)

---

## 1. Threshold Rekomendasi Terpilih: **0,30**

### Dasar Pemilihan pada Data Validasi (N = 1.127, Prevalensi Churn = 26,53%):
1. **Asimetri Biaya Kesalahan:** Biaya *False Negative* (\$120/akun) 6 kali lebih mahal daripada *False Positive* (\$20/akun). Threshold bawaan `0,50` terlalu konservatif: hanya mencapai Recall **0,5452** (136 pelanggan *churn* terlewat) dengan total biaya kesalahan **\$17.740**.
2. **Kendala Kapasitas Operasional Tim CRM:** Threshold teoretis Bayes tanpa kendala ($t^* = 20 / 140 = 0{,}1429$) menandai >55% pelanggan aktif, melampaui kapasitas tim CRM maksimal **40%** pelanggan per siklus penagihan.
3. **Keseimbangan Optimal di `t = 0,30`:**
   - **Flag Rate:** **36,82%** (415 akun dari 1.127) — masuk di bawah batas kapasitas 40% dengan *margin* aman.
   - **Recall:** **0,7559** (meningkat +21,07 poin persentase dibanding threshold 0,50).
   - **Precision:** **0,5446** | **Specificity:** **0,7717** | **F1-Score:** **0,6331**.
   - **Total Biaya Kesalahan:** Turun dari **\$17.740** menjadi **\$12.540** (hemat **\$5.200** atau **29,31%** pada partisi validasi).

## 2. Verifikasi Final Satu Kali pada Test Lockbox (N = 1.409):
- **ROC-AUC Test:** 0,8420 | **PR-AUC Test:** 0,6348 | **Brier Score Test:** 0,1380
- Pada threshold terkunci **0,30**: Precision = **0,5193**, Recall = **0,7540**, Specificity = **0,7478**, F1 = **0,6150**, Flag Rate = **38,54%**, Biaya Kesalahan = **\$16.260** (dibanding **\$21.980** pada threshold 0,50).
