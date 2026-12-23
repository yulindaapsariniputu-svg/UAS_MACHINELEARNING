# Project UAS Pembelajaran Mesin — Klasifikasi Risiko Diabetes

Kelanjutan proyek UTS (Mata Kuliah Pembelajaran Mesin, Semester V, Kelas IF24A/IF24B — UHN I Gusti Bagus Sugriwa Denpasar). Proyek ini mempertahankan model **Gaussian Naïve Bayes** (`GaussianNB`) sebagai baseline UTS dan menambahkan **Gradient Boosting** (`GradientBoostingClassifier`) sebagai pembanding dengan pipeline *anti-leakage*.

## Dataset & Tautan Sumber Data
- **Berkas lokal:** `pima-indians-diabetes.csv` (768 baris, 8 fitur klinis, target biner `Outcome`).
- **Sumber dataset:** Pima Indians Diabetes Database (repositori publik UCI / Kaggle — cantumkan tautan persis dataset yang kamu unduh di sini sebelum *commit*).

## Seed & Konfigurasi Utama
- **Random Seed:** `42` (`np.random.seed(42)`, *stratified split* 80:20, dan `StratifiedKFold(n_splits=5)`).
- **Preprocessing (Anti-Leakage):** Nilai `0` tidak valid secara medis pada `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, dan `BMI` diubah menjadi `NaN`; `SimpleImputer(strategy="median")` di-**fit hanya pada `X_train`**, lalu di-*transform* ke `X_train` dan `X_test`[cite: 1].
- **Tuning & Evaluasi:** *5-fold cross-validation* pada data *train* (`scoring="recall"`), evaluasi pada data *test* (`artifacts/uas_config_metrics.json`).

## Cara Menjalankan
1. Pasang dependensi:
   ```bash
   pip install -r requirements.txt