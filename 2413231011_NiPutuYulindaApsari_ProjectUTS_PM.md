# LAPORAN TUGAS UTS MACHINE LEARNING
**Klasifikasi Dataset Pima Indians Diabetes Menggunakan Algoritma Naïve Bayes**

---

## IDENTITAS MAHASISWA
* **Nama Mahasiswa:** Ni Putu Yulinda Apsari
* **NIM:** 2413231011
* **Program Studi:** S1 Informatika
* **Fakultas:** Fakultas Sains dan Teknologi
* **Universitas:** Universitas Hindu Negeri I Gusti Bagus Sugriwa Denpasar

---

## BAB I: DEFINISI MASALAH DAN TUJUAN PROYEK

### 1.1 Latar Belakang Masalah
Penyakit diabetes melitus merupakan salah satu tantangan kesehatan global dengan angka prevalensi yang terus meningkat setiap tahunnya. Deteksi dini sangat krusial untuk mencegah komplikasi kronis seperti penyakit kardiovaskular, kerusakan ginjal, dan neuropati. Dalam ranah *Data Science* dan *Machine Learning*, pemanfaatan data historis medis pasien dapat membantu membangun sistem prediktif yang objektif dan cepat. 

Studi kasus dalam proyek ini menggunakan **Pima Indians Diabetes Dataset**, di mana tugas utamanya adalah melakukan klasifikasi biner untuk menentukan apakah seorang pasien berisiko menderita diabetes atau tidak berdasarkan beberapa indikator fisiologis dan klinis. Tantangan utama pada dataset ini adalah adanya nilai `0` (nol) yang tidak realistis pada beberapa kolom atribut medis (seperti *Glucose*, *BloodPressure*, *SkinThickness*, *Insulin*, dan *BMI*), yang merepresentasikan *missing values* dan memerlukan teknik *preprocessing* yang tepat.

### 1.2 Tujuan dan Keluaran yang Diharapkan
* **Tujuan Proyek:** Menerapkan tahapan *data preprocessing*, membangun model klasifikasi menggunakan algoritma *Gaussian Naïve Bayes*, serta mengevaluasi kinerjanya secara komprehensif menggunakan metrik evaluasi standar (*Accuracy, Precision, Recall, F1-Score, dan ROC-AUC*).
* **Keluaran yang Diharapkan:** 
  1. Skrip program Python yang bersih, modular, dan dapat dieksekusi secara otomatis.
  2. Artefak visualisasi berupa grafik distribusi data (`data_distribution.png`), matriks kebingungan (`confusion_matrix.png`), dan kurva ROC (`roc_curve.png`).
  3. Dokumen laporan lengkap berformat Markdown (`.md`) dan PDF (`.pdf`) untuk memenuhi penugasan Ujian Tengah Semester (UTS).

---

## BAB II: DESKRIPSI DAN EKSPLORASI AWAL DATASET

### 2.1 Sumber dan Izin Dataset
Dataset yang digunakan bersumber dari *National Institute of Diabetes and Digestive and Kidney Diseases* (umumnya dikenal sebagai **Pima Indians Diabetes Dataset**). Dataset ini bersifat publik dan lazim digunakan sebagai tolok ukur (*benchmark*) untuk evaluasi algoritma klasifikasi medis.

### 2.2 Struktur dan Arti Kolom Dataset
Dataset terdiri dari **768 baris data (sampel)** dan **9 kolom atribut**, dengan perincian sebagai berikut:
1. `Pregnancies`: Jumlah kehamilan yang pernah dialami.
2. `Glucose`: Konsentrasi glukosa plasma 2 jam dalam tes toleransi glukosa oral.
3. `BloodPressure`: Tekanan darah diastolik (mm Hg).
4. `SkinThickness`: Ketebalan lipatan kulit triseps (mm).
5. `Insulin`: Insulin serum 2 jam (mu U/ml).
6. `BMI`: Indeks massa tubuh (berat dalam kg / tinggi dalam $m^2$).
7. `DiabetesPedigreeFunction`: Fungsi silsilah diabetes (skor riwayat genetik keluarga).
8. `Age`: Usia pasien (tahun).
9. `Outcome`: Variabel kelas target (0 = Negatif Diabetes, 1 = Positif Diabetes).

---

## BAB III: IMPLEMENTASI DAN BUKTI PREPROCESSING

### 3.1 Langkah Preprocessing dan Alasan Pemilihan
Secara medis, nilai `0` pada atribut seperti *Glucose*, *BloodPressure*, *SkinThickness*, *Insulin*, dan *BMI* adalah tidak valid dan merepresentasikan data yang hilang (*missing values*). Jika dibiarkan, hal ini dapat mendistorsi parameter probabilitas dalam algoritma *Naïve Bayes*. 
* **Metode Imputasi:** Menggunakan nilai **Median** dari masing-masing kolom.
* **Alasan:** Penggunaan *median* dipilih karena lebih tahan terhadap pengaruh data ekstrem (*outlier*) dibandingkan *mean* (rata-rata), serta menjaga agar total baris data tetap utuh (768 baris tanpa penghapusan sampel).

### 3.2 Bukti Perubahan Sebelum dan Sesudah Preprocessing
Berikut adalah bukti riil hasil eksekusi terminal yang menunjukkan perbedaan kondisi data sebelum dan sesudah imputasi median:

```text
PS C:\Users\LENOVO\Documents\Project_UTS_PM> python naive_bayes_diabetes.py
============================================================
1. BUKTI PREPROCESSING: 5 CONTOH SEBELUM & SESUDAH
============================================================

--- 5 BARIS PERTAMA SEBELUM PREPROCESSING (Ada nilai 0 tersembunyi) ---
   Pregnancies  Glucose  BloodPressure  SkinThickness  Insulin   BMI  DiabetesPedigreeFunction  Age  Outcome
0            6      148             72             35        0  33.6                     0.627   50        1
1            1       85             66             29        0  26.6                     0.351   31        0
2            8      183             64              0        0  23.3                     0.672   32        1
3            1       89             66             23       94  28.1                     0.167   21        0
4            0      137             40             35      168  43.1                     2.288   33        1

[5 rows x 9 columns]

--- 5 BARIS PERTAMA SESUDAH PREPROCESSING (Nilai 0 diimputasi dengan Median) ---
   Pregnancies  Glucose  BloodPressure  SkinThickness  Insulin   BMI  DiabetesPedigreeFunction  Age  Outcome
0            6    148.0           72.0           35.0    125.0  33.6                     0.627   50        1
1            1     85.0           66.0           29.0    125.0  26.6                     0.351   31        0
2            8    183.0           64.0           29.0    125.0  23.3                     0.672   32        1
3            1     89.0           66.0           23.0     94.0  28.1                     0.167   21        0
4            0    137.0           40.0           35.0    168.0  43.1                     2.288   33        1

[5 rows x 9 columns]

Jumlah total baris data: 768 baris (Tidak ada baris yang dihapus, hanya imputasi nilai kosong/0).

Jumlah Data Training: 614 baris
Jumlah Data Testing: 154 baris
## BAB IV: PEMILIHAN ALGORITMA, IMPLEMENTASI, DAN EVALUASI KINERJA

### 4.1 Pemilihan Algoritma & Alasan
Pada proyek UTS ini, algoritma **Gaussian Naïve Bayes** dipilih karena berlandaskan Teorema Bayes dengan asumsi independensi antar fitur yang kuat. Algoritma ini sangat efisien, cepat secara komputasi, dan stabil dalam menangani data medis kontinu serta data berukuran kecil hingga menengah.

### 4.2 Hasil Evaluasi Kinerja Model
Model dilatih menggunakan pembagian data *training* (80% / 614 sampel) dan *testing* (20% / 154 sampel). Berdasarkan hasil pengujian, model memperoleh tingkat akurasi sebesar **75.32%** dan nilai **ROC-AUC sebesar 0.8325**.

Berikut adalah bukti riil hasil eksekusi terminal untuk evaluasi model dan metrik klasifikasi:

```text
============================================================
2. EVALUASI MODEL KLASIFIKASI (NAÏVE BAYES)
============================================================
Akurasi Model : 75.32%
Nilai ROC-AUC : 0.8325

Confusion Matrix:
[[79 20]
 [18 37]]

Classification Report (Precision, Recall, F1-Score):
              precision    recall  f1-score   support

           0       0.81      0.80      0.81        99
           1       0.65      0.67      0.66        55

    accuracy                           0.75       154
   macro avg       0.73      0.74      0.73       154
weighted avg       0.76      0.75      0.75       154

[SUKSES] Seluruh file grafik (`data_distribution.png`, `confusion_matrix.png`, `roc_curve.png`) telah tersimpan di folder proyek Anda!
## BAB V: KESIMPULAN, DAFTAR RUJUKAN, DAN LAMPIRAN

### 5.1 Kesimpulan
Model *Gaussian Naïve Bayes* berhasil diimplementasikan dengan baik pada dataset Pima Indians Diabetes. Melalui penanganan *missing values* menggunakan imputasi *median*, model mampu mempertahankan seluruh jumlah sampel (768 baris) tanpa menghilangkan data penting, serta mencapai tingkat akurasi **75.32%** dan nilai **ROC-AUC sebesar 0.8325**. 

Sebagai rencana keberlanjutan menuju Ujian Akhir Semester (UAS), pengembangan akan difokuskan pada:
1. Membandingkan performa *Gaussian Naïve Bayes* dengan algoritma klasifikasi alternatif seperti *Support Vector Machine (SVM)* atau *Random Forest*.
2. Menerapkan teknik *SMOTE* untuk mengatasi ketidakseimbangan kelas target (*imbalanced dataset*) agar nilai *Recall* pada kelas positif diabetes dapat ditingkatkan.

### 5.2 Daftar Rujukan
1. Pedoman Modul Praktikum *Machine Learning* Program Studi S1 Informatika UHN I Gusti Bagus Sugriwa Denpasar.
2. Scikit-learn Documentation: *Gaussian Naive Bayes & Metrics Evaluation*.
3. Dokumentasi resmi pustaka Pandas, Matplotlib, dan Seaborn untuk pengolahan data dan visualisasi.

### 5.3 Lampiran Kode Python Utama (`naive_bayes_diabetes.py`)
Berikut adalah skrip lengkap program yang digunakan dalam proyek ini:

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns

# 1. LOAD DATASET
column_names = [
    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'
]

df_raw = pd.read_csv('pima-indians-diabetes.csv', header=None, names=column_names)

print("="*60)
print("1. BUKTI PREPROCESSING: 5 CONTOH SEBELUM & SESUDAH")
print("="*60)
print("\n--- 5 BARIS PERTAMA SEBELUM PREPROCESSING (Ada nilai 0 tersembunyi) ---")
print(df_raw.head(5))

# 2. PROSES PREPROCESSING (Mengganti nilai 0 pada kolom medis dengan median)
df = df_raw.copy()
columns_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in columns_with_zeros:
    df[col] = df[col].replace(0, np.nan)
    df[col].fillna(df[col].median(), inplace=True)

print("\n--- 5 BARIS PERTAMA SESUDAH PREPROCESSING (Nilai 0 diimputasi dengan Median) ---")
print(df.head(5))
print(f"\nJumlah total baris data: {df.shape[0]} baris (Tidak ada baris yang dihapus, hanya imputasi nilai kosong/0).")

# Simpan grafik distribusi data
plt.figure(figsize=(10, 8))
df.hist(bins=15, figsize=(10, 8), color='skyblue', edgecolor='black')
plt.suptitle('Distribusi Fitur Dataset Pima Indians Diabetes (Setelah Preprocessing)', fontsize=14)
plt.tight_layout()
plt.savefig('data_distribution.png', dpi=300)
plt.close()

# 3. SPLIT DATA (Fitur dan Target untuk Klasifikasi)
X = df.drop('Outcome', axis=1)
y = df['Outcome']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nJumlah Data Training: {X_train.shape[0]} baris")
print(f"Jumlah Data Testing: {X_test.shape[0]} baris")

# 4. IMPLEMENTASI MODEL NAÏVE BAYES (Klasifikasi)
model = GaussianNB()
model.fit(X_train, y_train)

# 5. EVALUASI MODEL (Sesuai rubrik: Precision, Recall, F1, Confusion Matrix, ROC-AUC)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred)
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

print("\n" + "="*60)
print("2. EVALUASI MODEL KLASIFIKASI (NAÏVE BAYES)")
print("="*60)
print(f"Akurasi Model : {accuracy * 100:.2f}%")
print(f"Nilai ROC-AUC : {roc_auc:.4f}")
print("\nConfusion Matrix:")
print(conf_matrix)
print("\nClassification Report (Precision, Recall, F1-Score):")
print(class_report)

# Simpan Confusion Matrix
plt.figure(figsize=(6, 5))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title(f'Confusion Matrix - Naive Bayes\nAkurasi: {accuracy*100:.2f}%', fontsize=12)
plt.xlabel('Prediksi Model')
plt.ylabel('Data Aktual')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300)
plt.close()

# Simpan ROC Curve
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Guess')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC-AUC Curve', fontsize=12)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=300)
plt.close()

print("\n[SUKSES] Seluruh file grafik (`data_distribution.png`, `confusion_matrix.png`, `roc_curve.png`) telah tersimpan di folder proyek Anda!")