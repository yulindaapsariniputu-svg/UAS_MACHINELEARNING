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

print("\n[SUKSES] Seluruh file grafik (`data_distribution.png`, `confusion_matrix.png`, `roc_curve.png`) telah tersimpan di folder proyek !")