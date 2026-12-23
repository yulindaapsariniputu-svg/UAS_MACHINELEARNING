import json
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline

# ==============================================================================
# 0. KONFIGURASI SEED & FOLDER ARTEFAK
# ==============================================================================
SEED = 42
np.random.seed(SEED)
os.makedirs("artifacts", exist_ok=True)

# ==============================================================================
# 1. LOAD DATASET
# ==============================================================================
column_names = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome",
]

df_raw = pd.read_csv("pima-indians-diabetes.csv", header=None, names=column_names)

print("=" * 65)
print("1. BUKTI DATA AWAL & PERSIAPAN ANTI-LEAKAGE")
print("=" * 65)
print("\n--- 5 BARIS PERTAMA DATASET MENTAH ---")
print(df_raw.head(5))

# Ubah nilai 0 tidak valid secara medis menjadi NaN pada kolom klinis tertentu
# (Imputasi median di-fit HANYA setelah split pada X_train)
df_clean = df_raw.copy()
columns_with_zeros = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for col in columns_with_zeros:
    df_clean[col] = df_clean[col].replace(0, np.nan)

X = df_clean.drop("Outcome", axis=1)
y = df_clean["Outcome"]

# ==============================================================================
# 2. SPLIT DATA (80:20 STRATIFIED) & PREPROCESSING (FIT HANYA PADA TRAIN)
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

imputer = SimpleImputer(strategy="median")
X_train_proc = pd.DataFrame(
    imputer.fit_transform(X_train), columns=X.columns, index=X_train.index
)
X_test_proc = pd.DataFrame(
    imputer.transform(X_test), columns=X.columns, index=X_test.index
)

print(f"\nJumlah Total Baris Data : {df_raw.shape[0]} baris")
print(f"Jumlah Data Training    : {X_train.shape[0]} baris")
print(f"Jumlah Data Testing     : {X_test.shape[0]} baris")
print("\n--- 5 BARIS PERTAMA X_TRAIN SESUDAH IMPUTASI MEDIAN (FIT TRAIN ONLY) ---")
print(X_train_proc.head(5))

# Simpan grafik distribusi fitur hasil X_train_proc
plt.figure(figsize=(10, 8))
X_train_proc.hist(bins=15, figsize=(10, 8), color="skyblue", edgecolor="black")
plt.suptitle(
    "Distribusi Fitur Data Latih Setelah Imputasi Median (Anti-Leakage)",
    fontsize=13,
)
plt.tight_layout()
plt.savefig("artifacts/data_distribution_train.png", dpi=300)
plt.close()

# ==============================================================================
# 3. VALIDASI SILANG PADA DATA TRAIN & TRAINING MODEL
# ==============================================================================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# A. Tuning ringan var_smoothing untuk GaussianNB (baseline UTS) via CV di train
best_smoothing = 1e-9
best_nb_cv = -1.0
for smooth in [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]:
    nb_tmp = GaussianNB(var_smoothing=smooth)
    scores = cross_val_score(nb_tmp, X_train_proc, y_train, cv=cv, scoring="recall")
    if scores.mean() > best_nb_cv:
        best_nb_cv = scores.mean()
        best_smoothing = smooth

nb_model = GaussianNB(var_smoothing=best_smoothing)
nb_model.fit(X_train_proc, y_train)

# B. Tuning ringan learning_rate untuk Ensemble Boosting (GradientBoosting) via CV di train
best_lr = 0.1
best_gb_cv = -1.0
for lr in [0.03, 0.05, 0.1, 0.2]:
    gb_tmp = GradientBoostingClassifier(
        n_estimators=100, learning_rate=lr, max_depth=3, random_state=SEED
    )
    scores = cross_val_score(gb_tmp, X_train_proc, y_train, cv=cv, scoring="recall")
    if scores.mean() > best_gb_cv:
        best_gb_cv = scores.mean()
        best_lr = lr

gb_model = GradientBoostingClassifier(
    n_estimators=100, learning_rate=best_lr, max_depth=3, random_state=SEED
)
gb_model.fit(X_train_proc, y_train)

# ==============================================================================
# 4. EVALUASI PADA DATA TEST (BASELINE GAUSSIAN NB VS ENSEMBLE BOOSTING)
# ==============================================================================
models = {
    "GaussianNB_Baseline": nb_model,
    "GradientBoosting_Ensemble": gb_model,
}

summary_results = {}

print("\n" + "=" * 65)
print("2. EVALUASI MODEL PADA DATA TEST")
print("=" * 65)

for name, mdl in models.items():
    y_pred = mdl.predict(X_test_proc)
    y_prob = mdl.predict_proba(X_test_proc)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec1 = precision_score(y_test, y_pred, pos_label=1)
    rec1 = recall_score(y_test, y_pred, pos_label=1)
    f1_1 = f1_score(y_test, y_pred, pos_label=1)
    roc_auc_val = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    summary_results[name] = {
        "accuracy": round(float(acc), 4),
        "precision_pos1": round(float(prec1), 4),
        "recall_pos1": round(float(rec1), 4),
        "f1_pos1": round(float(f1_1), 4),
        "roc_auc": round(float(roc_auc_val), 4),
        "confusion_matrix": cm.tolist(),
    }

    print(f"\n--- {name} ---")
    print(f"Akurasi Model        : {acc * 100:.2f}%")
    print(f"Precision (Kelas 1)  : {prec1:.4f}")
    print(f"Recall (Kelas 1)     : {rec1:.4f}")
    print(f"F1-Score (Kelas 1)   : {f1_1:.4f}")
    print(f"Nilai ROC-AUC        : {roc_auc_val:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print("Classification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    # Simpan grafik Confusion Matrix per model
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(f"Confusion Matrix - {name}\nAkurasi: {acc * 100:.2f}%", fontsize=11)
    plt.xlabel("Prediksi Model")
    plt.ylabel("Data Aktual")
    plt.tight_layout()
    plt.savefig(f"artifacts/confusion_matrix_{name}.png", dpi=300)
    plt.close()

# Simpan grafik perbandingan ROC Curve kedua model
plt.figure(figsize=(6, 5))
for name, mdl in models.items():
    y_prob = mdl.predict_proba(X_test_proc)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_val = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_val:.2f})")

plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random Guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Perbandingan ROC-AUC Curve", fontsize=12)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("artifacts/roc_curve_comparison.png", dpi=300)
plt.close()

# ==============================================================================
# 5. TAMPILKAN 3 CONTOH PREDIKSI (MENGGUNAKAN MODEL ENSEMBLE BOOSTING)
# ==============================================================================
gb_pred = gb_model.predict(X_test_proc)
gb_prob = gb_model.predict_proba(X_test_proc)[:, 1]

examples_df = X_test_proc.copy()
examples_df["Aktual"] = y_test.values
examples_df["Prob_Diabetes"] = np.round(gb_prob, 4)
examples_df["Prediksi"] = gb_pred
examples_df["Status"] = np.where(
    examples_df["Aktual"] == examples_df["Prediksi"], "Benar", "Salah"
)

benar_2 = examples_df[examples_df["Status"] == "Benar"].head(2)
salah_1 = examples_df[examples_df["Status"] == "Salah"].head(1)
three_examples = pd.concat([benar_2, salah_1])

print("\n" + "=" * 65)
print("3. TIGA CONTOH PREDIKSI PADA DATA TEST (ENSEMBLE BOOSTING)")
print("=" * 65)
print(
    three_examples[
        ["Glucose", "BMI", "Age", "Prob_Diabetes", "Prediksi", "Aktual", "Status"]
    ]
)

# ==============================================================================
# 6. SIMPAN PREPROCESSOR, MODEL TERLATIH (PIPELINE) & KONFIGURASI
# ==============================================================================
# Bungkus imputer + model ke Pipeline agar siap dipakai langsung pada data baru
nb_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", GaussianNB(var_smoothing=best_smoothing)),
])
nb_pipeline.fit(X_train, y_train)

gb_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    (
        "model",
        GradientBoostingClassifier(
            n_estimators=100, learning_rate=best_lr, max_depth=3, random_state=SEED
        ),
    ),
])
gb_pipeline.fit(X_train, y_train)

joblib.dump(imputer, "artifacts/median_imputer.joblib")
joblib.dump(nb_pipeline, "artifacts/gaussian_nb_pipeline.joblib")
joblib.dump(gb_pipeline, "artifacts/gradient_boosting_pipeline.joblib")

config_summary = {
    "seed": SEED,
    "train_rows": int(X_train.shape[0]),
    "test_rows": int(X_test.shape[0]),
    "best_nb_var_smoothing": best_smoothing,
    "best_gb_learning_rate": best_lr,
    "models_evaluation": summary_results,
}

with open("artifacts/uas_config_metrics.json", "w", encoding="utf-8") as f:
    json.dump(config_summary, f, indent=2)

print("\n[SUKSES] Pipeline, imputer, metrik, dan grafik tersimpan di folder 'artifacts/'.")