# app.py - Prediksi Kualitas Red Wine (Streamlit)
# Aplikasi ini mandiri: model dilatih otomatis dari data/winequality-red.csv saat pertama dijalankan,
# sehingga tidak bergantung pada versi scikit-learn yang dipakai untuk membuat file model.
import os
import joblib
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.svm import SVC
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from fitur import NAMA_FITUR, tambah_fitur

st.set_page_config(page_title="Prediksi Kualitas Red Wine", page_icon="🍷")


@st.cache_data
def muat_data():
    df = pd.read_csv("data/winequality-red.csv").drop_duplicates().reset_index(drop=True)
    df["bagus"] = (df["quality"] >= 7).astype(int)
    return df


@st.cache_resource
def muat_model():
    # Pakai model hasil notebook jika ada dan bisa dimuat; jika tidak, latih ulang (±2 detik)
    if os.path.exists("model_terbaik.pkl"):
        try:
            return joblib.load("model_terbaik.pkl")
        except Exception:
            pass
    df = muat_data()
    X_train, _, y_train, _ = train_test_split(
        df[NAMA_FITUR], df["bagus"], test_size=0.2, stratify=df["bagus"], random_state=42)
    model = Pipeline([("fitur", FunctionTransformer(tambah_fitur)),
                      ("scaler", StandardScaler()),
                      ("smote", SMOTE(random_state=42)),
                      ("model", SVC(C=10, gamma=0.01, probability=True, random_state=42))])
    return model.fit(X_train, y_train)


df = muat_data()
model = muat_model()

st.title("🍷 Prediksi Kualitas Red Wine")
st.write("Masukkan hasil uji laboratorium. Model memperkirakan apakah wine "
         "tergolong **bagus** (skor kualitas ≥ 7) atau **biasa**.")

nilai = {}
kolom = st.columns(2)
for i, nama in enumerate(NAMA_FITUR):
    lo, hi, med = float(df[nama].min()), float(df[nama].max()), float(df[nama].median())
    step = 0.001 if hi < 2 else 0.01 if hi < 20 else 1.0
    with kolom[i % 2]:
        nilai[nama] = st.slider(nama, lo, hi, med, step=step)

if st.button("Prediksi", type="primary"):
    data_baru = pd.DataFrame([nilai], columns=NAMA_FITUR)
    skor = model.predict_proba(data_baru)[0][1]
    if model.predict(data_baru)[0] == 1:
        st.success(f"Berpotensi BAGUS (skor keyakinan model: {skor:.1%})")
    else:
        st.info(f"Tergolong BIASA (skor keyakinan model untuk 'bagus': {skor:.1%})")
    st.caption("Skor ini bukan probabilitas terkalibrasi (model dilatih dengan SMOTE). "
               "Gunakan sebagai alat bantu skrining awal, bukan pengganti uji sensorik.")

with st.expander("Tentang model"):
    st.write("- **Algoritma:** SVM (C=10, gamma=0,01) dalam satu Pipeline: feature engineering → scaling → SMOTE → model.\n"
             "- **Data:** Red Wine Quality, 1.359 sampel setelah 240 duplikat dihapus (13,5% wine bagus).\n"
             "- **Kinerja pada data uji:** F1 0,574 · Recall 0,892 · Precision 0,423 · PR-AUC 0,602.\n"
             "- **Keterbatasan:** data uji kecil (37 wine bagus) dan precision rendah, sehingga hasil hanya untuk skrining awal.")
