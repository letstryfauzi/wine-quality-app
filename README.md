# Prediksi Kualitas Red Wine (Streamlit)

Aplikasi web untuk memprediksi apakah red wine tergolong **bagus** (skor kualitas ≥ 7) dari 11 hasil uji kimia.
Bagian dari mini project Machine Learning (Bab 14) oleh Muhammad Fauzi Darussalam.

## Isi repo
| Berkas | Fungsi |
|---|---|
| `app.py` | Aplikasi Streamlit (melatih model otomatis dari data saat pertama dijalankan) |
| `fitur.py` | Fungsi feature engineering |
| `requirements.txt` | Daftar library |
| `data/winequality-red.csv` | Dataset Red Wine Quality |

## Menjalankan di komputer
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud (streamlit.io)
1. Upload seluruh isi folder ini ke repo GitHub baru (mis. `wine-quality-app`), pastikan **Public**.
2. Buka [share.streamlit.io](https://share.streamlit.io) dan login dengan akun GitHub.
3. Klik **Create app** (atau **New app**), pilih repo tersebut, branch `main`, dan **Main file path** = `app.py`.
4. Klik **Deploy**. Build pertama memakan waktu beberapa menit; alamat aplikasi berbentuk `https://<nama-app>.streamlit.app`.
