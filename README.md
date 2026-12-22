# Analisis Sentimen Ulasan Aplikasi Maxim (Web App - Streamlit)

Aplikasi web untuk analisis sentimen ulasan aplikasi **Maxim (Google Play Store)** menggunakan:
- **Web Scraping** (`google-play-scraper`) & **Upload CSV Custom**
- **6 Tahap Text Preprocessing** (Case Folding, Cleansing, Tokenizing, Normalisasi Bahasa, Stopword Removal, Stemming Nazief & Adriani / Sastrawi)
- **Pembobotan TF-IDF** (Unigram & Bigram)
- **Multinomial Naïve Bayes Classifier** (Laplace Smoothing `alpha=1.0`, Split 80:20)

## Menjalankan Secara Lokal

1. Pastikan berada di folder `Scraper`:
   ```bash
   cd Scraper
   ```
2. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi web:
   ```bash
   streamlit run app.py
   ```
4. Buka browser ke `http://localhost:8501`.

## Cara Deploy Online Gratis (Streamlit Community Cloud)

1. Buat repository baru di **GitHub** (misal: `sentimen-maxim-web`).
2. Upload seluruh isi folder `Scraper/` ke repository tersebut:
   - `app.py`
   - `1_scraping_maxim.py`
   - `2_preprocessing.py`
   - `3_naive_bayes_model.py`
   - `dataset_maxim_1000.csv`
   - `requirements.txt`
   - `.streamlit/config.toml`
3. Buka [share.streamlit.io](https://share.streamlit.io) dan login menggunakan akun GitHub.
4. Klik **Create app** → **Deploy a public app from GitHub**.
5. Pilih repository yang baru dibuat, branch `main`, dan **Main file path**: `app.py`.
6. Klik **Deploy** — dalam ±2 menit aplikasi akan aktif dengan URL publik `https://<nama-app>.streamlit.app` yang bisa diakses dari mana saja secara online!
