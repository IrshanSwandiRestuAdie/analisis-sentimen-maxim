import io
import os
import sys
from importlib import import_module

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Pastikan folder Scraper ada di sys.path agar import modul berjalan di lokal maupun Cloud
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

scraper = import_module("1_scraping_maxim")
prep = import_module("2_preprocessing")
nb_mod = import_module("3_naive_bayes_model")

# ==========================================================
# KONFIGURASI HALAMAN & STYLE
# ==========================================================
st.set_page_config(
    page_title="Analisis Sentimen Ulasan Maxim - Naïve Bayes",
    page_icon="🚖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
            padding: 1.4rem 1.8rem;
            border-radius: 12px;
            color: white;
            margin-bottom: 1.2rem;
            box-shadow: 0 4px 12px rgba(30, 58, 138, 0.18);
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.55rem;
            font-weight: 700;
            color: #FFFFFF;
            letter-spacing: 0.2px;
        }
        .main-header p {
            margin: 0.35rem 0 0 0;
            font-size: 0.92rem;
            color: #DBEAFE;
        }
        .pred-box {
            padding: 1rem 1.25rem;
            border-radius: 10px;
            font-size: 1.2rem;
            font-weight: 700;
            margin: 0.8rem 0 1rem 0;
            border-left: 6px solid;
        }
        .pred-positif {
            background-color: #DCFCE7;
            color: #166534;
            border-color: #16A34A;
        }
        .pred-netral {
            background-color: #FEF3C7;
            color: #92400E;
            border-color: #D97706;
        }
        .pred-negatif {
            background-color: #FEE2E2;
            color: #991B1B;
            border-color: #DC2626;
        }
        div[data-testid="stMetric"] {
            background-color: var(--secondary-background-color);
            border: 1px solid rgba(128, 128, 128, 0.25);
            padding: 0.75rem 1rem;
            border-radius: 10px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================================
# FUNGSI BANTU
# ==========================================================
def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Memastikan tipe kolom teks aman (tanpa NaN) untuk preprocessing & pelatihan."""
    df = df.copy()
    if "content" in df.columns:
        df["content"] = df["content"].fillna("").astype(str)
    if "teks_bersih" in df.columns:
        df["teks_bersih"] = df["teks_bersih"].fillna("").astype(str)
    if "sentimen" not in df.columns and "score" in df.columns:
        df["sentimen"] = pd.to_numeric(df["score"], errors="coerce").fillna(3).astype(int).apply(
            scraper.map_rating_to_sentiment
        )
    return df


def build_eval_figure(df: pd.DataFrame, metrics: dict):
    """Membuat grafik Confusion Matrix (3 Kelas) dan Distribusi Sentimen."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=120)

    cm = metrics["confusion_matrix"]
    labels = metrics["labels"]
    ax1.imshow(cm, interpolation="nearest", cmap="Blues")
    ax1.set_title("Confusion Matrix (3 Kelas)", fontsize=11, fontweight="bold")
    ax1.set_xticks(range(len(labels)))
    ax1.set_yticks(range(len(labels)))
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.set_xlabel("Prediksi", fontsize=9)
    ax1.set_ylabel("Aktual", fontsize=9)

    threshold = cm.max() / 2 if cm.size > 0 else 0
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax1.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=10,
                fontweight="bold",
                color="white" if cm[i, j] > threshold else "black",
            )

    counts = df["sentimen"].value_counts().reindex(labels, fill_value=0)
    colors = ["#DC2626", "#D97706", "#16A34A"]
    bars = ax2.bar(counts.index, counts.values, color=colors)
    ax2.set_title("Distribusi Sentimen Ulasan", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Jumlah Ulasan", fontsize=9)
    max_val = max(counts.values) if len(counts.values) > 0 else 1
    ax2.set_ylim(0, max_val * 1.15 + 1)
    for bar in bars:
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + max_val * 0.02,
            str(int(h)),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fig.tight_layout()
    return fig


def figure_to_png_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def format_evaluation_report_text(metrics: dict) -> str:
    cm = metrics["confusion_matrix"]
    labels = metrics["labels"]
    cm_df = pd.DataFrame(
        cm,
        index=[f"Aktual_{l}" for l in labels],
        columns=[f"Pred_{l}" for l in labels],
    )
    return (
        "=== LAPORAN EVALUASI MODEL NAIVE BAYES (TF-IDF) ===\n"
        f"Total Data Valid : {metrics['total_data']}\n"
        f"Data Latih (80%) : {metrics['train_size']}\n"
        f"Data Uji (20%)   : {metrics['test_size']}\n\n"
        f"Accuracy  : {metrics['accuracy'] * 100:.2f}%\n"
        f"Precision : {metrics['precision'] * 100:.2f}%\n"
        f"Recall    : {metrics['recall'] * 100:.2f}%\n"
        f"F1-Score  : {metrics['f1_score'] * 100:.2f}%\n\n"
        "=== CONFUSION MATRIX ===\n"
        f"{cm_df.to_string()}\n\n"
        "=== CLASSIFICATION REPORT ===\n"
        f"{metrics['classification_report']}\n"
    )


# ==========================================================
# INISIALISASI SESSION STATE
# ==========================================================
if "df" not in st.session_state:
    if os.path.exists(scraper.DATASET_PATH):
        try:
            st.session_state["df"] = normalize_dataframe(scraper.load_dataset())
            st.session_state["dataset_source"] = "Dataset bawaan (dataset_maxim_1000.csv)"
        except Exception:
            st.session_state["df"] = None
            st.session_state["dataset_source"] = "-"
    else:
        st.session_state["df"] = None
        st.session_state["dataset_source"] = "-"

if "model" not in st.session_state:
    st.session_state["model"] = nb_mod.MaximSentimentModel()

if "metrics" not in st.session_state:
    st.session_state["metrics"] = None

if "pred_input" not in st.session_state:
    st.session_state["pred_input"] = "Aplikasinya bagus bgt, tarif murah dan drivernya ramah!"


# ==========================================================
# HEADER & SIDEBAR
# ==========================================================
st.markdown(
    """
    <div class="main-header">
        <h1>🚖 ANALISIS SENTIMEN ULASAN APLIKASI MAXIM (GOOGLE PLAY STORE)</h1>
        <p>Metode: Web Scraping &bull; Preprocessing (Nazief &amp; Adriani) &bull; Pembobotan TF-IDF &bull; Naïve Bayes Classifier</p>
    </div>
    """,
    unsafe_allow_html=True,
)

df_current = st.session_state["df"]
has_data = df_current is not None and not df_current.empty
has_prep = has_data and ("teks_bersih" in df_current.columns) and (df_current["teks_bersih"].str.strip() != "").any()
is_trained = st.session_state["model"].is_trained

with st.sidebar:
    st.header("Status Pipeline")
    st.write(f"**1. Dataset:** {'✅ Tersedia' if has_data else '⏳ Belum dimuat'}")
    if has_data:
        st.caption(f"Sumber: {st.session_state.get('dataset_source', '-')} ({len(df_current)} baris)")
    st.write(f"**2. Preprocessing:** {'✅ Siap' if has_prep else '⏳ Belum dijalankan'}")
    st.write(f"**3. Model Naïve Bayes:** {'✅ Terlatih' if is_trained else '⏳ Belum dilatih'}")

    st.divider()
    st.subheader("Tentang Aplikasi")
    st.caption(
        "Aplikasi web analisis sentimen ulasan pengguna aplikasi Maxim di Google Play Store "
        "menggunakan 6 tahap text preprocessing (Stemmer Sastrawi - Nazief & Adriani), "
        "pembobotan TF-IDF (unigram & bigram), dan Multinomial Naïve Bayes (Laplace Smoothing α = 1.0)."
    )


# ==========================================================
# TAB NAVIGASI UTAMA (4 TAB SEPERTI APLIKASI DESKTOP)
# ==========================================================
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Scraping & Dataset",
        "2. Preprocessing (6 Tahap)",
        "3. Klasifikasi & Evaluasi",
        "4. Uji Prediksi Sentimen",
    ]
)

# ==========================================================
# TAB 1: SCRAPING & DATASET (+ UPLOAD CSV CUSTOM & DOWNLOAD)
# ==========================================================
with tab1:
    st.subheader("Pengambilan Data & Manajemen Dataset")

    src_col1, src_col2, src_col3 = st.columns([1.3, 1.0, 1.4], gap="medium")

    with src_col1:
        st.markdown("**A. Scraping Google Play Store**")
        scrape_count = st.number_input(
            "Jumlah Ulasan",
            min_value=50,
            max_value=5000,
            value=1000,
            step=50,
            key="scrape_count_input",
        )
        if st.button("Scraping Google Play Store", type="primary", width="stretch"):
            with st.spinner(f"Sedang mengambil {int(scrape_count)} ulasan Maxim dari Google Play Store..."):
                try:
                    df_new = scraper.scrape_maxim_reviews(count=int(scrape_count))
                    st.session_state["df"] = normalize_dataframe(df_new)
                    st.session_state["dataset_source"] = f"Scraping Google Play Store ({len(df_new)} ulasan)"
                    st.session_state["model"] = nb_mod.MaximSentimentModel()
                    st.session_state["metrics"] = None
                    st.success(f"Berhasil mengambil {len(df_new)} ulasan aplikasi Maxim!")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Gagal melakukan scraping: {exc}")

    with src_col2:
        st.markdown("**B. Dataset Bawaan**")
        st.caption("Muat ulang dataset ulasan Maxim yang sudah tersimpan (`dataset_maxim_1000.csv`).")
        if st.button("Muat Dataset Bawaan", width="stretch"):
            try:
                st.session_state["df"] = normalize_dataframe(scraper.load_dataset())
                st.session_state["dataset_source"] = "Dataset bawaan (dataset_maxim_1000.csv)"
                st.session_state["model"] = nb_mod.MaximSentimentModel()
                st.session_state["metrics"] = None
                st.success(f"Dataset bawaan dimuat: {len(st.session_state['df'])} ulasan.")
                st.rerun()
            except Exception as exc:
                st.error(f"Gagal memuat dataset bawaan: {exc}")

    with src_col3:
        st.markdown("**C. Upload CSV Custom**")
        uploaded_file = st.file_uploader(
            "Unggah file CSV ulasan sendiri",
            type=["csv"],
            help="Minimal memiliki kolom teks ulasan (mis. content/ulasan) dan kolom rating (score/rating) atau sentimen.",
            label_visibility="collapsed",
        )
        if uploaded_file is not None:
            try:
                df_up = pd.read_csv(uploaded_file)
                cols_lower = {c.lower(): c for c in df_up.columns}

                default_text_col = next(
                    (cols_lower[k] for k in ["content", "ulasan", "review", "text", "komentar"] if k in cols_lower),
                    df_up.columns[0],
                )
                text_col_choice = st.selectbox(
                    "Pilih kolom teks ulasan",
                    options=list(df_up.columns),
                    index=list(df_up.columns).index(default_text_col),
                )

                label_options = ["(Otomatis dari kolom rating/score)"] + list(df_up.columns)
                default_sent_idx = 0
                if "sentimen" in cols_lower:
                    default_sent_idx = label_options.index(cols_lower["sentimen"])
                elif "sentiment" in cols_lower:
                    default_sent_idx = label_options.index(cols_lower["sentiment"])

                sent_col_choice = st.selectbox(
                    "Pilih kolom sentimen (atau pemetaan rating)",
                    options=label_options,
                    index=default_sent_idx,
                )

                score_col_choice = None
                if sent_col_choice == "(Otomatis dari kolom rating/score)":
                    default_score_col = next(
                        (cols_lower[k] for k in ["score", "rating", "bintang"] if k in cols_lower),
                        df_up.columns[0],
                    )
                    score_col_choice = st.selectbox(
                        "Pilih kolom rating (1-5)",
                        options=list(df_up.columns),
                        index=list(df_up.columns).index(default_score_col),
                    )

                if st.button("Gunakan Dataset CSV Ini", width="stretch"):
                    df_custom = df_up.copy()
                    df_custom["content"] = df_custom[text_col_choice].fillna("").astype(str)
                    if "userName" not in df_custom.columns:
                        user_guess = next((cols_lower[k] for k in ["username", "user", "nama", "pengguna"] if k in cols_lower), None)
                        df_custom["userName"] = df_custom[user_guess] if user_guess else "-"

                    if sent_col_choice == "(Otomatis dari kolom rating/score)":
                        df_custom["score"] = pd.to_numeric(df_custom[score_col_choice], errors="coerce").fillna(3).astype(int)
                        df_custom["sentimen"] = df_custom["score"].apply(scraper.map_rating_to_sentiment)
                    else:
                        df_custom["sentimen"] = (
                            df_custom[sent_col_choice].fillna("Netral").astype(str).str.strip().str.capitalize()
                        )
                        if "score" not in df_custom.columns:
                            df_custom["score"] = "-"

                    st.session_state["df"] = normalize_dataframe(df_custom)
                    st.session_state["dataset_source"] = f"Upload CSV ({uploaded_file.name})"
                    st.session_state["model"] = nb_mod.MaximSentimentModel()
                    st.session_state["metrics"] = None
                    st.success(f"CSV custom '{uploaded_file.name}' berhasil dimuat ({len(df_custom)} baris)!")
                    st.rerun()
            except Exception as exc:
                st.error(f"Gagal membaca file CSV: {exc}")

    st.divider()

    df_show = st.session_state["df"]
    if df_show is not None and not df_show.empty:
        counts = df_show["sentimen"].value_counts().to_dict()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Ulasan", f"{len(df_show):,}")
        m2.metric("Positif", f"{counts.get('Positif', 0):,}")
        m3.metric("Netral", f"{counts.get('Netral', 0):,}")
        m4.metric("Negatif", f"{counts.get('Negatif', 0):,}")

        f_col1, f_col2, f_col3 = st.columns([1.2, 1.5, 1.0])
        with f_col1:
            filter_sent = st.multiselect(
                "Filter Sentimen",
                options=["Positif", "Netral", "Negatif"],
                default=["Positif", "Netral", "Negatif"],
            )
        with f_col2:
            search_kw = st.text_input("Cari kata dalam ulasan", placeholder="Misal: murah, lama, driver...")
        with f_col3:
            st.write("")
            st.write("")
            csv_bytes = df_show.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            st.download_button(
                label="⬇️ Download Dataset CSV",
                data=csv_bytes,
                file_name="dataset_maxim_ulasan.csv",
                mime="text/csv",
                width="stretch",
            )

        filtered = df_show[df_show["sentimen"].isin(filter_sent)] if filter_sent else df_show
        if search_kw.strip():
            filtered = filtered[filtered["content"].str.contains(search_kw.strip(), case=False, na=False)]

        display_cols = [c for c in ["userName", "score", "sentimen", "content"] if c in filtered.columns]
        st.dataframe(
            filtered[display_cols].rename(
                columns={"userName": "Pengguna", "score": "Rating", "sentimen": "Sentimen", "content": "Ulasan"}
            ),
            width="stretch",
            height=400,
        )
    else:
        st.info("Belum ada data dimuat. Silakan lakukan Scraping, Muat Dataset Bawaan, atau Upload CSV Custom.")


# ==========================================================
# TAB 2: PREPROCESSING (6 TAHAP)
# ==========================================================
with tab2:
    st.subheader("Preprocessing Teks (6 Tahap - Stemming Nazief & Adriani)")
    st.info(
        "**Tahapan:** 1. Case Folding → 2. Cleansing → 3. Tokenizing → 4. Normalisasi Bahasa → "
        "5. Stopword Removal → 6. Stemming (Sastrawi: Algoritma Nazief & Adriani)"
    )

    df_prep = st.session_state["df"]
    p_col1, p_col2 = st.columns([1.6, 1.0])
    with p_col1:
        run_prep_btn = st.button(
            "Jalankan 6 Tahap Preprocessing (Nazief & Adriani)",
            type="primary",
            disabled=(df_prep is None or df_prep.empty),
            width="stretch",
        )
    with p_col2:
        if df_prep is not None and "teks_bersih" in df_prep.columns:
            prep_csv_bytes = df_prep.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            st.download_button(
                label="⬇️ Download Hasil Preprocessing (CSV)",
                data=prep_csv_bytes,
                file_name="dataset_maxim_preprocessed.csv",
                mime="text/csv",
                width="stretch",
            )

    if run_prep_btn and df_prep is not None and not df_prep.empty:
        total_rows = len(df_prep)
        progress_bar = st.progress(0, text="Memulai preprocessing teks...")
        cleaned_list = []
        texts = df_prep["content"].astype(str).tolist()
        update_step = max(1, total_rows // 50)

        for idx, txt in enumerate(texts):
            cleaned_list.append(prep.preprocess_full(txt))
            if (idx + 1) % update_step == 0 or (idx + 1) == total_rows:
                pct = int(((idx + 1) / total_rows) * 100)
                progress_bar.progress(pct, text=f"Memproses ulasan {idx + 1}/{total_rows} ({pct}%)...")

        df_updated = df_prep.copy()
        df_updated["teks_bersih"] = cleaned_list
        st.session_state["df"] = normalize_dataframe(df_updated)
        st.session_state["model"] = nb_mod.MaximSentimentModel()
        st.session_state["metrics"] = None

        # Simpan ke file lokal jika dataset bawaan / folder writable
        try:
            st.session_state["df"].to_csv(scraper.DATASET_PATH, index=False, encoding="utf-8-sig")
        except OSError:
            pass

        progress_bar.empty()
        st.success("Seluruh 6 tahap preprocessing teks selesai dijalankan! Dataset siap dilatih pada Tab 3.")
        st.rerun()

    df_prep = st.session_state["df"]
    if df_prep is not None and "teks_bersih" in df_prep.columns:
        valid_count = int((df_prep["teks_bersih"].str.strip() != "").sum())
        empty_count = len(df_prep) - valid_count
        st.caption(f"Data siap TF-IDF: **{valid_count}** ulasan valid ({empty_count} ulasan kosong setelah preprocessing).")

        st.dataframe(
            df_prep[["sentimen", "content", "teks_bersih"]].rename(
                columns={
                    "sentimen": "Sentimen",
                    "content": "Teks Asli",
                    "teks_bersih": "Hasil Preprocessing (Siap TF-IDF)",
                }
            ),
            width="stretch",
            height=420,
        )
    else:
        st.warning("Kolom hasil preprocessing belum tersedia. Klik tombol di atas untuk menjalankan 6 tahap preprocessing.")


# ==========================================================
# TAB 3: KLASIFIKASI & EVALUASI
# ==========================================================
with tab3:
    st.subheader("Klasifikasi & Evaluasi Multinomial Naïve Bayes (TF-IDF)")

    df_eval = st.session_state["df"]
    can_train = df_eval is not None and "teks_bersih" in df_eval.columns and (df_eval["teks_bersih"].str.strip() != "").any()

    e_col1, e_col2 = st.columns([2.2, 1.8])
    with e_col1:
        train_btn = st.button(
            "Latih & Uji Naïve Bayes (TF-IDF, Split 80:20)",
            type="primary",
            disabled=not can_train,
            width="stretch",
        )
    with e_col2:
        st.caption("Konfigurasi: `TfidfVectorizer(ngram_range=(1,2))` • `MultinomialNB(alpha=1.0, fit_prior=False)` • Stratified Split 80:20")

    if not can_train:
        st.warning("Jalankan Preprocessing di Tab 2 terlebih dahulu sebelum melatih model.")

    if train_btn and can_train:
        with st.spinner("Melatih model TF-IDF + Multinomial Naïve Bayes (alpha=1.0)..."):
            try:
                model = nb_mod.MaximSentimentModel()
                metrics = model.train_and_evaluate(df_eval)
                st.session_state["model"] = model
                st.session_state["metrics"] = metrics
                st.success("Pelatihan & evaluasi model Naïve Bayes selesai!")
                st.rerun()
            except Exception as exc:
                st.error(f"Terjadi kesalahan saat pelatihan: {exc}")

    metrics = st.session_state["metrics"]
    if metrics is not None and df_eval is not None:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        k2.metric("Precision (Weighted)", f"{metrics['precision'] * 100:.2f}%")
        k3.metric("Recall (Weighted)", f"{metrics['recall'] * 100:.2f}%")
        k4.metric("F1-Score (Weighted)", f"{metrics['f1_score'] * 100:.2f}%")

        fig = build_eval_figure(df_eval, metrics)
        png_bytes = figure_to_png_bytes(fig)
        report_txt = format_evaluation_report_text(metrics)

        chart_col, report_col = st.columns([1.45, 1.0], gap="medium")
        with chart_col:
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        with report_col:
            st.markdown("**Classification Report**")
            st.code(
                f"Total Data Valid : {metrics['total_data']}\n"
                f"Data Latih (80%) : {metrics['train_size']}\n"
                f"Data Uji (20%)   : {metrics['test_size']}\n\n"
                + metrics["classification_report"],
                language="text",
            )

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                label="⬇️ Download Laporan Evaluasi (.txt)",
                data=report_txt.encode("utf-8"),
                file_name="laporan_evaluasi_naive_bayes.txt",
                mime="text/plain",
                width="stretch",
            )
        with dl2:
            st.download_button(
                label="⬇️ Download Grafik Confusion Matrix & Distribusi (.png)",
                data=png_bytes,
                file_name="grafik_evaluasi_naive_bayes.png",
                mime="image/png",
                width="stretch",
            )


# ==========================================================
# TAB 4: UJI PREDIKSI SENTIMEN REAL-TIME
# ==========================================================
with tab4:
    st.subheader("Uji Prediksi Sentimen Ulasan Baru (Real-Time)")

    if not st.session_state["model"].is_trained:
        st.warning("Model Naïve Bayes belum dilatih. Silakan latih model di **Tab 3** terlebih dahulu.")
        if can_train:
            if st.button("Latih Model Sekarang", type="primary"):
                with st.spinner("Melatih model Naïve Bayes..."):
                    model = nb_mod.MaximSentimentModel()
                    metrics = model.train_and_evaluate(st.session_state["df"])
                    st.session_state["model"] = model
                    st.session_state["metrics"] = metrics
                    st.rerun()

    st.caption("Contoh cepat untuk pengujian:")
    ex1, ex2, ex3 = st.columns(3)
    if ex1.button("Contoh Positif", width="stretch"):
        st.session_state["pred_input"] = "Aplikasinya bagus bgt, tarif murah dan drivernya ramah!"
        st.rerun()
    if ex2.button("Contoh Netral", width="stretch"):
        st.session_state["pred_input"] = "Aplikasinya lumayan biasa aja, cukup standar buat harian."
        st.rerun()
    if ex3.button("Contoh Negatif", width="stretch"):
        st.session_state["pred_input"] = "Aplikasi lemot parah, titik jemput error terus dan sering cancel."
        st.rerun()

    raw_text = st.text_area(
        "Masukkan Teks Ulasan Aplikasi Maxim:",
        value=st.session_state["pred_input"],
        height=110,
    )
    st.session_state["pred_input"] = raw_text

    if st.button("Analisis Sentimen", type="primary"):
        if not raw_text.strip():
            st.warning("Silakan masukkan teks ulasan terlebih dahulu.")
        elif not st.session_state["model"].is_trained:
            st.warning("Model belum dilatih. Silakan latih model terlebih dahulu.")
        else:
            res = st.session_state["model"].predict_text(raw_text.strip())
            pred = res["prediksi"]
            css_class = {
                "Positif": "pred-positif",
                "Netral": "pred-netral",
                "Negatif": "pred-negatif",
            }.get(pred, "pred-netral")

            st.markdown(
                f'<div class="pred-box {css_class}">Hasil Prediksi Sentimen: {pred.upper()}</div>',
                unsafe_allow_html=True,
            )

            res_col1, res_col2 = st.columns([1.0, 1.35], gap="large")
            with res_col1:
                st.markdown("**Probabilitas Kelas Naïve Bayes**")
                probs = res["probabilitas"]
                for label in ["Positif", "Netral", "Negatif"]:
                    val = probs.get(label, 0.0)
                    st.write(f"**{label}** — `{val * 100:.2f}%`")
                    st.progress(min(max(val, 0.0), 1.0))

            with res_col2:
                st.markdown("**Rincian 6 Tahap Preprocessing**")
                steps = res["preprocessing"]
                step_rows = [
                    ("1. Case Folding", str(steps["1_case_folding"])),
                    ("2. Cleansing", str(steps["2_cleansing"])),
                    ("3. Tokenizing", str(steps["3_tokenizing"])),
                    ("4. Normalisasi Bahasa", str(steps["4_normalisasi"])),
                    ("5. Stopword Removal", str(steps["5_stopword_removal"])),
                    ("6. Stemming (Nazief & Adriani)", str(steps["6_stemming"])),
                    ("→ Teks Siap Uji (TF-IDF)", f"'{steps['hasil_akhir']}'"),
                ]
                st.table(pd.DataFrame(step_rows, columns=["Tahap", "Hasil"]))
