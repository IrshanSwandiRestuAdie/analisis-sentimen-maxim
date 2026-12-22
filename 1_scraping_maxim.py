import os
import pandas as pd
from google_play_scraper import Sort, reviews

APP_ID = "com.taxsee.taxsee"  # ID resmi aplikasi Maxim di Google Play Store
DEFAULT_COUNT = 1000
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset_maxim_1000.csv")


def map_rating_to_sentiment(score: int) -> str:
    """Memetakan rating bintang (1-5) menjadi 3 kelas sentimen: Negatif, Netral, Positif."""
    if score <= 2:
        return "Negatif"
    elif score == 3:
        return "Netral"
    return "Positif"


def scrape_maxim_reviews(count: int = DEFAULT_COUNT, output_path: str = DATASET_PATH) -> pd.DataFrame:
    """Melakukan web scraping ulasan aplikasi Maxim berbahasa Indonesia dari Google Play Store."""
    result, _ = reviews(
        APP_ID,
        lang="id",
        country="id",
        sort=Sort.NEWEST,
        count=count,
    )

    rows = []
    for item in result:
        content = str(item.get("content", "")).strip()
        if not content:
            continue
        score = int(item.get("score", 3))
        rows.append(
            {
                "userName": item.get("userName", "-"),
                "score": score,
                "at": str(item.get("at", "")),
                "content": content,
                "sentimen": map_rating_to_sentiment(score),
            }
        )

    df = pd.DataFrame(rows).head(count)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return df


def load_dataset(path: str = DATASET_PATH) -> pd.DataFrame:
    """Memuat dataset ulasan Maxim dari CSV jika tersedia."""
    if os.path.exists(path):
        df = pd.read_csv(path, encoding="utf-8-sig")
        df["content"] = df["content"].fillna("").astype(str)
        if "sentimen" not in df.columns and "score" in df.columns:
            df["sentimen"] = df["score"].apply(map_rating_to_sentiment)
        return df
    raise FileNotFoundError(
        f"Dataset '{path}' belum ditemukan. Jalankan scraping terlebih dahulu."
    )


if __name__ == "__main__":
    print(f"Memulai scraping {DEFAULT_COUNT} ulasan aplikasi Maxim ({APP_ID})...")
    df_hasil = scrape_maxim_reviews(DEFAULT_COUNT)
    print(f"Berhasil mengambil {len(df_hasil)} ulasan dan disimpan ke: {DATASET_PATH}")
    print("\nDistribusi Sentimen:")
    print(df_hasil["sentimen"].value_counts())
