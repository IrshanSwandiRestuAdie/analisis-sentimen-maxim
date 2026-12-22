import re
import nltk
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# Pastikan resource NLTK tersedia
for pkg in ["punkt", "punkt_tab", "stopwords"]:
    try:
        nltk.data.find(f"tokenizers/{pkg}") if "punkt" in pkg else nltk.data.find(f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

# Inisialisasi Stemmer Sastrawi (Algoritma Nazief & Adriani)
_stemmer_factory = StemmerFactory()
_stemmer = _stemmer_factory.create_stemmer()

# Daftar stopword bahasa Indonesia (mempertahankan kata negasi & penanda netral agar sentimen tidak hilang)
_keep_words = {
    "tidak", "bukan", "jangan", "kurang", "belum", "tanpa", "enggak", "tak",
    "biasa", "lumayan", "cukup", "standar", "agak", "kadang",
    # Kata bermuatan opini yang ternyata termasuk stopword NLTK, dipertahankan agar
    # ulasan seperti "baik", "sangat baik", "tepat waktu" tidak menjadi teks kosong
    "baik", "sangat", "sekali", "tepat", "waktu", "lama", "cepat", "benar",
    "terlalu", "mudah", "jauh", "lebih", "baru",
}
_stop_words = set(stopwords.words("indonesian")) - _keep_words

# Kamus normalisasi bahasa slang/singkatan ulasan Play Store ke kata baku KBBI
SLANG_DICT = {
    "yg": "yang",
    "dg": "dengan",
    "dgn": "dengan",
    "utk": "untuk",
    "u/": "untuk",
    "dr": "dari",
    "dri": "dari",
    "ke": "ke",
    "di": "di",
    "tp": "tapi",
    "tpi": "tapi",
    "ga": "tidak",
    "gak": "tidak",
    "gk": "tidak",
    "enggak": "tidak",
    "ngga": "tidak",
    "nggak": "tidak",
    "tdk": "tidak",
    "gx": "tidak",
    "kagak": "tidak",
    "bgt": "banget",
    "bngt": "banget",
    "bgtu": "begitu",
    "apk": "aplikasi",
    "app": "aplikasi",
    "apps": "aplikasi",
    "sya": "saya",
    "syaa": "saya",
    "sy": "saya",
    "ak": "aku",
    "aq": "aku",
    "gw": "saya",
    "gue": "saya",
    "udh": "sudah",
    "udah": "sudah",
    "sdh": "sudah",
    "blm": "belum",
    "blum": "belum",
    "bikin": "buat",
    "bisa": "bisa",
    "bs": "bisa",
    "bsa": "bisa",
    "jg": "juga",
    "jga": "juga",
    "aja": "saja",
    "aj": "saja",
    "doang": "saja",
    "bener": "benar",
    "bnr": "benar",
    "bbrp": "beberapa",
    "sm": "sama",
    "sma": "sama",
    "krn": "karena",
    "karna": "karena",
    "klo": "kalau",
    "kalo": "kalau",
    "klu": "kalau",
    "kl": "kalau",
    "jd": "jadi",
    "jdi": "jadi",
    "lg": "lagi",
    "lgi": "lagi",
    "msh": "masih",
    "msih": "masih",
    "skrg": "sekarang",
    "skg": "sekarang",
    "dtg": "datang",
    "dtng": "datang",
    "pesen": "pesan",
    "psn": "pesan",
    "ojol": "ojek online",
    # "pengemudi" tidak dipakai karena stemmer Sastrawi memotongnya menjadi "kemudi"/"mud"
    "driver": "sopir",
    "drivernya": "sopir",
    "supir": "sopir",
    "supirnya": "sopir",
    "lemot": "lambat",
    "lelet": "lambat",
    "eror": "error",
    "mhal": "mahal",
    "mrah": "murah",
    "bgus": "bagus",
    "bgs": "bagus",
    "mantap": "bagus",
    "mantul": "bagus",
    "good": "bagus",
    "ok": "baik",
    "oke": "baik",
    "nice": "bagus",
    "bad": "buruk",
    "parah": "buruk",
    "jelek": "buruk",
    "membabtu": "membantu",
    "bantu": "bantu",
    "trmksh": "terima kasih",
    "makasih": "terima kasih",
    "thx": "terima kasih",
    "thanks": "terima kasih",
    "mulu": "terus",
    "pdhl": "padahal",
    "dpt": "dapat",
    "dapet": "dapat",
    "nyari": "cari",
    "knp": "kenapa",
    "knpa": "kenapa",
    "gmn": "bagaimana",
    "gimana": "bagaimana",
    "batalin": "batalkan",
    "cancel": "batal",
    "maps": "peta",
    "map": "peta",
    "titik": "lokasi",
    "jemput": "jemput",
    "tarif": "harga",
    "ongkir": "biaya",
}


def case_folding(text: str) -> str:
    """Tahap 1: Mengubah seluruh huruf menjadi huruf kecil (lowercase)."""
    return str(text).lower()


def cleansing(text: str) -> str:
    """Tahap 2: Menghapus URL, mention, angka, tanda baca, emotikon, dan spasi berlebih."""
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+|#\w+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenizing(text: str) -> list[str]:
    """Tahap 3: Memecah kalimat menjadi potongan token kata."""
    if not text:
        return []
    return nltk.word_tokenize(text)


def _reduce_lengthening(word: str) -> str:
    """Mengurangi huruf berulang lebih dari 2 kali (misal: mahallll -> mahal)."""
    return re.sub(r"(.)\1{2,}", r"\1", word)


def normalisasi_bahasa(tokens: list[str]) -> list[str]:
    """Tahap 4: Mengubah kata slang/singkatan menjadi kata baku sesuai kamus."""
    normalized = []
    for token in tokens:
        clean_tok = _reduce_lengthening(token)
        mapped = SLANG_DICT.get(clean_tok, clean_tok)
        normalized.extend(mapped.split())
    return normalized


def stopword_removal(tokens: list[str]) -> list[str]:
    """Tahap 5: Menghapus kata-kata umum (stopword) yang tidak bermakna sentimen."""
    return [t for t in tokens if t not in _stop_words and len(t) > 1]


def stemming_nazief_adriani(tokens: list[str]) -> list[str]:
    """Tahap 6: Mengubah kata berimbuhan menjadi kata dasar menggunakan Sastrawi (Nazief & Adriani)."""
    return [_stemmer.stem(t) for t in tokens]


def preprocess_full(text: str, return_steps: bool = False):
    """Menjalankan seluruh 6 tahap preprocessing teks secara berurutan."""
    step1 = case_folding(text)
    step2 = cleansing(step1)
    step3 = tokenizing(step2)
    step4 = normalisasi_bahasa(step3)
    step5 = stopword_removal(step4)
    step6 = stemming_nazief_adriani(step5)
    hasil_akhir = " ".join(step6)

    if return_steps:
        return {
            "1_case_folding": step1,
            "2_cleansing": step2,
            "3_tokenizing": step3,
            "4_normalisasi": step4,
            "5_stopword_removal": step5,
            "6_stemming": step6,
            "hasil_akhir": hasil_akhir,
        }
    return hasil_akhir


if __name__ == "__main__":
    contoh = "Aplikasinya bgt lemot!! Tapi drivernya ramah & harga murahhh https://maxim.id"
    detail = preprocess_full(contoh, return_steps=True)
    for k, v in detail.items():
        print(f"{k}: {v}")
