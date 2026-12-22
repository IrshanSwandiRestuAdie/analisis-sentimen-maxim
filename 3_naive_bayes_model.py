import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from importlib import import_module

prep = import_module("2_preprocessing")

LABELS = ["Negatif", "Netral", "Positif"]


class MaximSentimentModel:
    """Model klasifikasi sentimen ulasan Maxim menggunakan TF-IDF dan Multinomial Naïve Bayes."""

    def __init__(self, alpha: float = 1.0, test_size: float = 0.2, random_state: int = 42):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.classifier = MultinomialNB(alpha=alpha, fit_prior=False)  # alpha=1.0 -> Laplace Smoothing, fit_prior=False atasi imbalance
        self.test_size = test_size
        self.random_state = random_state
        self.is_trained = False
        self.metrics = {}

    def train_and_evaluate(self, df: pd.DataFrame, text_col: str = "teks_bersih", label_col: str = "sentimen") -> dict:
        """Melatih model Naïve Bayes dan menghitung metrik Confusion Matrix."""
        df_valid = df[df[text_col].fillna("").astype(str).str.strip() != ""].copy()
        X_text = df_valid[text_col].astype(str).to_numpy(dtype=object)
        y = df_valid[label_col].astype(str).to_numpy(dtype=object)

        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X_text,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y if len(set(y)) > 1 else None,
        )

        X_train = self.vectorizer.fit_transform(X_train_raw)
        X_test = self.vectorizer.transform(X_test_raw)

        # Bobot kelas teredam (akar kuadrat) agar kelas minoritas tetap terdeteksi
        # tanpa over-amplifikasi ekstrem yang membuat ulasan positif salah terprediksi Netral
        sample_weights = np.sqrt(compute_sample_weight(class_weight="balanced", y=y_train))
        self.classifier.fit(X_train, y_train, sample_weight=sample_weights)
        y_pred = self.classifier.predict(X_test)
        self.is_trained = True

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=LABELS)
        report = classification_report(y_test, y_pred, labels=LABELS, zero_division=0)

        self.metrics = {
            "total_data": len(df_valid),
            "train_size": len(X_train_raw),
            "test_size": len(X_test_raw),
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "confusion_matrix": cm,
            "classification_report": report,
            "labels": LABELS,
        }
        return self.metrics

    def predict_text(self, raw_text: str) -> dict:
        """Memprediksi sentimen satu ulasan baru beserta rincian preprocessing dan probabilitas."""
        if not self.is_trained:
            raise RuntimeError("Model belum dilatih. Silakan latih model terlebih dahulu.")

        steps = prep.preprocess_full(raw_text, return_steps=True)
        vec = self.vectorizer.transform([steps["hasil_akhir"]])
        probs = self.classifier.predict_proba(vec)[0]
        class_probs = {cls: float(prob) for cls, prob in zip(self.classifier.classes_, probs)}

        # Jika tidak ada fitur kata bermakna (kosong/OOV sehingga probabilitas seri), tetapkan Netral
        if not steps["hasil_akhir"].strip() or vec.nnz == 0:
            pred_label = "Netral"
        else:
            pred_label = self.classifier.predict(vec)[0]

        return {
            "input_asli": raw_text,
            "preprocessing": steps,
            "prediksi": pred_label,
            "probabilitas": class_probs,
        }
