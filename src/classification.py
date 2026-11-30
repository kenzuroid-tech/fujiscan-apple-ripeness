"""
Classification Pipeline Module for Fuji Apple Ripeness Classification.
Integrates preprocessing, feature extraction, scaling, and KNN prediction with class probability scores.
"""

import os
import joblib
import numpy as np

from src.preprocessing import load_image, segment_apple
from src.feature_extraction import extract_color_features
from src.model_training import CLASS_LABELS, CLASS_DISPLAY, DEFAULT_MODELS_DIR

DESCRIPTIONS = {
    "mentah": (
        "Apel masih dalam kondisi mentah dengan warna dominan kehijauan. "
        "Kandungan pati tinggi, keasaman tinggi, dan tekstur sangat padat/keras. "
        "Sangat ideal untuk penyimpanan jangka panjang atau pengiriman jarak jauh sebelum proses pematangan alami."
    ),
    "setengah_matang": (
        "Apel berada pada fase transisi (setengah matang) dengan kombinasi warna semburat merah, "
        "kekuningan, dan sedikit kehijauan. Tekstur renyah dan mulai mengembangkan aroma manis. "
        "Sangat cocok untuk distribusi pasar lokal dan siap dikonsumsi dalam 2–4 hari."
    ),
    "matang": (
        "Apel telah matang sempurna dengan warna merah merata khas Fuji, aroma manis yang kuat, "
        "kadar gula (Brix) optimal, dan tekstur juicy renyah. Siap untuk dikonsumsi langsung atau dipasarkan sebagai grade premium."
    )
}


class AppleRipenessClassifier:
    def __init__(self, models_dir=DEFAULT_MODELS_DIR):
        self.models_dir = models_dir
        self.model = None
        self.scaler = None
        self.load_model()

    def is_model_loaded(self):
        return self.model is not None and self.scaler is not None

    def load_model(self):
        model_path = os.path.join(self.models_dir, "knn_model.pkl")
        scaler_path = os.path.join(self.models_dir, "scaler.pkl")

        if os.path.exists(model_path) and os.path.exists(scaler_path):
            try:
                self.model = joblib.load(model_path)
                self.scaler = joblib.load(scaler_path)
                return True
            except Exception as e:
                print(f"Gagal memuat model: {e}")
                self.model = None
                self.scaler = None
                return False
        return False

    def predict_image(self, image_input):
        if not self.is_model_loaded():
            if not self.load_model():
                raise RuntimeError("Model KNN belum dilatih atau file model tidak ditemukan. Harap lakukan training terlebih dahulu!")

        img_bgr = load_image(image_input)
        preprocessed = segment_apple(img_bgr)
        features_vec, features_dict = extract_color_features(preprocessed)

        features_2d = features_vec.reshape(1, -1)
        features_scaled = self.scaler.transform(features_2d)

        pred_idx = int(self.model.predict(features_scaled)[0])
        pred_label = CLASS_LABELS.get(pred_idx, "tidak_diketahui")
        pred_display = CLASS_DISPLAY.get(pred_label, "TIDAK DIKETAHUI").upper()

        probabilities = {}
        confidence = 1.0

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(features_scaled)[0]
            for idx, prob in enumerate(probs):
                class_key = CLASS_LABELS.get(idx, f"class_{idx}")
                probabilities[class_key] = round(float(prob), 4)
            confidence = probabilities.get(pred_label, float(np.max(probs)))
        else:
            distances, indices = self.model.kneighbors(features_scaled)
            confidence = 1.0

        description = DESCRIPTIONS.get(pred_label, "Tingkat kematangan berhasil diprediksi.")

        return {
            "preprocessed": preprocessed,
            "features_vector": [float(x) for x in features_vec],
            "features_dict": features_dict,
            "prediction_label": pred_label,
            "prediction_display": pred_display,
            "confidence": round(confidence, 4),
            "probabilities": probabilities,
            "description": description,
            "warning": preprocessed["warning"],
            "fallback_used": preprocessed["fallback_used"]
        }
