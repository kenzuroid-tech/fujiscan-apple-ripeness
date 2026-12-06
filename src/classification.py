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


def generate_dynamic_description(pred_label, features_dict, confidence):
    """
    Generate dynamic sortation recommendation based on actual color features of the uploaded apple.
    """
    # Extract color features
    mean_r = features_dict.get("mean_r", 0)
    mean_g = features_dict.get("mean_g", 0)
    mean_b = features_dict.get("mean_b", 0)
    mean_h = features_dict.get("mean_h", 0)
    mean_s = features_dict.get("mean_s", 0)
    mean_v = features_dict.get("mean_v", 0)
    red_pct = features_dict.get("red_percentage", 0)
    green_pct = features_dict.get("green_percentage", 0)
    yellow_pct = features_dict.get("yellow_percentage", 0)
    
    # Determine dominant color
    if red_pct > 50:
        dominant_color = "merah"
    elif green_pct > 40:
        dominant_color = "hijau"
    elif yellow_pct > 30:
        dominant_color = "kuning"
    else:
        dominant_color = "campuran"
    
    # Determine saturation level
    if mean_s > 0.5:
        saturation_desc = "warna sangat pekat dan mencolok"
    elif mean_s > 0.3:
        saturation_desc = "warna cukup cerah"
    else:
        saturation_desc = "warna pucat"
    
    # Determine brightness
    if mean_v > 0.6:
        brightness_desc = "permukaan mengkilap"
    elif mean_v > 0.4:
        brightness_desc = "permukaan cerah"
    else:
        brightness_desc = "permukaan agak kusam"
    
    # Build description based on prediction
    if pred_label == "mentah":
        desc = f"Apel terdeteksi dengan dominan warna {dominant_color} ({green_pct:.1f}% area hijau)"
        if green_pct > 60:
            desc += ", menunjukkan kondisi sangat mentah"
        else:
            desc += ", menunjukkan kondisi mentah"
        
        desc += f" dengan {saturation_desc} dan {brightness_desc}. "
        
        if confidence > 0.8:
            desc += "Kandungan pati masih sangat tinggi, keasaman tinggi, tekstur keras dan padat. "
            desc += "REKOMENDASI: Ideal untuk penyimpanan jangka panjang (2-3 bulan di cold storage) "
            desc += "atau pengiriman jarak jauh. Dapat dipasarkan setelah proses pematangan terkontrol."
        else:
            desc += "Kemungkinan masih dalam tahap awal pematangan. "
            desc += "REKOMENDASI: Penyimpanan dingin atau tunggu pematangan alami 1-2 minggu."
    
    elif pred_label == "setengah_matang":
        desc = f"Apel menunjukkan fase transisi dengan kombinasi warna: "
        color_mix = []
        if red_pct > 20:
            color_mix.append(f"{red_pct:.1f}% merah")
        if yellow_pct > 20:
            color_mix.append(f"{yellow_pct:.1f}% kuning")
        if green_pct > 20:
            color_mix.append(f"{green_pct:.1f}% hijau")
        
        desc += ", ".join(color_mix) if color_mix else f"dominan {dominant_color}"
        desc += f". {saturation_desc.capitalize()} dengan {brightness_desc}. "
        
        if red_pct > yellow_pct:
            desc += "Proses pematangan sudah cukup maju, aroma manis mulai berkembang. "
            desc += "REKOMENDASI: Siap dipasarkan untuk konsumsi 2-4 hari ke depan. "
            desc += "Cocok untuk pasar lokal, supermarket segar, atau segmen konsumen yang menyukai tekstur renyah dengan tingkat manis medium."
        else:
            desc += "Masih dalam tahap awal transisi pematangan. "
            desc += "REKOMENDASI: Dapat dipasarkan segera atau disimpan 3-5 hari untuk mencapai kematangan penuh. "
            desc += "Cocok untuk distribusi regional dengan waktu tempuh 1-2 hari."
    
    elif pred_label == "matang":
        desc = f"Apel telah mencapai kematangan optimal dengan warna merah mendominasi ({red_pct:.1f}% area merah)"
        
        if red_pct > 70:
            desc += ", menunjukkan tingkat kematangan sempurna khas varietas Fuji"
        
        desc += f". {saturation_desc.capitalize()} dengan {brightness_desc}, "
        
        if mean_s > 0.5 and mean_v > 0.5:
            desc += "mengindikasikan kadar gula (Brix) tinggi dan tekstur juicy. "
        else:
            desc += "tekstur renyah dengan aroma manis. "
        
        if confidence > 0.8:
            desc += "REKOMENDASI: Siap konsumsi langsung! Ideal untuk pasar premium, ekspor, atau segmen retail kelas atas. "
            desc += "Jual dalam 5-7 hari untuk mempertahankan kesegaran optimal. "
            desc += "Dapat dipasarkan sebagai grade A/premium dengan harga tertinggi."
        else:
            desc += "REKOMENDASI: Siap konsumsi. Pasarkan segera untuk mendapatkan nilai jual terbaik. "
            desc += "Cocok untuk pasar segar, toko buah, atau konsumsi rumah tangga."
    
    else:
        desc = "Tingkat kematangan berhasil diprediksi berdasarkan analisis fitur warna RGB-HSV."
    
    return desc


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

        description = generate_dynamic_description(pred_label, features_dict, confidence)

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
