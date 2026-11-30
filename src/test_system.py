"""
Comprehensive Automated System Test for FujiScan.
Tests preprocessing, feature extraction, classification on all 3 classes,
API endpoints, chart generation, and SQLite history database.
"""

import os
import sys
import glob

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from app import app
from src.classification import AppleRipenessClassifier
from src.evaluation import get_model_evaluation, generate_confusion_matrix_chart, generate_k_comparison_chart
from src.database import HistoryDatabase


def run_all_tests():
    print("=" * 60)
    print("      FUJISCAN - PENGUJIAN SISTEM LENGKAP")
    print("=" * 60)

    # 1. Test Model Loading & Direct Inference
    print("\n[1] Menguji AppleRipenessClassifier...")
    classifier = AppleRipenessClassifier()
    assert classifier.is_model_loaded(), "Model gagal dimuat!"
    print("  [✓] Model KNN & StandardScaler berhasil dimuat dari disk.")

    test_classes = ["mentah", "setengah_matang", "matang"]
    for cls in test_classes:
        sample_path = glob.glob(os.path.join(PROJECT_ROOT, "dataset", cls, "*.jpg"))[0]
        res = classifier.predict_image(sample_path)
        print(f"  [✓] Klasifikasi sampel '{cls}':")
        print(f"      - File: {os.path.basename(sample_path)}")
        print(f"      - Prediksi: {res['prediction_display']} (Confidence: {res['confidence']*100:.1f}%)")
        print(f"      - Probabilitas: {res['probabilities']}")
        print(f"      - Fitur RGB: R={res['features_dict']['mean_r']}, G={res['features_dict']['mean_g']}, B={res['features_dict']['mean_b']}")
        print(f"      - Fitur HSV: H={res['features_dict']['mean_h']}, S={res['features_dict']['mean_s']}, V={res['features_dict']['mean_v']}")
        print(f"      - Fallback used: {res['fallback_used']}")
        assert res["prediction_label"] == cls, f"Ekspektasi {cls}, namun didapat {res['prediction_label']}"

    # 2. Test Database History
    print("\n[2] Menguji SQLite Database History...")
    db = HistoryDatabase()
    initial_count = db.get_history_count()
    print(f"  [✓] Jumlah riwayat saat ini: {initial_count}")

    # 3. Test Flask Test Client (REST API)
    print("\n[3] Menguji REST API Endpoints...")
    client = app.test_client()

    # GET /
    res_index = client.get("/")
    assert res_index.status_code == 200, f"GET / status: {res_index.status_code}"
    print("  [✓] GET / -> HTTP 200 OK")

    # GET /api/dashboard
    res_dash = client.get("/api/dashboard")
    assert res_dash.status_code == 200, f"GET /api/dashboard status: {res_dash.status_code}"
    dash_json = res_dash.get_json()
    print(f"  [✓] GET /api/dashboard -> Total Dataset: {dash_json['dataset']['total']}, Model Trained: {dash_json['model']['is_trained']}")

    # POST /api/classify
    test_img_path = glob.glob(os.path.join(PROJECT_ROOT, "dataset", "matang", "*.jpg"))[0]
    with open(test_img_path, "rb") as f:
        data = {"image": (f, "test_matang.jpg")}
        res_classify = client.post("/api/classify", data=data, content_type="multipart/form-data")
    assert res_classify.status_code == 200, f"POST /api/classify status: {res_classify.status_code}"
    cls_json = res_classify.get_json()
    print(f"  [✓] POST /api/classify -> Prediksi: {cls_json['data']['prediction_display']} ({cls_json['data']['confidence']*100:.1f}%)")

    # GET /api/evaluation
    res_eval = client.get("/api/evaluation")
    assert res_eval.status_code == 200, f"GET /api/evaluation status: {res_eval.status_code}"
    eval_json = res_eval.get_json()
    print(f"  [✓] GET /api/evaluation -> Akurasi: {eval_json['evaluation']['best_evaluation']['accuracy']*100:.1f}%, Best K: {eval_json['evaluation']['best_k']}")
    assert eval_json["confusion_matrix_img"] is not None, "Confusion matrix image null!"
    assert eval_json["k_comparison_img"] is not None, "K comparison image null!"
    print("  [✓] Chart Confusion Matrix & Perbandingan K berhasil digenerate.")

    # GET /api/dataset/list
    res_ds = client.get("/api/dataset/list?category=mentah")
    assert res_ds.status_code == 200
    ds_json = res_ds.get_json()
    print(f"  [✓] GET /api/dataset/list?category=mentah -> {len(ds_json['images'])} gambar ditemukan.")

    # GET /api/history
    res_hist = client.get("/api/history")
    assert res_hist.status_code == 200
    hist_json = res_hist.get_json()
    print(f"  [✓] GET /api/history -> {len(hist_json['history'])} baris riwayat tersimpan.")

    print("\n" + "=" * 60)
    print(" [✓] SEMUA PENGUJIAN SISTEM BERHASIL DILALUI DENGAN SEMPURNA!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
