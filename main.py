"""
FujiScan - Main Entrypoint
Automatically verifies dataset and trained model, launches the Flask server,
and opens the PWA application in your web browser.
"""

import os
import sys
import webbrowser
import threading
import time

# Ensure project root in sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from app import app
from src.model_training import DEFAULT_DATASET_DIR, DEFAULT_MODELS_DIR, train_knn_model
from src.dataset_generator import generate_full_dataset


def ensure_ready():
    # 1. Check if dataset has images
    has_images = False
    for cat in ["mentah", "setengah_matang", "matang"]:
        p = os.path.join(DEFAULT_DATASET_DIR, cat)
        if os.path.exists(p) and len(os.listdir(p)) > 0:
            has_images = True
            break

    if not has_images:
        print("[*] Dataset kosong. Membuat sampel citra apel Fuji awal...")
        generate_full_dataset(dataset_dir=DEFAULT_DATASET_DIR, samples_per_class=25)

    # 2. Check if model exists
    model_file = os.path.join(DEFAULT_MODELS_DIR, "knn_model.pkl")
    if not os.path.exists(model_file):
        print("[*] Model KNN belum ditemukan. Melakukan pelatihan model awal (Stratified 80:20, K=7)...")
        train_knn_model(dataset_dir=DEFAULT_DATASET_DIR, models_dir=DEFAULT_MODELS_DIR, random_state=42, preferred_k=7)
        print("[✓] Model KNN berhasil dilatih dan siap digunakan!")


def open_browser():
    time.sleep(1.5)
    url = "http://localhost:5000"
    print(f"\n[✓] Membuka aplikasi FujiScan PWA di: {url}")
    print("[*] Untuk menginstal aplikasi di Desktop Windows, klik ikon 'Install App' di browser atau tombol di sidebar.\n")
    webbrowser.open(url)


if __name__ == "__main__":
    print("=" * 65)
    print("  FUJISCAN - KLASIFIKASI KEMATANGAN APEL FUJI BERBASIS KNN (PWA)")
    print("=" * 65)

    ensure_ready()

    # Open browser in separate daemon thread
    threading.Thread(target=open_browser, daemon=True).start()

    # Run Server
    print("[*] Menjalankan server aplikasi di http://127.0.0.1:5000 ... (Tekan Ctrl+C untuk berhenti)")
    app.run(host="127.0.0.1", port=5000, debug=False)
