import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

try:
    from src.model_training import train_knn_model
    print("Import berhasil!")
    print("Memulai training...")
    result = train_knn_model(add_feature_noise=True, noise_std=0.015)
    print(f"Training selesai! Akurasi: {result['best_evaluation']['accuracy']*100:.2f}%")
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()