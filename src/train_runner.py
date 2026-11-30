import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.model_training import train_knn_model

if __name__ == "__main__":
    print("Mengekstraksi fitur dan melatih model KNN...")
    res = train_knn_model()
    print("Training Berhasil!")
    print(f"Total Sampel: {res['total_samples']} (Train: {res['train_samples']}, Test: {res['test_samples']})")
    print(f"Nilai K Terbaik: K={res['best_k']} (Baseline K={res['baseline_k']})")
    print(f"Akurasi Test: {res['best_evaluation']['accuracy'] * 100:.2f}%")
    print(f"F1-Score Test: {res['best_evaluation']['f1_weighted'] * 100:.2f}%")
    print("Eksperimen Nilai K:")
    for k_val, eval_data in res['k_experiments'].items():
        print(f"  - K={k_val}: Akurasi = {eval_data['accuracy']*100:.2f}%, F1 = {eval_data['f1_weighted']*100:.2f}%")
