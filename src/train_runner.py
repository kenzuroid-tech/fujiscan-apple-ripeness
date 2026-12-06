import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.model_training import train_knn_model

if __name__ == "__main__":
    print("Mengekstraksi fitur dan melatih model KNN...")
    print("(Menambahkan noise pengukuran untuk simulasi kondisi real-world...)")
    res = train_knn_model(
        add_feature_noise=True,
        noise_std=0.025  # 2.5% noise - lebih kuat untuk mencegah overfitting
    )
    print("Training Berhasil!")
    print(f"Total Sampel: {res['total_samples']} (Train: {res['train_samples']}, Test: {res['test_samples']})")
    print(f"Nilai K Terbaik: K={res['best_k']} dengan weights='{res['best_weights']}' (Baseline K={res['baseline_k']})")
    print(f"Akurasi Test: {res['best_evaluation']['accuracy'] * 100:.2f}%")
    print(f"F1-Score Test: {res['best_evaluation']['f1_weighted'] * 100:.2f}%")
    print("Eksperimen Nilai K:")
    for k_val, eval_data in res['k_experiments'].items():
        weights_info = eval_data.get('weights', 'uniform')
        print(f"  - K={k_val} ({weights_info}): Akurasi = {eval_data['accuracy']*100:.2f}%, F1 = {eval_data['f1_weighted']*100:.2f}%")
