"""
Model Training Module for Fuji Apple Ripeness Classification.
Trains K-Nearest Neighbor (KNN) classifier with:
- 6 RGB-HSV features
- StandardScaler
- Stratified 80:20 Train-Test split
- K experiments (3, 5, 7, 9) with K=7 baseline
- Euclidean distance
- Joblib serialization
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

from src.preprocessing import load_image, segment_apple
from src.feature_extraction import extract_color_features, FEATURE_NAMES

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
DEFAULT_MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

CLASS_LABELS = {
    0: "mentah",
    1: "setengah_matang",
    2: "matang"
}

CLASS_DISPLAY = {
    "mentah": "Mentah",
    "setengah_matang": "Setengah Matang",
    "matang": "Matang"
}

CLASS_TO_IDX = {v: k for k, v in CLASS_LABELS.items()}


def extract_dataset_features(dataset_dir=DEFAULT_DATASET_DIR, progress_callback=None):
    """
    Scan dataset directory for images in mentah/, setengah_matang/, matang/
    Extract 6 RGB-HSV features for every unique image.
    """
    X_list = []
    y_list = []
    file_records = []

    valid_extensions = {".jpg", ".jpeg", ".png"}

    all_image_paths = []
    for class_name, class_idx in CLASS_TO_IDX.items():
        class_folder = os.path.join(dataset_dir, class_name)
        if not os.path.exists(class_folder):
            os.makedirs(class_folder, exist_ok=True)
            continue
        # Avoid case-insensitive duplicates on Windows
        for item in os.listdir(class_folder):
            ext = os.path.splitext(item)[1].lower()
            if ext in valid_extensions:
                full_path = os.path.join(class_folder, item)
                if os.path.isfile(full_path):
                    all_image_paths.append((full_path, class_idx, class_name))

    total_files = len(all_image_paths)
    if total_files == 0:
        raise ValueError(f"Tidak ada gambar ditemukan di dalam folder {dataset_dir}!")

    for i, (path, class_idx, class_name) in enumerate(all_image_paths):
        try:
            img = load_image(path)
            preprocessed = segment_apple(img)
            vec, feat_dict = extract_color_features(preprocessed)

            X_list.append(vec)
            y_list.append(class_idx)

            record = {
                "filepath": path,
                "filename": os.path.basename(path),
                "label": class_name,
                "class_idx": class_idx,
                **feat_dict
            }
            file_records.append(record)
        except Exception as e:
            print(f"Peringatan: Gagal memproses gambar {path}: {e}")

        if progress_callback:
            progress_callback(i + 1, total_files, os.path.basename(path))

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)
    df = pd.DataFrame(file_records)

    return X, y, file_records, df


def train_knn_model(dataset_dir=DEFAULT_DATASET_DIR, models_dir=DEFAULT_MODELS_DIR, random_state=42, preferred_k=7):
    """
    Train KNN model using Stratified 80:20 split, testing K in [3, 5, 7, 9].
    Saves knn_model.pkl, scaler.pkl, and metadata.json.
    """
    os.makedirs(models_dir, exist_ok=True)

    X, y, records, df = extract_dataset_features(dataset_dir=dataset_dir)

    unique_classes, counts = np.unique(y, return_counts=True)
    if len(unique_classes) < 2:
        raise ValueError("Dataset minimal harus memiliki setidaknya 2 kelas kematangan yang berbeda untuk melatih model!")

    min_samples = min(counts)
    if min_samples < 2:
        raise ValueError("Setiap kelas minimal harus memiliki minimal 2 sampel gambar untuk stratified split!")

    # Stratified Hold-out 80:20
    test_size = 0.20
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    # Standard Scaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Test candidate K values: 3, 5, 7, 9
    candidate_k = [3, 5, 7, 9]
    max_k_possible = len(X_train)
    candidate_k = [k for k in candidate_k if k <= max_k_possible]
    if not candidate_k:
        candidate_k = [min(3, max_k_possible)]

    k_results = {}
    best_k = preferred_k if preferred_k in candidate_k else candidate_k[0]
    best_score = -1.0

    target_names = [CLASS_DISPLAY[CLASS_LABELS[i]] for i in sorted(list(unique_classes))]

    for k in candidate_k:
        knn = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
        knn.fit(X_train_scaled, y_train)
        y_pred = knn.predict(X_test_scaled)

        acc = float(accuracy_score(y_test, y_pred))
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted", zero_division=0)
        prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)

        cm = confusion_matrix(y_test, y_pred).tolist()
        report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True, zero_division=0)

        k_results[str(k)] = {
            "k": k,
            "accuracy": round(acc, 4),
            "precision_weighted": round(float(prec), 4),
            "recall_weighted": round(float(rec), 4),
            "f1_weighted": round(float(f1), 4),
            "precision_macro": round(float(prec_macro), 4),
            "recall_macro": round(float(rec_macro), 4),
            "f1_macro": round(float(f1_macro), 4),
            "confusion_matrix": cm,
            "classification_report": report
        }

        if acc > best_score:
            best_score = acc
            best_k = k
        elif acc == best_score and k == preferred_k:
            best_k = preferred_k

    # Train final best model
    final_model = KNeighborsClassifier(n_neighbors=best_k, metric="euclidean")
    final_model.fit(X_train_scaled, y_train)

    model_path = os.path.join(models_dir, "knn_model.pkl")
    scaler_path = os.path.join(models_dir, "scaler.pkl")
    metadata_path = os.path.join(models_dir, "model_metadata.json")

    joblib.dump(final_model, model_path)
    joblib.dump(scaler, scaler_path)

    metadata = {
        "status": "trained",
        "random_state": random_state,
        "test_size": test_size,
        "total_samples": int(len(X)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "classes": [CLASS_LABELS[i] for i in sorted(list(unique_classes))],
        "class_counts": {CLASS_LABELS[cls]: int(cnt) for cls, cnt in zip(unique_classes, counts)},
        "best_k": best_k,
        "baseline_k": preferred_k,
        "k_experiments": k_results,
        "best_evaluation": k_results[str(best_k)],
        "target_names": target_names,
        "features": FEATURE_NAMES
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    return metadata
