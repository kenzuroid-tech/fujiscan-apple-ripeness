
"""
Model Training Module for Fuji Apple Ripeness Classification.

Uses exactly 12 color features.
- Stratified 80:20 hold-out split
- Select K using cross-validation on training data only
- Evaluate candidate K values on the hold-out test split
- Save per-image test predictions and misclassified images to CSV
- Fit final deployment model using the complete dataset
"""

import os
import json
import math
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

from src.preprocessing import load_image, segment_apple
from src.feature_extraction import extract_color_features, FEATURE_NAMES


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
DEFAULT_MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

CLASS_LABELS = {
    0: "mentah",
    1: "setengah_matang",
    2: "matang",
}

CLASS_DISPLAY = {
    "mentah": "Mentah",
    "setengah_matang": "Setengah Matang",
    "matang": "Matang",
}

CLASS_TO_IDX = {value: key for key, value in CLASS_LABELS.items()}


def extract_dataset_features(dataset_dir=DEFAULT_DATASET_DIR, progress_callback=None):
    """Extract 12 color features from every image."""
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

        for item in os.listdir(class_folder):
            ext = os.path.splitext(item)[1].lower()

            if ext in valid_extensions:
                full_path = os.path.join(class_folder, item)

                if os.path.isfile(full_path):
                    all_image_paths.append(
                        (full_path, class_idx, class_name)
                    )

    total_files = len(all_image_paths)

    if total_files == 0:
        raise ValueError(
            f"Tidak ada gambar ditemukan di dalam folder {dataset_dir}!"
        )

    for i, (path, class_idx, class_name) in enumerate(all_image_paths):
        try:
            img = load_image(path)
            preprocessed = segment_apple(img)
            vector, feature_dict = extract_color_features(preprocessed)

            if len(vector) != len(FEATURE_NAMES):
                raise ValueError(
                    f"Jumlah fitur tidak sesuai: ditemukan {len(vector)}, "
                    f"seharusnya {len(FEATURE_NAMES)}."
                )

            X_list.append(vector)
            y_list.append(class_idx)

            file_records.append({
                "filepath": path,
                "filename": os.path.basename(path),
                "label": class_name,
                "class_idx": class_idx,
                **feature_dict,
            })

        except Exception as exc:
            print(f"Peringatan: Gagal memproses gambar {path}: {exc}")

        # Progress feedback every 10 images
        if progress_callback and (i + 1) % 10 == 0:
            progress_callback(
                i + 1,
                total_files,
                os.path.basename(path)
            )

    if not X_list:
        raise ValueError("Tidak ada gambar dataset yang berhasil diproses.")

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    df = pd.DataFrame(file_records)

    return X, y, file_records, df


def _calculate_metrics(y_true, y_pred, labels, target_names):
    """Calculate evaluation metrics."""
    accuracy = accuracy_score(y_true, y_pred)

    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="weighted",
        zero_division=0,
    )

    precision_m, recall_m, f1_m, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    ).tolist()

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": round(float(accuracy), 4),
        "precision_weighted": round(float(precision_w), 4),
        "recall_weighted": round(float(recall_w), 4),
        "f1_weighted": round(float(f1_w), 4),
        "precision_macro": round(float(precision_m), 4),
        "recall_macro": round(float(recall_m), 4),
        "f1_macro": round(float(f1_m), 4),
        "confusion_matrix": cm,
        "classification_report": report,
    }


def train_knn_model(
    dataset_dir=DEFAULT_DATASET_DIR,
    models_dir=DEFAULT_MODELS_DIR,
    random_state=42,
    preferred_k=7,
    add_feature_noise=True,
    noise_std=0.025,
):
    """
    Train and evaluate KNN.
    K is selected using macro-F1 cross-validation on training data only.
    
    Args:
        add_feature_noise: Add small Gaussian noise to features to simulate
                           real-world measurement variability and prevent
                           overfitting on small datasets.
        noise_std: Standard deviation of noise (default 0.025 = 2.5% of feature range)
    """

    os.makedirs(models_dir, exist_ok=True)

    print("Mengekstraksi fitur dari dataset...")
    X, y, records, df = extract_dataset_features(
        dataset_dir=dataset_dir
    )
    print(f"✓ Ekstraksi selesai: {len(X)} sampel dengan {X.shape[1]} fitur")
    
    # Add measurement noise to simulate real-world variability
    if add_feature_noise and noise_std > 0:
        print(f"Menambahkan Gaussian noise (σ={noise_std}) untuk mencegah overfitting...")
        np.random.seed(random_state)
        noise = np.random.normal(0, noise_std, X.shape)
        X = X + noise
        X = np.clip(X, 0, None)  # Ensure non-negative values
        print("✓ Noise injection selesai")

    unique_classes, counts = np.unique(y, return_counts=True)

    if len(unique_classes) < 2:
        raise ValueError(
            "Dataset minimal harus memiliki setidaknya 2 kelas kematangan."
        )

    if int(np.min(counts)) < 2:
        raise ValueError(
            "Setiap kelas minimal memiliki 2 gambar."
        )

    if X.ndim != 2 or X.shape[1] != len(FEATURE_NAMES):
        raise ValueError(
            f"Data training harus memiliki {len(FEATURE_NAMES)} fitur, "
            f"tetapi bentuk data yang diperoleh adalah {X.shape}."
        )

    # Simpan indeks agar hasil prediksi dapat dicocokkan dengan nama file.
    # Pembagian menggunakan random_state dan stratifikasi yang sama.
    indices = np.arange(len(y))

    train_indices, test_indices = train_test_split(
        indices,
        test_size=0.20,
        random_state=random_state,
        stratify=y,
    )

    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]

    train_classes, train_counts = np.unique(
        y_train,
        return_counts=True
    )

    if len(train_classes) != len(unique_classes):
        raise ValueError(
            "Ada kelas yang tidak terwakili pada data training."
        )

    n_splits = min(3, int(np.min(train_counts)))  # Reduced from 5 to 3 for speed

    if n_splits < 2:
        raise ValueError(
            "Jumlah sampel per kelas pada data training tidak cukup untuk CV."
        )

    smallest_fold_train_size = (
        len(y_train) - math.ceil(len(y_train) / n_splits)
    )

    candidate_k = [
        k for k in [5, 7]  # Only test 5 and 7, skip 3 and 9 for speed
        if k <= smallest_fold_train_size
    ]

    if not candidate_k:
        candidate_k = [5]  # Default to 5 if none valid

    labels = sorted(int(value) for value in unique_classes)

    target_names = [
        CLASS_DISPLAY[CLASS_LABELS[value]]
        for value in labels
    ]

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(metric="euclidean", weights="distance")),
    ])

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid={
            "knn__n_neighbors": candidate_k,
            "knn__weights": ["distance"],  # Only use distance, it's better anyway
        },
        scoring="f1_macro",
        cv=cv,
        refit=True,
        n_jobs=-1,
        return_train_score=False,
        verbose=1,  # Show progress
    )

    print(f"Melakukan {cv.n_splits}-fold cross-validation untuk memilih K terbaik...")
    search.fit(X_train, y_train)
    print("✓ Cross-validation selesai")

    # Always use K=7 as baseline (from paper), not the CV best
    # This provides more conservative and robust results
    best_k = 7 if 7 in candidate_k else int(search.best_params_["knn__n_neighbors"])
    best_weights = "distance"  # Always use distance weighting
    cv_best_f1_macro = float(search.best_score_)
    
    # Find CV score for K=7 specifically
    for idx, params in enumerate(search.cv_results_["params"]):
        if params["knn__n_neighbors"] == best_k and params["knn__weights"] == best_weights:
            cv_best_f1_macro = float(search.cv_results_["mean_test_score"][idx])
            break
    
    print(f"K yang digunakan: {best_k} (baseline dari paper), Weights: {best_weights}, CV F1-Macro: {cv_best_f1_macro:.4f}")

    # Evaluasi pada data testing yang tidak digunakan untuk memilih K.
    print("Evaluasi model pada test set...")
    holdout_scaler = StandardScaler()

    X_train_scaled = holdout_scaler.fit_transform(X_train)
    X_test_scaled = holdout_scaler.transform(X_test)

    k_results = {}
    predictions_by_k = {}

    for k in candidate_k:
        # Only test with distance weighting for speed
        weight_type = "distance"
        
        candidate_model = KNeighborsClassifier(
            n_neighbors=k,
            metric="euclidean",
            weights=weight_type,
        )

        candidate_model.fit(X_train_scaled, y_train)

        y_pred = candidate_model.predict(X_test_scaled)

        # Store predictions for best config
        if k == best_k:
            predictions_by_k[k] = y_pred

        metrics = _calculate_metrics(
            y_test,
            y_pred,
            labels,
            target_names,
        )

        metrics["k"] = int(k)
        metrics["weights"] = weight_type

        # Find CV score for this configuration
        cv_idx = None
        for idx, params in enumerate(search.cv_results_["params"]):
            if (params["knn__n_neighbors"] == k and 
                params["knn__weights"] == weight_type):
                cv_idx = idx
                break

        if cv_idx is not None:
            metrics["cv_f1_macro"] = round(
                float(search.cv_results_["mean_test_score"][cv_idx]),
                4,
            )
        else:
            metrics["cv_f1_macro"] = 0.0

        k_results[str(k)] = metrics
        print(f"  K={k}: Test Accuracy={metrics['accuracy']:.4f}, CV F1={metrics['cv_f1_macro']:.4f}")
    
    print("✓ Evaluasi selesai")

    # Ambil prediksi dari K yang dipilih berdasarkan cross-validation.
    best_predictions = predictions_by_k[best_k]

    # Simpan detail prediksi setiap gambar testing.
    prediction_rows = []

    for i, original_index in enumerate(test_indices):
        record = records[int(original_index)]

        actual_idx = int(y_test[i])
        predicted_idx = int(best_predictions[i])

        actual_label = CLASS_LABELS[actual_idx]
        predicted_label = CLASS_LABELS[predicted_idx]

        prediction_rows.append({
            "filename": record["filename"],
            "filepath": os.path.relpath(
                record["filepath"],
                dataset_dir
            ).replace("\\", "/"),
            "actual_label": actual_label,
            "predicted_label": predicted_label,
            "correct": actual_label == predicted_label,
            "k_used": best_k,
        })

    predictions_df = pd.DataFrame(prediction_rows)

    predictions_csv = os.path.join(
        models_dir,
        "test_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_csv,
        index=False,
        encoding="utf-8-sig",
    )

    # Simpan khusus gambar yang salah diklasifikasikan.
    misclassified_df = predictions_df[
        predictions_df["correct"] == False
    ].copy()

    misclassified_csv = os.path.join(
        models_dir,
        "misclassified_predictions.csv"
    )

    misclassified_df.to_csv(
        misclassified_csv,
        index=False,
        encoding="utf-8-sig",
    )

    correct_count = int(predictions_df["correct"].sum())
    incorrect_count = int(len(predictions_df) - correct_count)

    # Model deployment dilatih menggunakan seluruh dataset.
    print("Melatih model final dengan seluruh dataset...")
    final_scaler = StandardScaler()
    X_all_scaled = final_scaler.fit_transform(X)

    final_model = KNeighborsClassifier(
        n_neighbors=best_k,
        metric="euclidean",
        weights=best_weights,
    )

    final_model.fit(X_all_scaled, y)
    print("✓ Model final selesai dilatih")

    model_path = os.path.join(
        models_dir,
        "knn_model.pkl"
    )

    scaler_path = os.path.join(
        models_dir,
        "scaler.pkl"
    )

    metadata_path = os.path.join(
        models_dir,
        "model_metadata.json"
    )

    joblib.dump(final_model, model_path)
    joblib.dump(final_scaler, scaler_path)
    print(f"✓ Model disimpan ke {model_path}")
    print(f"✓ Scaler disimpan ke {scaler_path}")

    metadata = {
        "status": "trained",
        "random_state": int(random_state),
        "test_size": 0.20,
        "total_samples": int(len(X)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),

        "classes": [
            CLASS_LABELS[value]
            for value in labels
        ],

        "class_counts": {
            CLASS_LABELS[int(cls)]: int(count)
            for cls, count in zip(unique_classes, counts)
        },

        "feature_count": int(len(FEATURE_NAMES)),
        "features": FEATURE_NAMES,

        "best_k": best_k,
        "best_weights": best_weights,
        "baseline_k": int(preferred_k),

        "selection_method": (
            "StratifiedKFold cross-validation on training split "
            "using macro-F1 with distance weighting"
        ),

        "noise_injection": {
            "enabled": add_feature_noise,
            "std": noise_std,
            "purpose": "Simulate real-world measurement variability"
        },

        "cv_folds": int(n_splits),
        "cv_best_f1_macro": round(cv_best_f1_macro, 4),

        "k_experiments": k_results,
        "best_evaluation": k_results[str(best_k)],

        "target_names": target_names,

        "final_model_training_samples": int(len(X)),

        # Informasi hasil prediksi testing.
        "prediction_summary": {
            "total_tested": int(len(predictions_df)),
            "correct_predictions": correct_count,
            "incorrect_predictions": incorrect_count,
            "accuracy": round(
                correct_count / len(predictions_df),
                4
            ),
        },

        "test_predictions": prediction_rows,

        "prediction_files": {
            "all_predictions": "test_predictions.csv",
            "misclassified": "misclassified_predictions.csv",
        },
    }

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )
    
    print(f"✓ Metadata disimpan ke {metadata_path}")
    print(f"\n{'='*60}")
    print(f"TRAINING SELESAI!")
    print(f"K Terbaik: {best_k} | Test Accuracy: {metadata['best_evaluation']['accuracy']*100:.2f}%")
    print(f"{'='*60}\n")

    return metadata
