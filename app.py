"""
FujiScan - Fuji Apple Ripeness Classification Web PWA Server.
Flask application exposing REST API for:
- Preprocessing & 6 RGB-HSV Feature Extraction
- KNN Classification
- Dataset Management
- Model Retraining & Evaluation Visualizations
- Classification History (SQLite)
"""

import os
import sys
import glob
import base64
import cv2
from flask import Flask, render_template, request, jsonify, send_from_directory, make_response
from werkzeug.utils import secure_filename

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.classification import AppleRipenessClassifier
from src.model_training import train_knn_model, DEFAULT_DATASET_DIR, DEFAULT_MODELS_DIR, CLASS_LABELS
from src.database import HistoryDatabase, DEFAULT_DB_PATH
from src.evaluation import get_model_evaluation, generate_confusion_matrix_chart, generate_k_comparison_chart
from src.plot_analysis import get_plot_samples_and_charts

app = Flask(
    __name__,
    static_folder="static",
    template_folder="templates"
)

# Configuration
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

# Instantiate Services
classifier = AppleRipenessClassifier(models_dir=DEFAULT_MODELS_DIR)
db = HistoryDatabase(db_path=DEFAULT_DB_PATH)


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def np_image_to_base64(img_rgb, format="PNG"):
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR) if len(img_rgb.shape) == 3 and img_rgb.shape[2] == 3 else img_rgb
    _, buffer = cv2.imencode(f".{format.lower()}", img_bgr)
    return base64.b64encode(buffer).decode("utf-8")


# ======================== WEB ROUTE ========================
@app.route("/")
def index():
    resp = make_response(render_template("index.html"))
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


# ======================== DASHBOARD API ========================
@app.route("/api/dashboard", methods=["GET"])
def get_dashboard_data():
    classes = ["mentah", "setengah_matang", "matang"]
    counts = {}
    total = 0

    for cls in classes:
        folder = os.path.join(DEFAULT_DATASET_DIR, cls)
        if os.path.exists(folder):
            c = len([f for f in os.listdir(folder) if allowed_file(f)])
        else:
            c = 0
        counts[cls] = c
        total += c

    eval_data = get_model_evaluation(models_dir=DEFAULT_MODELS_DIR)
    is_trained = classifier.is_model_loaded() and eval_data is not None

    model_info = {
        "is_trained": is_trained,
        "best_k": eval_data["best_k"] if eval_data else None,
        "accuracy": eval_data["best_evaluation"]["accuracy"] if eval_data else None
    }

    return jsonify({
        "status": "success",
        "dataset": {
            "total": total,
            **counts
        },
        "model": model_info
    })


# ======================== CLASSIFY API ========================
@app.route("/api/classify", methods=["POST"])
def classify_apple():
    if "image" not in request.files:
        return jsonify({"status": "error", "message": "File gambar tidak ditemukan dalam request."}), 400

    file = request.files["image"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"status": "error", "message": "Format file tidak didukung (gunakan JPG, JPEG, atau PNG)."}), 400

    try:
        filename = secure_filename(file.filename)
        img_bytes = file.read()

        # Run Prediction Pipeline
        result = classifier.predict_image(img_bytes)

        # Generate Base64 previews for UI
        preprocessed = result["preprocessed"]
        mask_base64 = np_image_to_base64(preprocessed["mask"])
        segmented_base64 = np_image_to_base64(preprocessed["segmented_rgb"])

        # Create small thumbnail for history
        thumb_rgb = cv2.resize(preprocessed["resized_rgb"], (80, 80))
        thumbnail_base64 = np_image_to_base64(thumb_rgb, format="JPEG")

        # Save to SQLite History
        db.add_history(
            filename=filename,
            prediction=result["prediction_label"],
            confidence=result["confidence"],
            probabilities=result["probabilities"],
            features=result["features_dict"],
            thumbnail_base64=thumbnail_base64,
            warning=result["warning"]
        )

        return jsonify({
            "status": "success",
            "data": {
                "filename": filename,
                "prediction_label": result["prediction_label"],
                "prediction_display": result["prediction_display"],
                "confidence": result["confidence"],
                "probabilities": result["probabilities"],
                "features_dict": result["features_dict"],
                "description": result["description"],
                "warning": result["warning"],
                "fallback_used": result["fallback_used"],
                "mask_base64": mask_base64,
                "segmented_base64": segmented_base64
            }
        })
    except Exception as e:
        return jsonify({"status": "error", "message": f"Gagal memproses gambar: {str(e)}"}), 500


# ======================== DATASET API ========================
@app.route("/api/dataset/list", methods=["GET"])
def list_dataset():
    category = request.args.get("category", "mentah")
    if category not in ["mentah", "setengah_matang", "matang"]:
        return jsonify({"status": "error", "message": "Kategori tidak valid."}), 400

    folder = os.path.join(DEFAULT_DATASET_DIR, category)
    if not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)

    files = [f for f in os.listdir(folder) if allowed_file(f)]
    images = []
    for f in sorted(files):
        path = os.path.join(folder, f)
        images.append({
            "filename": f,
            "size": os.path.getsize(path)
        })

    return jsonify({"status": "success", "category": category, "images": images})


@app.route("/api/dataset/image/<category>/<path:filename>", methods=["GET"])
def get_dataset_image(category, filename):
    if category not in ["mentah", "setengah_matang", "matang"]:
        return jsonify({"status": "error", "message": "Kategori tidak valid."}), 400

    clean_fn = os.path.basename(filename)
    folder = os.path.join(DEFAULT_DATASET_DIR, category)
    file_path = os.path.join(folder, clean_fn)
    if not os.path.exists(file_path):
        return jsonify({"status": "error", "message": "File tidak ditemukan."}), 404

    return send_from_directory(folder, clean_fn)


@app.route("/api/dataset/upload", methods=["POST"])
def upload_dataset_image():
    category = request.form.get("category", "mentah")
    if category not in ["mentah", "setengah_matang", "matang"]:
        return jsonify({"status": "error", "message": "Kategori tidak valid."}), 400

    target_dir = os.path.join(DEFAULT_DATASET_DIR, category)
    os.makedirs(target_dir, exist_ok=True)

    uploaded_files = request.files.getlist("files")
    if not uploaded_files:
        return jsonify({"status": "error", "message": "Tidak ada file yang diunggah."}), 400

    saved_count = 0
    for file in uploaded_files:
        if file and allowed_file(file.filename):
            fn = secure_filename(file.filename)
            file.save(os.path.join(target_dir, fn))
            saved_count += 1

    return jsonify({
        "status": "success",
        "message": f"Berhasil mengunggah {saved_count} gambar ke kategori {category}."
    })


@app.route("/api/dataset/delete", methods=["DELETE"])
def delete_dataset_image():
    category = request.args.get("category")
    filename = request.args.get("filename")

    if not category or not filename:
        return jsonify({"status": "error", "message": "Parameter tidak lengkap."}), 400

    if category not in ["mentah", "setengah_matang", "matang"]:
        return jsonify({"status": "error", "message": "Kategori tidak valid."}), 400

    clean_fn = os.path.basename(filename)
    path = os.path.join(DEFAULT_DATASET_DIR, category, clean_fn)

    if os.path.exists(path):
        os.remove(path)
        return jsonify({"status": "success", "message": f"File {filename} berhasil dihapus."})
    else:
        return jsonify({"status": "error", "message": "File tidak ditemukan."}), 404


# ======================== MODEL TRAINING & EVALUATION API ========================
@app.route("/api/train", methods=["POST"])
def retrain_model():
    try:
        # Get parameters from request (optional) - support both JSON and form data
        if request.is_json:
            data = request.get_json() or {}
        else:
            data = {}
        
        noise_enabled = data.get("add_noise", True)
        noise_std = data.get("noise_std", 0.025)  # 2.5% noise - increased for better effect
        
        eval_result = train_knn_model(
            dataset_dir=DEFAULT_DATASET_DIR,
            models_dir=DEFAULT_MODELS_DIR,
            random_state=42,
            preferred_k=7,
            add_feature_noise=noise_enabled,
            noise_std=noise_std,
        )
        classifier.load_model()
        return jsonify({"status": "success", "data": eval_result})
    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        print(f"Training error: {error_detail}")
        return jsonify({"status": "error", "message": str(e), "detail": error_detail}), 500


@app.route("/api/evaluation", methods=["GET"])
def get_evaluation():
    eval_data = get_model_evaluation(models_dir=DEFAULT_MODELS_DIR)
    if not eval_data:
        return jsonify({"status": "error", "message": "Model belum dilatih."}), 404

    cm_img = None
    k_comp_img = None

    try:
        best_eval = eval_data.get("best_evaluation", {})
        cm = best_eval.get("confusion_matrix")
        target_names = eval_data.get("target_names", ["Mentah", "Setengah Matang", "Matang"])
        if cm:
            cm_img = generate_confusion_matrix_chart(cm, target_names)

        k_exp = eval_data.get("k_experiments")
        if k_exp:
            k_comp_img = generate_k_comparison_chart(k_exp)
    except Exception as e:
        print(f"Chart generation error: {e}")

    return jsonify({
        "status": "success",
        "evaluation": eval_data,
        "confusion_matrix_img": cm_img,
        "k_comparison_img": k_comp_img
    })


@app.route("/api/dataset/plot-samples", methods=["GET"])
def get_dataset_plot_samples():
    try:
        plot_data = get_plot_samples_and_charts(
            dataset_dir=DEFAULT_DATASET_DIR,
            models_dir=DEFAULT_MODELS_DIR,
            top_n=3,
        )
        return jsonify({
            "status": "success",
            **plot_data,
        })
    except Exception as e:
        return jsonify({"status": "error", "message": f"Gagal membuat grafik plot: {str(e)}"}), 500


# ======================== HISTORY API ========================
@app.route("/api/history", methods=["GET"])
def get_history():
    rows = db.get_all_history(limit=100)
    return jsonify({"status": "success", "history": rows})


@app.route("/api/history/<int:entry_id>", methods=["DELETE"])
def delete_history_item(entry_id):
    success = db.delete_history(entry_id)
    if success:
        return jsonify({"status": "success", "message": "Riwayat berhasil dihapus."})
    return jsonify({"status": "error", "message": "Riwayat tidak ditemukan."}), 404


@app.route("/api/history/clear", methods=["DELETE"])
def clear_history():
    db.clear_all_history()
    return jsonify({"status": "success", "message": "Seluruh riwayat berhasil dibersihkan."})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
