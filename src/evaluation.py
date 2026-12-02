"""
Evaluation Module for Fuji Apple Ripeness Classification.
Computes evaluation metrics and generates visual charts for:
- Confusion Matrix Heatmap
- K-value Comparison Graph (K=3, 5, 7, 9)
- Class Distribution & Metrics Summary
"""

import os
import json
import io
import base64
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless web generation
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def get_model_evaluation(models_dir="models"):
    metadata_path = os.path.join(models_dir, "model_metadata.json")
    if not os.path.exists(metadata_path):
        return None

    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        return metadata
    except Exception as e:
        print(f"Error reading model metadata: {e}")
        return None


def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=130)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def generate_confusion_matrix_chart(cm_data, target_names):
    """
    Generate Confusion Matrix heatmap chart as base64 string.
    """
    cm_array = np.array(cm_data)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.set_theme(style="white")

    sns.heatmap(
        cm_array,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=target_names,
        yticklabels=target_names,
        cbar=True,
        ax=ax,
        annot_kws={"size": 14, "weight": "bold"}
    )

    ax.set_title("Confusion Matrix (Hold-out Test Set)", fontsize=14, pad=12, fontweight="bold", color="#1E2920")
    ax.set_xlabel("Prediksi Kelas", fontsize=11, labelpad=8, fontweight="bold", color="#5C6B5E")
    ax.set_ylabel("Kelas Sebenarnya (True)", fontsize=11, labelpad=8, fontweight="bold", color="#5C6B5E")
    fig.tight_layout()

    return fig_to_base64(fig)


def generate_k_comparison_chart(k_experiments):
    """
    Generate K Comparison Line chart (Accuracy & F1-Score for K=3, 5, 7, 9).
    """
    k_vals = []
    accuracies = []
    f1_scores = []

    for k_str, data in sorted(k_experiments.items(), key=lambda x: int(x[0])):
        k_vals.append(f"K={k_str}")
        accuracies.append(data["accuracy"] * 100)
        f1_scores.append(data["f1_weighted"] * 100)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x_indices = np.arange(len(k_vals))
    width = 0.35

    bar1 = ax.bar(x_indices - width/2, accuracies, width, label="Akurasi (%)", color="#3A6B35", alpha=0.92)
    bar2 = ax.bar(x_indices + width/2, f1_scores, width, label="F1-Score (%)", color="#84B07A", alpha=0.92)

    ax.set_title("Perbandingan Performa Nilai K (K-Nearest Neighbor)", fontsize=13, pad=12, fontweight="bold", color="#1E2920")
    ax.set_xlabel("Nilai K", fontsize=11, labelpad=8, fontweight="bold", color="#5C6B5E")
    ax.set_ylabel("Skor Persentase (%)", fontsize=11, labelpad=8, fontweight="bold", color="#5C6B5E")
    ax.set_xticks(x_indices)
    ax.set_xticklabels(k_vals, fontweight="bold")
    ax.set_ylim(0, 110)
    ax.legend(frameon=True, loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # Annotate values on top of bars
    for bar in bar1:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 1.5, f"{yval:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    for bar in bar2:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 1.5, f"{yval:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.tight_layout()
    return fig_to_base64(fig)
