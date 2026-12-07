"""
Plot & Representative Sample Analysis Module for Fuji Apple Ripeness Classification.
Selects the top 3 most vivid ("warna paling mencolok") and smoothest ("muluss")
apple images from each ripeness label (mentah, setengah_matang, matang) and
generates Matplotlib plot visualizations of their color features.
"""

import os
import json
import hashlib
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.preprocessing import load_image, segment_apple
from src.feature_extraction import extract_color_features
from src.evaluation import fig_to_base64


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ORDERED_LABELS = ["mentah", "setengah_matang", "matang"]
LABEL_DISPLAY = {
    "mentah": "Mentah",
    "setengah_matang": "Setengah Matang",
    "matang": "Matang",
}
LABEL_CODES = {
    "mentah": "M",
    "setengah_matang": "SM",
    "matang": "Mt",
}
LABEL_COLORS = {
    "mentah": "#3F7D20",
    "setengah_matang": "#D97706",
    "matang": "#B91C1C",
}


def _compute_dataset_signature(dataset_dir):
    """Compute a fast signature based on filenames, sizes, and mtimes."""
    entries = []
    for label in ORDERED_LABELS:
        folder = os.path.join(dataset_dir, label)
        if not os.path.exists(folder):
            continue
        for fname in sorted(os.listdir(folder)):
            ext = os.path.splitext(fname)[1].lower()
            if ext in VALID_EXTENSIONS:
                fpath = os.path.join(folder, fname)
                if os.path.isfile(fpath):
                    stat = os.stat(fpath)
                    entries.append(f"{label}/{fname}:{stat.st_size}:{int(stat.st_mtime)}")
    raw = "|".join(entries).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _minmax_norm(values):
    """Normalize a list of floats to [0, 1]. Returns 1.0 if all equal."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    vmin = float(np.min(arr))
    vmax = float(np.max(arr))
    if vmax - vmin < 1e-9:
        return np.ones_like(arr)
    return (arr - vmin) / (vmax - vmin)


def _analyze_single_image(image_path, label):
    """
    Analyze a single dataset image for color vividness, surface smoothness,
    and segmentation shape quality.
    """
    img_bgr = load_image(image_path)
    orig_h, orig_w = img_bgr.shape[:2]
    preprocessed = segment_apple(img_bgr)
    _, feat = extract_color_features(preprocessed)

    resized_bgr = preprocessed["resized_bgr"]
    resized_rgb = preprocessed["resized_rgb"]
    mask = preprocessed["mask"]
    fallback_used = bool(preprocessed["fallback_used"])
    fg_ratio = float(preprocessed["foreground_ratio"])

    fg = mask > 0
    if not np.any(fg):
        fg = np.ones(mask.shape, dtype=bool)

    # ---- 1. Color Vividness (Mencolok) ----
    rgb_fg = resized_rgb[fg].astype(np.float32)
    r_fg, g_fg, b_fg = rgb_fg[:, 0], rgb_fg[:, 1], rgb_fg[:, 2]
    rg = r_fg - g_fg
    yb = 0.5 * (r_fg + g_fg) - b_fg
    colorfulness = float(
        np.sqrt(np.std(rg) ** 2 + np.std(yb) ** 2)
        + 0.3 * np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2)
    ) / 255.0

    # Ideal brightness centered around 0.62 (avoid dark/underexposed or blown-out white)
    mean_v = feat["mean_v"]
    brightness_quality = max(0.0, 1.0 - abs(mean_v - 0.62) / 0.45)

    # Label-specific color purity
    if label == "mentah":
        green_dom = max(0.0, feat["mean_g"] - feat["mean_r"])
        label_purity = (
            0.50 * feat["green_percentage"]
            + 0.30 * min(1.0, green_dom * 3.0)
            + 0.20 * feat["mean_s"]
            - 0.35 * feat["red_percentage"]
        )
    elif label == "setengah_matang":
        # Transition apple: vivid yellow/orange + balanced red & green
        warm_mix = min(feat["red_percentage"], feat["green_percentage"] + feat["yellow_percentage"])
        label_purity = (
            0.40 * feat["yellow_percentage"]
            + 0.30 * min(1.0, warm_mix * 2.5)
            + 0.30 * feat["mean_s"]
        )
    else:  # matang
        red_dom = max(0.0, feat["mean_r"] - feat["mean_g"])
        label_purity = (
            0.50 * feat["red_percentage"]
            + 0.30 * min(1.0, red_dom * 3.0)
            + 0.20 * feat["mean_s"]
            - 0.35 * feat["green_percentage"]
        )

    raw_vivid = (
        0.45 * label_purity
        + 0.30 * feat["mean_s"]
        + 0.15 * min(1.0, colorfulness * 2.0)
        + 0.10 * brightness_quality
    )

    # ---- 2. Surface Smoothness (Mulus) ----
    # Erode mask to inspect interior skin only (ignore outer contour boundary)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    eroded = cv2.erode(mask, kernel, iterations=1)
    interior = eroded > 0
    if np.count_nonzero(interior) < 200:
        interior = fg

    gray = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY)
    # Apply tiny 3x3 blur only to suppress JPEG compression blocking before measuring blemishes/texture
    gray_f = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float64)

    lap = cv2.Laplacian(gray_f, cv2.CV_64F, ksize=3)
    lap_energy = float(np.mean(np.abs(lap[interior])))

    gx = cv2.Sobel(gray_f, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)
    mean_grad = float(np.mean(grad_mag[interior]))

    # Blemish / dark spot check in CIE L* channel
    lab = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2LAB)
    l_int = lab[:, :, 0][interior].astype(np.float32)
    l_median = float(np.median(l_int))
    dark_spot_ratio = float(np.mean(l_int < (l_median - 32.0)))

    raw_roughness = (
        0.40 * lap_energy
        + 0.30 * mean_grad
        + 0.20 * (feat["std_v"] * 100.0)
        + 0.10 * (dark_spot_ratio * 100.0)
    )

    # ---- 3. Shape & Framing Cleanliness ----
    contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    circularity = 0.0
    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        perim = cv2.arcLength(largest, True)
        if perim > 0:
            circularity = float(min(1.0, (4.0 * np.pi * area) / (perim ** 2)))

    # Penalize cropped apples touching image borders excessively
    h, w = mask.shape
    border_fg = (
        np.count_nonzero(mask[0, :])
        + np.count_nonzero(mask[-1, :])
        + np.count_nonzero(mask[:, 0])
        + np.count_nonzero(mask[:, -1])
    )
    border_touch_ratio = border_fg / float(2 * (h + w))

    # Ideal foreground ratio around 0.25 - 0.72
    if 0.22 <= fg_ratio <= 0.75:
        size_score = 1.0
    elif fg_ratio < 0.22:
        size_score = max(0.0, fg_ratio / 0.22)
    else:
        size_score = max(0.0, 1.0 - (fg_ratio - 0.75) / 0.25)

    # Rotation-invariant foreground HSV histogram for near-duplicate detection
    hsv_img = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv_img], [0], mask, [24], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv_img], [1], mask, [8], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv_img], [2], mask, [8], [0, 256]).flatten()
    hsv_sig = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
    sig_norm = float(np.linalg.norm(hsv_sig))
    if sig_norm > 0:
        hsv_sig = hsv_sig / sig_norm

    res_score = min(1.0, min(orig_h, orig_w) / 200.0)

    shape_score = (
        0.38 * circularity
        + 0.30 * size_score
        + 0.17 * max(0.0, 1.0 - border_touch_ratio * 4.0)
        + 0.15 * res_score
    )
    if fallback_used:
        shape_score *= 0.35

    return {
        "filename": os.path.basename(image_path),
        "label": label,
        "label_display": LABEL_DISPLAY[label],
        "features": feat,
        "hsv_sig": [round(float(x), 5) for x in hsv_sig],
        "raw_vivid": float(raw_vivid),
        "raw_roughness": float(raw_roughness),
        "shape_score": float(shape_score),
        "fallback_used": fallback_used,
        "foreground_ratio": round(fg_ratio, 4),
        "circularity": round(circularity, 4),
    }


def _score_and_select_per_class(records, top_n=3):
    """
    Normalize vividness and smoothness within each class and select top_n images.
    """
    by_label = {label: [] for label in ORDERED_LABELS}
    for rec in records:
        if rec["label"] in by_label:
            by_label[rec["label"]].append(rec)

    selected = {}
    for label in ORDERED_LABELS:
        items = by_label[label]
        if not items:
            selected[label] = []
            continue

        vivid_norm = _minmax_norm([x["raw_vivid"] for x in items])
        rough_norm = _minmax_norm([x["raw_roughness"] for x in items])
        smooth_norm = 1.0 - rough_norm

        for idx, item in enumerate(items):
            v_score = float(vivid_norm[idx])
            s_score = float(smooth_norm[idx])
            sh_score = float(item["shape_score"])
            total = 0.45 * v_score + 0.40 * s_score + 0.15 * sh_score

            item["vivid_score"] = round(v_score * 100.0, 1)
            item["smooth_score"] = round(s_score * 100.0, 1)
            item["total_score"] = round(total * 100.0, 1)

        # Sort descending by total_score, fallback_used=False first
        ranked = sorted(
            items,
            key=lambda x: (not x["fallback_used"], x["total_score"]),
            reverse=True,
        )

        # Pick top_n visually distinct apples (skip rotated/flipped near-duplicates)
        top_items = []
        deferred = []
        for cand in ranked:
            if len(top_items) >= top_n:
                break
            is_dup = False
            cand_sig = np.asarray(cand.get("hsv_sig", []), dtype=np.float32)
            cand_feat = np.array([
                cand["features"]["mean_r"], cand["features"]["mean_g"], cand["features"]["mean_b"],
                cand["features"]["mean_h"], cand["features"]["mean_s"], cand["features"]["mean_v"],
                cand["features"]["std_h"], cand["features"]["std_s"], cand["features"]["std_v"],
            ], dtype=np.float32)
            for chosen in top_items:
                chosen_sig = np.asarray(chosen.get("hsv_sig", []), dtype=np.float32)
                chosen_feat = np.array([
                    chosen["features"]["mean_r"], chosen["features"]["mean_g"], chosen["features"]["mean_b"],
                    chosen["features"]["mean_h"], chosen["features"]["mean_s"], chosen["features"]["mean_v"],
                    chosen["features"]["std_h"], chosen["features"]["std_s"], chosen["features"]["std_v"],
                ], dtype=np.float32)
                cos_sim = float(np.dot(cand_sig, chosen_sig)) if cand_sig.size and chosen_sig.size else 0.0
                feat_dist = float(np.linalg.norm(cand_feat - chosen_feat))
                if cos_sim > 0.988 or feat_dist < 0.025:
                    is_dup = True
                    break
            if is_dup:
                deferred.append(cand)
            else:
                top_items.append(cand)

        while len(top_items) < top_n and deferred:
            top_items.append(deferred.pop(0))

        code_prefix = LABEL_CODES[label]
        for rank_idx, item in enumerate(top_items, start=1):
            item["plot_code"] = f"{code_prefix}{rank_idx}"
            item["rank"] = rank_idx
        selected[label] = top_items

    return selected


def generate_color_scatter_plot(all_records, selected_by_label):
    """
    Generate Scatter Plot of dataset color distribution (Mean Red vs Mean Green)
    highlighting the 3 selected vivid & smooth samples from each label.
    """
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FAFBF9")

    for label in ORDERED_LABELS:
        cls_items = [r for r in all_records if r["label"] == label]
        if not cls_items:
            continue
        xs = [r["features"]["mean_r"] for r in cls_items]
        ys = [r["features"]["mean_g"] for r in cls_items]
        ax.scatter(
            xs,
            ys,
            c=LABEL_COLORS[label],
            alpha=0.32,
            s=42,
            edgecolors="none",
            label=f"{LABEL_DISPLAY[label]} (Dataset)",
        )

    # Highlight the 3 selected samples per label
    for label in ORDERED_LABELS:
        sel = selected_by_label.get(label, [])
        if not sel:
            continue
        xs = [r["features"]["mean_r"] for r in sel]
        ys = [r["features"]["mean_g"] for r in sel]
        ax.scatter(
            xs,
            ys,
            c=LABEL_COLORS[label],
            s=190,
            marker="*",
            edgecolors="#1E2920",
            linewidths=1.1,
            zorder=5,
            label=f"Top 3 {LABEL_DISPLAY[label]}",
        )
        for r in sel:
            ax.annotate(
                r["plot_code"],
                (r["features"]["mean_r"], r["features"]["mean_g"]),
                textcoords="offset points",
                xytext=(6, 6),
                fontsize=8.5,
                fontweight="bold",
                color="#1E2920",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=LABEL_COLORS[label], alpha=0.88),
                zorder=6,
            )

    ax.set_title(
        "Plot Sebaran Fitur Warna RGB (Mean Red vs Mean Green)",
        fontsize=12.5,
        fontweight="bold",
        color="#1E2920",
        pad=12,
    )
    ax.set_xlabel("Mean Red (Ternormalisasi 0–1)", fontsize=10.5, fontweight="bold", color="#5C6B5E")
    ax.set_ylabel("Mean Green (Ternormalisasi 0–1)", fontsize=10.5, fontweight="bold", color="#5C6B5E")
    ax.grid(True, linestyle="--", alpha=0.35, color="#94A396")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        fontsize=8,
        frameon=True,
        ncol=3,
    )
    fig.tight_layout()

    return fig_to_base64(fig)


def generate_selected_profile_plot(selected_by_label):
    """
    Generate line/marker profile plot comparing color percentages & RGB-HSV features
    across the 9 selected samples (M1..M3, SM1..SM3, Mt1..Mt3).
    """
    ordered_samples = []
    for label in ORDERED_LABELS:
        ordered_samples.extend(selected_by_label.get(label, []))

    if not ordered_samples:
        return None

    codes = [s["plot_code"] for s in ordered_samples]
    x = np.arange(len(codes))

    red_pct = [s["features"]["red_percentage"] * 100.0 for s in ordered_samples]
    yellow_pct = [s["features"]["yellow_percentage"] * 100.0 for s in ordered_samples]
    green_pct = [s["features"]["green_percentage"] * 100.0 for s in ordered_samples]
    sat_pct = [s["features"]["mean_s"] * 100.0 for s in ordered_samples]
    smooth_pct = [s["smooth_score"] for s in ordered_samples]

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FAFBF9")

    # Background shading for the 3 label zones
    idx = 0
    zone_styles = [
        ("mentah", "#EBF5E5"),
        ("setengah_matang", "#FEF3C7"),
        ("matang", "#FEE2E2"),
    ]
    for label, bg_color in zone_styles:
        count = len(selected_by_label.get(label, []))
        if count > 0:
            ax.axvspan(idx - 0.45, idx + count - 0.55, color=bg_color, alpha=0.55, zorder=0)
            ax.text(
                idx + (count - 1) / 2.0,
                104,
                LABEL_DISPLAY[label],
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color=LABEL_COLORS[label],
            )
            idx += count

    ax.plot(x, green_pct, marker="o", linewidth=2.3, markersize=7, color="#3F7D20", label="Area Hijau (%)")
    ax.plot(x, yellow_pct, marker="s", linewidth=2.3, markersize=6.5, color="#D97706", label="Area Kuning (%)")
    ax.plot(x, red_pct, marker="^", linewidth=2.3, markersize=7.5, color="#B91C1C", label="Area Merah (%)")
    ax.plot(x, sat_pct, marker="D", linewidth=1.8, linestyle="--", markersize=5.5, color="#2563EB", label="Saturasi / Mencolok (%)")
    ax.plot(x, smooth_pct, marker="*", linewidth=1.8, linestyle=":", markersize=8, color="#1E2920", label="Kehalusan / Mulus (%)")

    ax.set_xticks(x)
    ax.set_xticklabels(codes, fontweight="bold", fontsize=9.5, color="#1E2920")
    ax.set_ylim(-4, 114)
    ax.set_ylabel("Persentase / Skor (%)", fontsize=10.5, fontweight="bold", color="#5C6B5E")
    ax.set_xlabel("Sampel Terpilih per Label (M=Mentah, SM=Setengah Matang, Mt=Matang)", fontsize=9.5, fontweight="bold", color="#5C6B5E")
    ax.set_title(
        "Grafik Plot Profil Warna & Kehalusan (3 Sampel Terbaik / Label)",
        fontsize=12.5,
        fontweight="bold",
        color="#1E2920",
        pad=18,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A396")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        fontsize=8,
        frameon=True,
        ncol=3,
    )
    fig.tight_layout()

    return fig_to_base64(fig)


def get_plot_samples_and_charts(dataset_dir, models_dir="models", top_n=3):
    """
    Compute (or load cached) analysis of all dataset images, select top_n vivid & smooth
    samples per label, and generate plot charts as base64 PNG strings.
    """
    os.makedirs(models_dir, exist_ok=True)
    cache_path = os.path.join(models_dir, "plot_samples_cache.json")
    signature = "v2:" + _compute_dataset_signature(dataset_dir)

    records = None
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("signature") == signature and cached.get("records"):
                records = cached["records"]
        except Exception:
            records = None

    if records is None:
        records = []
        for label in ORDERED_LABELS:
            folder = os.path.join(dataset_dir, label)
            if not os.path.exists(folder):
                continue
            for fname in sorted(os.listdir(folder)):
                ext = os.path.splitext(fname)[1].lower()
                if ext not in VALID_EXTENSIONS:
                    continue
                fpath = os.path.join(folder, fname)
                if not os.path.isfile(fpath):
                    continue
                try:
                    rec = _analyze_single_image(fpath, label)
                    records.append(rec)
                except Exception as exc:
                    print(f"Plot analysis warning for {fpath}: {exc}")

        try:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump({"signature": signature, "records": records}, f, indent=2)
        except Exception as exc:
            print(f"Warning writing plot cache: {exc}")

    if not records:
        raise ValueError("Tidak ada gambar valid di folder dataset untuk di-plot.")

    selected_by_label = _score_and_select_per_class(records, top_n=top_n)
    scatter_img = generate_color_scatter_plot(records, selected_by_label)
    profile_img = generate_selected_profile_plot(selected_by_label)

    # Strip internal signature vectors before returning API payload
    clean_samples = {}
    for label, items in selected_by_label.items():
        clean_samples[label] = [
            {k: v for k, v in item.items() if k != "hsv_sig"}
            for item in items
        ]

    # Summary counts
    class_totals = {
        label: len([r for r in records if r["label"] == label])
        for label in ORDERED_LABELS
    }

    return {
        "total_analyzed": len(records),
        "class_totals": class_totals,
        "samples": clean_samples,
        "scatter_plot_img": scatter_img,
        "profile_plot_img": profile_img,
    }
