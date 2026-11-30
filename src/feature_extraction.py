"""
Feature Extraction Module for Fuji Apple Ripeness Classification.
Extracts 6 normalized color features: Mean R, Mean G, Mean B, Mean H, Mean S, Mean V
strictly on the segmented apple foreground region.
"""

import cv2
import numpy as np


FEATURE_NAMES = [
    "mean_r",
    "mean_g",
    "mean_b",
    "mean_h",
    "mean_s",
    "mean_v"
]


def extract_color_features(preprocessed_dict):
    """
    Extract 6 normalized color features from the preprocessed dictionary.

    Args:
        preprocessed_dict (dict): Output from segment_apple containing:
            - 'resized_bgr': np.ndarray
            - 'resized_rgb': np.ndarray
            - 'mask': np.ndarray

    Returns:
        tuple: (features_vector: np.ndarray shape (6,), features_dict: dict)
    """
    resized_bgr = preprocessed_dict["resized_bgr"]
    resized_rgb = preprocessed_dict["resized_rgb"]
    mask = preprocessed_dict["mask"]

    # Convert BGR to HSV
    hsv = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2HSV)

    # Boolean mask for foreground apple pixels
    fg_indices = mask > 0

    if not np.any(fg_indices):
        # Fallback if no foreground pixels (safe guard)
        fg_indices = np.ones(mask.shape, dtype=bool)

    # Extract channel values for foreground pixels only
    r_pixels = resized_rgb[:, :, 0][fg_indices]
    g_pixels = resized_rgb[:, :, 1][fg_indices]
    b_pixels = resized_rgb[:, :, 2][fg_indices]

    h_pixels = hsv[:, :, 0][fg_indices]
    s_pixels = hsv[:, :, 1][fg_indices]
    v_pixels = hsv[:, :, 2][fg_indices]

    # Calculate means and normalize to range [0, 1]
    # R, G, B in [0, 255] -> divide by 255.0
    mean_r = float(np.mean(r_pixels) / 255.0)
    mean_g = float(np.mean(g_pixels) / 255.0)
    mean_b = float(np.mean(b_pixels) / 255.0)

    # In OpenCV, Hue is in range [0, 179] -> divide by 179.0
    # Saturation and Value are in [0, 255] -> divide by 255.0
    mean_h = float(np.mean(h_pixels) / 179.0)
    mean_s = float(np.mean(s_pixels) / 255.0)
    mean_v = float(np.mean(v_pixels) / 255.0)

    features_dict = {
        "mean_r": round(mean_r, 4),
        "mean_g": round(mean_g, 4),
        "mean_b": round(mean_b, 4),
        "mean_h": round(mean_h, 4),
        "mean_s": round(mean_s, 4),
        "mean_v": round(mean_v, 4)
    }

    features_vector = np.array([
        mean_r,
        mean_g,
        mean_b,
        mean_h,
        mean_s,
        mean_v
    ], dtype=np.float32)

    return features_vector, features_dict
