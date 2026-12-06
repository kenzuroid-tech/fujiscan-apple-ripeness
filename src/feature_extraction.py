"""
Feature Extraction Module for Fuji Apple Ripeness Classification.
Extracts exactly 12 normalized color features from the segmented apple:
6 mean RGB-HSV features, 3 HSV standard deviations, and 3 color percentages.
"""

import cv2
import numpy as np


FEATURE_NAMES = [
    "mean_r",
    "mean_g",
    "mean_b",
    "mean_h",
    "mean_s",
    "mean_v",
    "std_h",
    "std_s",
    "std_v",
    "red_percentage",
    "green_percentage",
    "yellow_percentage",
]


def extract_color_features(preprocessed_dict):
    """
    Extract exactly 12 features from the apple foreground.

    Expected input is the dictionary returned by segment_apple(), containing
    resized_bgr, resized_rgb, and mask.

    Returns:
        features_vector: numpy array with shape (12,)
        features_dict: dictionary containing the 12 named features
    """
    resized_bgr = preprocessed_dict["resized_bgr"]
    resized_rgb = preprocessed_dict["resized_rgb"]
    mask = preprocessed_dict["mask"]

    hsv = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2HSV)

    foreground = mask > 0
    if not np.any(foreground):
        foreground = np.ones(mask.shape, dtype=bool)

    # Pixel values are taken only from the segmented foreground.
    rgb_pixels = resized_rgb[foreground].astype(np.float32)
    hsv_pixels = hsv[foreground].astype(np.float32)

    r_pixels = rgb_pixels[:, 0]
    g_pixels = rgb_pixels[:, 1]
    b_pixels = rgb_pixels[:, 2]

    h_pixels = hsv_pixels[:, 0]
    s_pixels = hsv_pixels[:, 1]
    v_pixels = hsv_pixels[:, 2]

    # Mean RGB and HSV, normalized to [0, 1].
    mean_r = float(np.mean(r_pixels) / 255.0)
    mean_g = float(np.mean(g_pixels) / 255.0)
    mean_b = float(np.mean(b_pixels) / 255.0)
    mean_h = float(np.mean(h_pixels) / 179.0)
    mean_s = float(np.mean(s_pixels) / 255.0)
    mean_v = float(np.mean(v_pixels) / 255.0)

    # Standard deviation of HSV channels, normalized to [0, 1].
    std_h = float(np.std(h_pixels) / 179.0)
    std_s = float(np.std(s_pixels) / 255.0)
    std_v = float(np.std(v_pixels) / 255.0)

    # Ignore nearly gray and very dark pixels when estimating color portions.
    colorful_pixels = (s_pixels >= 40) & (v_pixels >= 40)
    total_colorful = int(np.count_nonzero(colorful_pixels))

    if total_colorful > 0:
        colorful_h = h_pixels[colorful_pixels]

        # OpenCV Hue range: 0-179. Red wraps around both ends of the range.
        red_count = np.count_nonzero(
            (colorful_h <= 10) | (colorful_h >= 170)
        )
        yellow_count = np.count_nonzero(
            (colorful_h >= 15) & (colorful_h <= 35)
        )
        green_count = np.count_nonzero(
            (colorful_h >= 36) & (colorful_h <= 85)
        )

        red_percentage = float(red_count / total_colorful)
        green_percentage = float(green_count / total_colorful)
        yellow_percentage = float(yellow_count / total_colorful)
    else:
        red_percentage = 0.0
        green_percentage = 0.0
        yellow_percentage = 0.0

    features_dict = {
        "mean_r": round(mean_r, 6),
        "mean_g": round(mean_g, 6),
        "mean_b": round(mean_b, 6),
        "mean_h": round(mean_h, 6),
        "mean_s": round(mean_s, 6),
        "mean_v": round(mean_v, 6),
        "std_h": round(std_h, 6),
        "std_s": round(std_s, 6),
        "std_v": round(std_v, 6),
        "red_percentage": round(red_percentage, 6),
        "green_percentage": round(green_percentage, 6),
        "yellow_percentage": round(yellow_percentage, 6),
    }

    features_vector = np.array(
        [features_dict[name] for name in FEATURE_NAMES],
        dtype=np.float32
    )

    return features_vector, features_dict
