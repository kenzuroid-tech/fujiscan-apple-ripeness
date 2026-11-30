"""
Preprocessing Module for Fuji Apple Ripeness Classification.
Handles image loading, resizing, background segmentation, and fallback mechanisms.
"""

import os
import cv2
import numpy as np


def load_image(image_path_or_bytes):
    """
    Safely load an image from file path (handling Windows UTF-8/special paths) or byte buffer.
    Returns image in BGR format.
    """
    if isinstance(image_path_or_bytes, (bytes, bytearray)):
        nparr = np.frombuffer(image_path_or_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return img
    elif isinstance(image_path_or_bytes, str):
        if not os.path.exists(image_path_or_bytes):
            raise FileNotFoundError(f"File not found: {image_path_or_bytes}")
        # Using np.fromfile + imdecode to avoid Windows path encoding issues
        with open(image_path_or_bytes, "rb") as f:
            bytes_data = bytearray(f.read())
        nparr = np.asarray(bytes_data, dtype=np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return img
    elif isinstance(image_path_or_bytes, np.ndarray):
        return image_path_or_bytes
    else:
        raise ValueError("Unsupported image input type.")


def resize_image(image, target_size=(300, 300)):
    """
    Resize image to target dimensions while maintaining smooth interpolation.
    """
    if image is None:
        raise ValueError("Image is None in resize_image.")
    return cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)


def segment_apple(image_bgr, target_size=(300, 300)):
    """
    Segment the apple from background using Otsu thresholding + color contrast + contour filtering.
    Includes a graceful fallback mechanism if segmentation fails or contour is outside realistic fruit bounds.

    Returns:
        dict: {
            "original_rgb": np.ndarray,
            "resized_bgr": np.ndarray,
            "resized_rgb": np.ndarray,
            "mask": np.ndarray (binary 0 or 255),
            "segmented_rgb": np.ndarray (foreground with black background),
            "fallback_used": bool,
            "warning": str or None,
            "foreground_ratio": float
        }
    """
    if image_bgr is None:
        raise ValueError("Invalid image input for segmentation.")

    resized_bgr = resize_image(image_bgr, target_size)
    resized_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
    h, w = resized_bgr.shape[:2]
    total_pixels = h * w

    fallback_used = False
    warning = None

    # Step 1: Attempt multi-channel segmentation
    # Apples (green or red) differ significantly from neutral/white/black background in saturation & color
    blurred = cv2.GaussianBlur(resized_bgr, (7, 7), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)

    # Strategy A: Saturation + Value thresholding
    # Fruit usually has higher color saturation than background unless background is vivid
    s_channel = hsv[:, :, 1]
    v_channel = hsv[:, :, 2]

    # Otsu on Saturation channel
    _, thresh_s = cv2.threshold(s_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Strategy B: Otsu on Inverted Gray (for light backgrounds) & standard (for dark backgrounds)
    _, thresh_gray_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Combined mask candidate
    combined = cv2.bitwise_or(thresh_s, thresh_gray_inv)

    # Morphological cleaning: Close small holes, remove noise
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cleaned = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_close)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel_open)

    # Find contours
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    mask = np.zeros((h, w), dtype=np.uint8)

    if contours:
        # Find the largest contour by area
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        foreground_ratio = area / total_pixels

        # An apple in standard frame should occupy between 5% and 95% of the frame
        if 0.05 <= foreground_ratio <= 0.95:
            cv2.drawContours(mask, [largest_contour], -1, 255, thickness=cv2.FILLED)
            # Fill internal holes inside the apple
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        else:
            fallback_used = True
            warning = f"Segmentasi otomatis mendeteksi area ({foreground_ratio*100:.1f}%) di luar batas wajar (5%-95%). Menggunakan fallback ROI tengah."
    else:
        fallback_used = True
        warning = "Tidak ditemukan kontur objek buah yang jelas. Menggunakan fallback ROI tengah."

    # Fallback Mechanism:
    # If segmentation failed or was unrealistic, create a center elliptical mask (centered apple assumption)
    if fallback_used:
        mask = np.zeros((h, w), dtype=np.uint8)
        center = (w // 2, h // 2)
        axes = (int(w * 0.40), int(h * 0.40))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
        foreground_ratio = np.count_nonzero(mask) / total_pixels

    # Segmented RGB image (mask applied)
    segmented_rgb = cv2.bitwise_and(resized_rgb, resized_rgb, mask=mask)

    return {
        "resized_bgr": resized_bgr,
        "resized_rgb": resized_rgb,
        "mask": mask,
        "segmented_rgb": segmented_rgb,
        "fallback_used": fallback_used,
        "warning": warning,
        "foreground_ratio": float(np.count_nonzero(mask) / total_pixels)
    }
