
"""
Preprocessing Module for Fuji Apple Ripeness Classification.
Handles image loading, resizing, and apple segmentation using GrabCut.
"""

import os
import cv2
import numpy as np


def load_image(image_path_or_bytes):
    """
    Load image from file path, byte buffer, or numpy array.
    Returns image in BGR format.
    """

    if isinstance(image_path_or_bytes, np.ndarray):
        image = image_path_or_bytes.copy()

    elif isinstance(image_path_or_bytes, (bytes, bytearray)):
        image_array = np.frombuffer(image_path_or_bytes, dtype=np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    elif isinstance(image_path_or_bytes, str):
        if not os.path.exists(image_path_or_bytes):
            raise FileNotFoundError(
                f"File gambar tidak ditemukan: {image_path_or_bytes}"
            )

        image_array = np.fromfile(
            image_path_or_bytes,
            dtype=np.uint8
        )

        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    else:
        raise ValueError("Format input gambar tidak didukung.")

    if image is None:
        raise ValueError("Gambar gagal dibaca.")

    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    return image


def resize_image(image, target_size=(300, 300)):
    """
    Resize image to target size.
    """

    if image is None:
        raise ValueError("Gambar tidak boleh kosong.")

    return cv2.resize(
        image,
        target_size,
        interpolation=cv2.INTER_AREA
    )


def _create_initial_mask(height, width):
    """
    Create initial GrabCut mask.

    Background:
        GC_BGD

    Probable foreground:
        GC_PR_FGD

    Definite foreground:
        GC_FGD
    """

    mask = np.full(
        (height, width),
        cv2.GC_PR_FGD,
        dtype=np.uint8
    )

    # Border dianggap sebagai background.
    border = max(3, int(min(height, width) * 0.035))

    mask[:border, :] = cv2.GC_BGD
    mask[-border:, :] = cv2.GC_BGD
    mask[:, :border] = cv2.GC_BGD
    mask[:, -border:] = cv2.GC_BGD

    # Bagian tengah apel dijadikan definite foreground.
    center_x = width // 2
    center_y = int(height * 0.52)

    axes_x = int(width * 0.31)
    axes_y = int(height * 0.40)

    cv2.ellipse(
        mask,
        (center_x, center_y),
        (axes_x, axes_y),
        0,
        0,
        360,
        cv2.GC_FGD,
        -1
    )

    return mask


def _clean_mask(mask):
    """
    Clean segmentation mask using contour and morphology.
    """

    # Ambil kontur eksternal.
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    # Pilih kontur terbesar.
    largest_contour = max(
        contours,
        key=cv2.contourArea
    )

    height, width = mask.shape
    image_area = height * width

    contour_area = cv2.contourArea(largest_contour)
    area_ratio = contour_area / image_area

    # Tolak hasil segmentasi yang tidak masuk akal.
    if area_ratio < 0.05 or area_ratio > 0.90:
        return None

    # Buat mask baru berdasarkan kontur terbesar.
    clean = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    cv2.drawContours(
        clean,
        [largest_contour],
        -1,
        255,
        thickness=cv2.FILLED
    )

    # Menghaluskan batas objek.
    kernel_close = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (9, 9)
    )

    kernel_open = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    clean = cv2.morphologyEx(
        clean,
        cv2.MORPH_CLOSE,
        kernel_close
    )

    clean = cv2.morphologyEx(
        clean,
        cv2.MORPH_OPEN,
        kernel_open
    )

    return clean


def _fallback_segmentation(height, width):
    """
    Fallback segmentation using a centered ellipse.
    Used only when GrabCut fails.
    """

    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    center = (width // 2, height // 2)

    axes = (
        int(width * 0.40),
        int(height * 0.45)
    )

    cv2.ellipse(
        mask,
        center,
        axes,
        0,
        0,
        360,
        255,
        -1
    )

    return mask


def segment_apple(image_bgr, target_size=(300, 300)):
    """
    Segment apple using GrabCut.

    Returns:
        resized_bgr
        resized_rgb
        mask
        segmented_rgb
        fallback_used
        warning
        foreground_ratio
    """

    if image_bgr is None:
        raise ValueError("Input gambar tidak boleh kosong.")

    # 1. Resize image.
    resized_bgr = resize_image(
        image_bgr,
        target_size
    )

    resized_rgb = cv2.cvtColor(
        resized_bgr,
        cv2.COLOR_BGR2RGB
    )

    height, width = resized_bgr.shape[:2]

    fallback_used = False
    warning = None

    # 2. Siapkan mask awal GrabCut.
    initial_mask = _create_initial_mask(
        height,
        width
    )

    # Model background dan foreground.
    background_model = np.zeros(
        (1, 65),
        dtype=np.float64
    )

    foreground_model = np.zeros(
        (1, 65),
        dtype=np.float64
    )

    try:
        # 3. Jalankan GrabCut.
        grabcut_mask = initial_mask.copy()

        cv2.grabCut(
            resized_bgr,
            grabcut_mask,
            None,
            background_model,
            foreground_model,
            7,
            cv2.GC_INIT_WITH_MASK
        )

        # 4. Ambil foreground.
        binary_mask = np.where(
            (grabcut_mask == cv2.GC_FGD) |
            (grabcut_mask == cv2.GC_PR_FGD),
            255,
            0
        ).astype(np.uint8)

        # 5. Bersihkan hasil segmentasi.
        clean_mask = _clean_mask(binary_mask)

        if clean_mask is None:
            raise ValueError(
                "Hasil GrabCut tidak menghasilkan objek yang valid."
            )

        mask = clean_mask

    except (cv2.error, ValueError) as error:
        # 6. Gunakan fallback jika GrabCut gagal.
        fallback_used = True

        warning = (
            "GrabCut gagal menghasilkan segmentasi valid. "
            f"Menggunakan fallback ellipse. Detail: {error}"
        )

        mask = _fallback_segmentation(
            height,
            width
        )

    # 7. Hitung persentase area foreground.
    foreground_pixels = np.count_nonzero(mask)

    foreground_ratio = (
        foreground_pixels / (height * width)
    )

    # 8. Terapkan mask pada gambar RGB.
    segmented_rgb = cv2.bitwise_and(
        resized_rgb,
        resized_rgb,
        mask=mask
    )

    return {
        "resized_bgr": resized_bgr,
        "resized_rgb": resized_rgb,
        "mask": mask,
        "segmented_rgb": segmented_rgb,
        "fallback_used": fallback_used,
        "warning": warning,
        "foreground_ratio": foreground_ratio
    }
