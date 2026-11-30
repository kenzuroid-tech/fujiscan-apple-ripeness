"""
Synthetic Dataset Generator for Fuji Apple Ripeness Classification.
Generates realistic 300x300 pixel sample images of Fuji apples for all 3 classes:
- Mentah (Greenish, unripe)
- Setengah Matang (Yellow-green with red blush)
- Matang (Deep red, ripe Fuji)
"""

import os
import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")


def create_apple_image(ripeness="mentah", index=1, size=(300, 300), bg_type=0):
    w, h = size
    seed = (hash(ripeness) % 10000) + index * 37
    rng = np.random.RandomState(seed)

    # 1. Background Generation
    img = np.ones((h, w, 3), dtype=np.uint8)
    if bg_type % 3 == 0:
        base_val = rng.randint(235, 248)
        img[:] = base_val + rng.randint(-3, 3, size=(h, w, 3), dtype=np.int16).clip(-5, 5).astype(np.uint8)
    elif bg_type % 3 == 1:
        img[:, :, 0] = rng.randint(220, 230)
        img[:, :, 1] = rng.randint(225, 235)
        img[:, :, 2] = rng.randint(225, 235)
    else:
        img[:, :, 0] = rng.randint(215, 225)
        img[:, :, 1] = rng.randint(220, 230)
        img[:, :, 2] = rng.randint(230, 240)

    # 2. Apple Geometric Mask
    center_x = w // 2 + rng.randint(-8, 8)
    center_y = h // 2 + rng.randint(-5, 8)
    radius_x = int(w * 0.36) + rng.randint(-6, 6)
    radius_y = int(h * 0.38) + rng.randint(-6, 6)

    num_points = 120
    angles = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    pts = []
    for ang in angles:
        r_x = radius_x * (1.0 + 0.05 * np.cos(ang))
        r_y = radius_y * (1.0 + 0.04 * np.sin(ang))

        top_factor = np.exp(-12.0 * (ang - 3 * np.pi / 2)**2)
        bottom_factor = np.exp(-14.0 * (ang - np.pi / 2)**2)

        r_current_y = r_y * (1.0 - 0.22 * top_factor - 0.15 * bottom_factor)
        r_current_x = r_x * (1.0 + 0.08 * np.sin(ang))

        px = int(center_x + r_current_x * np.cos(ang))
        py = int(center_y + r_current_y * np.sin(ang))
        pts.append([px, py])

    pts = np.array(pts, dtype=np.int32)
    apple_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(apple_mask, [pts], 255)

    # 3. Color generation (in BGR format)
    yy, xx = np.indices((h, w))
    dist_from_center = np.sqrt(((xx - center_x) / radius_x)**2 + ((yy - center_y) / radius_y)**2)

    apple_layer = np.zeros((h, w, 3), dtype=np.float32)

    if ripeness == "mentah":
        b_base = rng.uniform(35, 55)
        g_base = rng.uniform(175, 215)
        r_base = rng.uniform(95, 130)

        apple_layer[:, :, 0] = b_base + 15 * np.sin(xx * 0.08)
        apple_layer[:, :, 1] = g_base - 35 * dist_from_center
        apple_layer[:, :, 2] = r_base + 25 * (yy / h)

    elif ripeness == "setengah_matang":
        b_base = rng.uniform(40, 65)
        g_base = rng.uniform(140, 175)
        r_base = rng.uniform(185, 225)

        blush = np.clip((xx - center_x) / radius_x, 0, 1.0)
        apple_layer[:, :, 0] = b_base * (1.0 - 0.3 * blush)
        apple_layer[:, :, 1] = g_base * (1.0 - 0.4 * blush) - 20 * dist_from_center
        apple_layer[:, :, 2] = r_base + 30 * blush

    elif ripeness == "matang":
        b_base = rng.uniform(35, 55)
        g_base = rng.uniform(45, 75)
        r_base = rng.uniform(205, 240)

        stripes = 15 * np.sin(xx * 0.15 + rng.uniform(0, 3))
        apple_layer[:, :, 0] = b_base + stripes * 0.2
        apple_layer[:, :, 1] = g_base + stripes * 0.5 - 15 * dist_from_center
        apple_layer[:, :, 2] = r_base - 30 * dist_from_center + stripes * 0.8

    # 3D sphere shading
    shading = np.clip(1.05 - 0.35 * (dist_from_center**2), 0.5, 1.1)
    for c in range(3):
        apple_layer[:, :, c] *= shading

    # Highlight
    hl_center_x = center_x - int(radius_x * 0.35)
    hl_center_y = center_y - int(radius_y * 0.35)
    hl_dist = np.sqrt(((xx - hl_center_x) / (radius_x * 0.25))**2 + ((yy - hl_center_y) / (radius_y * 0.25))**2)
    highlight = np.exp(-3.5 * (hl_dist**2))
    apple_layer += 75.0 * highlight[:, :, np.newaxis]

    # Skin noise
    noise = rng.normal(0, 3.5, (h, w, 3))
    apple_layer += noise
    apple_layer = np.clip(apple_layer, 0, 255).astype(np.uint8)

    # Composite
    mask_3d = np.repeat(apple_mask[:, :, np.newaxis] / 255.0, 3, axis=2)
    composite = (apple_layer * mask_3d + img * (1.0 - mask_3d)).astype(np.uint8)

    # Stem
    stem_x1 = center_x
    stem_y1 = center_y - int(radius_y * 0.85)
    stem_x2 = center_x + rng.randint(-12, 12)
    stem_y2 = stem_y1 - rng.randint(22, 35)
    cv2.line(composite, (stem_x1, stem_y1), (stem_x2, stem_y2), (30, 45, 60), thickness=3)

    return composite


def generate_full_dataset(dataset_dir=DEFAULT_DATASET_DIR, samples_per_class=25):
    classes = ["mentah", "setengah_matang", "matang"]
    total_generated = 0

    print(f"=== Menghasilkan Dataset di {dataset_dir} ===")
    for cls in classes:
        folder = os.path.join(dataset_dir, cls)
        os.makedirs(folder, exist_ok=True)

        for i in range(1, samples_per_class + 1):
            img = create_apple_image(ripeness=cls, index=i, bg_type=i % 3)
            filename = f"fuji_{cls}_{i:03d}.jpg"
            filepath = os.path.join(folder, filename)
            cv2.imwrite(filepath, img)
            total_generated += 1

        print(f"[✓] Berhasil membuat {samples_per_class} gambar untuk kelas: {cls}")

    print(f"Total gambar dibuat: {total_generated} di direktori: {dataset_dir}")
    return total_generated


if __name__ == "__main__":
    generate_full_dataset()
