
import os
import cv2
import matplotlib.pyplot as plt

from src.preprocessing import load_image, segment_apple
from src.feature_extraction import extract_color_features


images = [
    {
        "path": "dataset/mentah/Apel (398).jpg",
        "label": "Mentah - Apel (398)",
    },
    {
        "path": "dataset/setengah_matang/Apel (467).jpg",
        "label": "Setengah Matang - Apel (467)",
    },
]

fig, axes = plt.subplots(2, 3, figsize=(13, 8))

for i, item in enumerate(images):
    path = item["path"]

    if not os.path.exists(path):
        print(f"File tidak ditemukan: {path}")
        continue

    image = load_image(path)
    result = segment_apple(image)

    vector, features = extract_color_features(result)

    original = result["resized_rgb"]
    mask = result["mask"]

    # Overlay area yang dianggap sebagai apel.
    overlay = original.copy()
    overlay[mask == 0] = (
        overlay[mask == 0] * 0.25
    ).astype("uint8")

    contours, _ = cv2.findContours(
        mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    overlay_bgr = cv2.cvtColor(
        overlay,
        cv2.COLOR_RGB2BGR
    )

    cv2.drawContours(
        overlay_bgr,
        contours,
        -1,
        (255, 0, 0),
        2,
    )

    overlay = cv2.cvtColor(
        overlay_bgr,
        cv2.COLOR_BGR2RGB
    )

    axes[i, 0].imshow(original)
    axes[i, 0].set_title("Gambar Asli")

    axes[i, 1].imshow(mask, cmap="gray")
    axes[i, 1].set_title("Hasil Mask")

    axes[i, 2].imshow(overlay)
    axes[i, 2].set_title("Overlay Segmentasi")

    for j in range(3):
        axes[i, j].axis("off")

    print("\n" + "=" * 55)
    print(item["label"])
    print("=" * 55)

    print("Fallback digunakan:", result["fallback_used"])
    print("Foreground ratio:", round(result["foreground_ratio"], 4))
    print("Peringatan:", result["warning"])

    print("\nNilai 12 fitur:")
    for name, value in features.items():
        print(f"{name}: {value}")

plt.tight_layout()

os.makedirs("models", exist_ok=True)

output_path = "models/diagnostic_segmentasi.png"

plt.savefig(
    output_path,
    dpi=150,
    bbox_inches="tight"
)

print(f"\nVisualisasi berhasil disimpan: {output_path}")

plt.show()
