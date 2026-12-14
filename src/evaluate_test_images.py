import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from class_names import CLASSES


# ============================================================
# CONFIG
# ============================================================

MODEL_PATH = (
    "models/"
    "bgmi_efficientnetb0_dense512_90split_augmented.keras"
)

TEST_PATH = Path("test_images")

IMAGE_SIZE = (224, 224)

OUTPUT_PATH = (
    "results/"
    "experiment12_test_predictions.csv"
)

SUMMARY_PATH = (
    "results/"
    "experiment12_test_summary.json"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("EXPERIMENT 12")
print("REAL-IMAGE EVALUATION")
print("=" * 70)

print(f"Model: {MODEL_PATH}")
print(f"Test folder: {TEST_PATH}")


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading model...")

model = keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")


# ============================================================
# FIND IMAGES
# ============================================================

valid_extensions = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp"
}

image_paths = sorted(
    [
        path
        for path in TEST_PATH.rglob("*")
        if path.is_file()
        and path.suffix.lower() in valid_extensions
    ]
)

print(f"\nImages found: {len(image_paths)}")


if not image_paths:
    raise RuntimeError(
        "No test images found inside test_images/"
    )


# ============================================================
# PREDICTION
# ============================================================

results = []

print("\n" + "=" * 70)
print("PREDICTIONS")
print("=" * 70)


for image_path in image_paths:

    image = tf.io.read_file(str(image_path))

    image = tf.image.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image = tf.image.resize(
        image,
        IMAGE_SIZE
    )

    image = tf.cast(
        image,
        tf.float32
    )

    image = tf.expand_dims(
        image,
        axis=0
    )

    predictions = model.predict(
        image,
        verbose=0
    )[0]

    top_indices = np.argsort(
        predictions
    )[::-1][:5]

    top1_index = int(top_indices[0])

    top1_name = CLASSES[top1_index]

    top1_confidence = float(
        predictions[top1_index]
    )

    print(
        f"\n{image_path.name}"
    )

    for rank, class_index in enumerate(
        top_indices,
        start=1
    ):
        print(
            f"  {rank}. "
            f"{CLASSES[class_index]:20s} "
            f"{predictions[class_index] * 100:.2f}%"
        )

    results.append(
        {
            "image": str(image_path),
            "prediction": top1_name,
            "confidence": top1_confidence,
            "top2": CLASSES[int(top_indices[1])],
            "top3": CLASSES[int(top_indices[2])],
            "top4": CLASSES[int(top_indices[3])],
            "top5": CLASSES[int(top_indices[4])]
        }
    )


# ============================================================
# SAVE CSV
# ============================================================

Path("results").mkdir(
    exist_ok=True
)

import csv

with open(
    OUTPUT_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "image",
            "prediction",
            "confidence",
            "top2",
            "top3",
            "top4",
            "top5"
        ]
    )

    writer.writeheader()

    writer.writerows(results)


# ============================================================
# SUMMARY
# ============================================================

summary = {
    "experiment": 12,
    "model": MODEL_PATH,
    "test_folder": str(TEST_PATH),
    "image_count": len(results),
    "note": (
        "These test images were previously inspected informally "
        "during development, so this is not an untouched unbiased "
        "final test set."
    )
}

with open(
    SUMMARY_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("EXPERIMENT 12 COMPLETE")
print("=" * 70)

print(f"Images evaluated: {len(results)}")
print(f"Predictions:      {OUTPUT_PATH}")
print(f"Summary:          {SUMMARY_PATH}")