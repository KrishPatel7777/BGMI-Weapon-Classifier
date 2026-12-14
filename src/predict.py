from pathlib import Path

import numpy as np
import tensorflow as tf

from class_names import CLASSES
from preprocessing import preprocess_image_tensor


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "bgmi_efficientnetb0_dense512_90split_augmented.keras"
)


IMAGE_SIZE = (224, 224)


# ============================================================
# LOAD MODEL
# ============================================================

def load_classifier():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Final model not found: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    if model.output_shape[-1] != len(CLASSES):
        raise ValueError(
            "Model output classes do not match class_names.py"
        )

    return model


model = load_classifier()


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image_path):

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    image_bytes = tf.io.read_file(
        str(image_path)
    )

    image = preprocess_image_tensor(image_bytes)

    image = tf.expand_dims(
        image,
        axis=0
    )

    return image


# ============================================================
# PREDICTION
# ============================================================

def predict_weapon(image_path, top_k=5):

    image = preprocess_image(image_path)

    predictions = model.predict(
        image,
        verbose=0
    )[0]

    top_k = max(
        1,
        min(top_k, len(CLASSES))
    )

    top_indices = np.argsort(
        predictions
    )[-top_k:][::-1]

    results = []

    for rank, class_id in enumerate(
        top_indices,
        start=1
    ):

        results.append({
            "rank": rank,
            "weapon": CLASSES[class_id],
            "confidence": float(
                predictions[class_id] * 100
            )
        })

    return results


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="BGMI Weapon Classifier - Experiment 10"
    )

    parser.add_argument(
        "image",
        type=str,
        help="Path to weapon image"
    )

    parser.add_argument(
        "--top",
        type=int,
        default=5
    )

    args = parser.parse_args()

    results = predict_weapon(
        args.image,
        top_k=args.top
    )

    print("\n========== BGMI WEAPON PREDICTION ==========")

    for result in results:

        print(
            f"{result['rank']}. "
            f"{result['weapon']:25} "
            f"{result['confidence']:.2f}%"
        )

    print("============================================\n")
