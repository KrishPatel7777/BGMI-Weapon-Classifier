from pathlib import Path
import random

import tensorflow as tf

from class_names import CLASSES, NUM_CLASSES


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_ROOT / "dataset" / "raw"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

VALIDATION_RATIO = 0.10
SEED = 42

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp"
}


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_image_tensor(image_bytes):
    """
    Experiment 10 preprocessing.

    RGB image
    Direct resize to 224x224
    Pixel range: 0-255
    No additional normalization
    """

    image = tf.image.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.cast(image, tf.float32)

    image = tf.image.resize(
        image,
        IMAGE_SIZE,
        method="bilinear"
    )

    image = tf.ensure_shape(
        image,
        [224, 224, 3]
    )

    return image


def load_image(image_path, label):

    image_bytes = tf.io.read_file(image_path)

    image = preprocess_image_tensor(image_bytes)

    return image, label


# ============================================================
# COLLECT DATASET
# ============================================================

def collect_samples():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_PATH}"
        )

    folder_lookup = {}

    for folder in DATASET_PATH.rglob("*"):

        if folder.is_dir():

            folder_lookup.setdefault(
                folder.name.strip().casefold(),
                []
            ).append(folder)

    samples = []
    missing_classes = []

    for class_id, class_name in enumerate(CLASSES):

        matching_folders = folder_lookup.get(
            class_name.strip().casefold(),
            []
        )

        if not matching_folders:
            missing_classes.append(class_name)
            continue

        for folder in matching_folders:

            image_paths = sorted(
                path for path in folder.rglob("*")
                if path.is_file()
                and path.suffix.lower() in SUPPORTED_EXTENSIONS
            )

            for image_path in image_paths:

                samples.append(
                    (str(image_path), class_id)
                )

    unique_samples = {}

    for image_path, class_id in samples:
        unique_samples[image_path] = class_id

    samples = [
        (path, label)
        for path, label in unique_samples.items()
    ]

    if missing_classes:
        raise ValueError(
            "Missing weapon folders:\n"
            + "\n".join(missing_classes)
        )

    if not samples:
        raise ValueError(
            f"No images found inside {DATASET_PATH}"
        )

    return samples


# ============================================================
# TRAIN / VALIDATION SPLIT
# ============================================================

def split_dataset(samples):

    samples_by_class = {
        class_id: []
        for class_id in range(NUM_CLASSES)
    }

    for image_path, class_id in samples:
        samples_by_class[class_id].append(
            (image_path, class_id)
        )

    train_samples = []
    validation_samples = []

    for class_id in range(NUM_CLASSES):

        class_samples = samples_by_class[class_id]

        if not class_samples:
            raise ValueError(
                f"No images found for {CLASSES[class_id]}"
            )

        rng = random.Random(SEED + class_id)
        rng.shuffle(class_samples)

        total = len(class_samples)

        if total >= 2:

            validation_count = max(
                1,
                round(total * VALIDATION_RATIO)
            )

            validation_count = min(
                validation_count,
                total - 1
            )

        else:
            validation_count = 0

        validation_samples.extend(
            class_samples[:validation_count]
        )

        train_samples.extend(
            class_samples[validation_count:]
        )

    random.Random(SEED).shuffle(train_samples)
    random.Random(SEED).shuffle(validation_samples)

    return train_samples, validation_samples


# ============================================================
# TF.DATA PIPELINE
# ============================================================

def build_dataset(samples, training=False):

    image_paths = [item[0] for item in samples]
    labels = [item[1] for item in samples]

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, labels)
    )

    if training:

        dataset = dataset.shuffle(
            buffer_size=len(samples),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


# ============================================================
# PREPARE DATASETS
# ============================================================

def prepare_datasets():

    samples = collect_samples()

    train_samples, validation_samples = split_dataset(
        samples
    )

    train_dataset = build_dataset(
        train_samples,
        training=True
    )

    validation_dataset = build_dataset(
        validation_samples,
        training=False
    )

    print("\n========== EXPERIMENT 10 DATASET ==========")

    print(f"Total images      : {len(samples)}")
    print(f"Training images   : {len(train_samples)}")
    print(f"Validation images : {len(validation_samples)}")
    print(f"Classes           : {NUM_CLASSES}")
    print(f"Image size        : {IMAGE_SIZE}")
    print("Image format      : RGB")
    print("Preprocessing     : Direct resize")
    print("Pixel range       : 0-255")

    print("===========================================\n")

    return (
        train_dataset,
        validation_dataset,
        train_samples,
        validation_samples
    )
