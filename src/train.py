from pathlib import Path
import json

import numpy as np
import tensorflow as tf

from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping
)

from sklearn.utils.class_weight import compute_class_weight

from class_names import CLASSES, NUM_CLASSES
from preprocessing import prepare_datasets


# ============================================================
# CONFIGURATION - EXPERIMENT 10
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SEED = 42

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

EPOCHS = 15
LEARNING_RATE = 0.001

DROPOUT_RATE = 0.60
L2_VALUE = 0.0001

MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

FINAL_MODEL_PATH = (
    MODEL_DIR
    / "bgmi_efficientnetb0_dense512_90split_augmented.keras"
)

CHECKPOINT_PATH = (
    MODEL_DIR
    / "experiment10_best_checkpoint.keras"
)

HISTORY_PATH = (
    RESULTS_DIR
    / "bgmi_efficientnetb0_dense512_90split_augmented_history.json"
)

tf.keras.utils.set_random_seed(SEED)


# ============================================================
# DATASET
# ============================================================

(
    train_dataset,
    validation_dataset,
    train_samples,
    validation_samples
) = prepare_datasets()


# ============================================================
# CLASS WEIGHTS
# ============================================================

train_labels = np.array(
    [label for _, label in train_samples]
)

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(NUM_CLASSES),
    y=train_labels
)

class_weights = {
    int(class_id): float(weight)
    for class_id, weight in enumerate(class_weights_array)
}


# ============================================================
# DATA AUGMENTATION
# ============================================================

data_augmentation = models.Sequential(
    [
        layers.RandomFlip(
            "horizontal",
            seed=SEED
        ),

        layers.RandomRotation(
            0.03,
            seed=SEED + 1
        ),

        layers.RandomZoom(
            height_factor=(-0.05, 0.05),
            width_factor=(-0.05, 0.05),
            seed=SEED + 2
        )
    ],
    name="data_augmentation"
)


# ============================================================
# BUILD MODEL
# ============================================================

def build_model():

    inputs = layers.Input(
        shape=(224, 224, 3),
        name="input_image"
    )

    augmented = data_augmentation(inputs)

    base_model = EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )

    # Experiment 10: frozen backbone.
    base_model.trainable = False

    features = base_model(
        augmented,
        training=False
    )

    x = layers.GlobalAveragePooling2D(
        name="global_average_pooling"
    )(features)

    x = layers.Dense(
        512,
        activation="relu",
        kernel_regularizer=regularizers.l2(L2_VALUE),
        name="dense_512"
    )(x)

    x = layers.Dropout(
        DROPOUT_RATE,
        name="dropout"
    )(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="predictions"
    )(x)

    return models.Model(
        inputs=inputs,
        outputs=outputs,
        name="BGMI_Experiment10"
    )


model = build_model()


# ============================================================
# COMPILE
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# ============================================================
# CALLBACKS
# ============================================================

callbacks = [

    ModelCheckpoint(
        filepath=str(CHECKPOINT_PATH),
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1
    ),

    EarlyStopping(
        monitor="val_accuracy",
        mode="max",
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
]


# ============================================================
# TRAIN
# ============================================================

print("\n========== EXPERIMENT 10 TRAINING ==========")

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)


# ============================================================
# SAVE BEST MODEL
# ============================================================

best_model = tf.keras.models.load_model(
    CHECKPOINT_PATH,
    compile=False
)

best_model.save(FINAL_MODEL_PATH)


# ============================================================
# SAVE HISTORY
# ============================================================

history_data = {
    "experiment": "10",
    "model": "EfficientNetB0",
    "image_size": list(IMAGE_SIZE),
    "image_format": "RGB",
    "preprocessing": "direct_resize",
    "pixel_range": "0-255",
    "augmentation": [
        "RandomFlip",
        "RandomRotation",
        "RandomZoom"
    ],
    "batch_size": BATCH_SIZE,
    "epochs_completed": len(history.history["loss"]),
    "learning_rate": LEARNING_RATE,
    "dropout": DROPOUT_RATE,
    "l2_regularization": L2_VALUE,
    "seed": SEED,
    "training_images": len(train_samples),
    "validation_images": len(validation_samples),
    "number_of_classes": NUM_CLASSES,
    "history": history.history
}

with open(
    HISTORY_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        history_data,
        file,
        indent=4
    )


print("\n========== EXPERIMENT 10 COMPLETE ==========")
print(f"Final model: {FINAL_MODEL_PATH}")
print(f"History: {HISTORY_PATH}")
print("=============================================\n")
