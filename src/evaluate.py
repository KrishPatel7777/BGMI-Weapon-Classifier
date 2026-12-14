import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report

import preprocessing
from class_names import CLASSES, NUM_CLASSES


MODEL_PATH = "models/bgmi_efficientnetb0_dense512.keras"


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 70)
print("LOADING MODEL")
print("=" * 70)

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")


# ============================================================
# GET VALIDATION PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("GENERATING VALIDATION PREDICTIONS")
print("=" * 70)

all_true = []
all_predictions = []

for images, labels in preprocessing.validation_dataset:
    predictions = model.predict(images, verbose=0)

    all_true.extend(labels.numpy())
    all_predictions.extend(predictions)

y_true = np.array(all_true)
y_pred_prob = np.array(all_predictions)

y_pred = np.argmax(y_pred_prob, axis=1)


# ============================================================
# TOP-1
# ============================================================

top1_accuracy = np.mean(y_pred == y_true)


# ============================================================
# TOP-3
# ============================================================

top3_predictions = np.argsort(
    y_pred_prob,
    axis=1
)[:, -3:]

top3_accuracy = np.mean(
    [
        true_label in predicted_labels
        for true_label, predicted_labels
        in zip(y_true, top3_predictions)
    ]
)


# ============================================================
# TOP-5
# ============================================================

top5_predictions = np.argsort(
    y_pred_prob,
    axis=1
)[:, -5:]

top5_accuracy = np.mean(
    [
        true_label in predicted_labels
        for true_label, predicted_labels
        in zip(y_true, top5_predictions)
    ]
)


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 70)
print("MODEL EVALUATION")
print("=" * 70)

print(f"Validation images: {len(y_true)}")

print(f"\nTop-1 Accuracy: {top1_accuracy * 100:.2f}%")
print(f"Top-3 Accuracy: {top3_accuracy * 100:.2f}%")
print(f"Top-5 Accuracy: {top5_accuracy * 100:.2f}%")


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

print(
    classification_report(
        y_true,
        y_pred,
        labels=np.arange(NUM_CLASSES),
        target_names=CLASSES,
        zero_division=0
    )
)


# ============================================================
# MOST CONFIDENT WRONG PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("MOST CONFIDENT WRONG PREDICTIONS")
print("=" * 70)

wrong_indices = np.where(y_pred != y_true)[0]

wrong_confidence = y_pred_prob[
    wrong_indices,
    y_pred[wrong_indices]
]

sorted_wrong = wrong_indices[
    np.argsort(wrong_confidence)[::-1]
]

for index in sorted_wrong[:20]:

    true_class = CLASSES[y_true[index]]
    predicted_class = CLASSES[y_pred[index]]
    confidence = y_pred_prob[index, y_pred[index]]

    print(
        f"True: {true_class:20s} | "
        f"Predicted: {predicted_class:20s} | "
        f"Confidence: {confidence * 100:.2f}%"
    )