"""Reproducible CIFAR-10 EDA, training and evaluation pipeline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
import joblib


SEED = 42
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "images"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"


def prepare_folders() -> None:
    for folder in (IMAGE_DIR, MODEL_DIR, RESULT_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def set_seeds() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    tf.keras.utils.set_random_seed(SEED)


def image_hash_set(images: np.ndarray) -> set[bytes]:
    """Hash image pixels to find exact duplicates and cross-split overlap."""
    return {hashlib.sha256(image.tobytes()).digest() for image in images}


def run_eda(x_train: np.ndarray, y_train: np.ndarray,
            x_test: np.ndarray, y_test: np.ndarray) -> dict:
    train_counts = np.bincount(y_train.reshape(-1), minlength=len(CLASS_NAMES))
    test_counts = np.bincount(y_test.reshape(-1), minlength=len(CLASS_NAMES))
    train_hashes = image_hash_set(x_train)
    test_hashes = image_hash_set(x_test)
    if np.any(y_train < 0) or np.any(y_train >= len(CLASS_NAMES)):
        raise ValueError("Train contains labels outside the CIFAR-10 class range.")
    if np.any(y_test < 0) or np.any(y_test >= len(CLASS_NAMES)):
        raise ValueError("Test contains labels outside the CIFAR-10 class range.")

    fig, ax = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(CLASS_NAMES))
    ax.bar(positions - 0.2, train_counts, width=0.4, label="official train")
    ax.bar(positions + 0.2, test_counts, width=0.4, label="official test")
    ax.set(xticks=positions, xticklabels=CLASS_NAMES, ylabel="Images", title="CIFAR-10 class balance")
    ax.tick_params(axis="x", rotation=35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "class_balance.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    for class_id, ax in enumerate(axes.flat):
        sample_index = int(np.flatnonzero(y_train.reshape(-1) == class_id)[0])
        ax.imshow(x_train[sample_index])
        ax.set_title(CLASS_NAMES[class_id])
        ax.axis("off")
    fig.suptitle("One CIFAR-10 training example per class")
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "examples.png", dpi=160)
    plt.close(fig)

    means = []
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    for class_id, ax in enumerate(axes.flat):
        class_mean = x_train[y_train.reshape(-1) == class_id].mean(axis=0)
        means.append(class_mean.mean(axis=(0, 1)).tolist())
        ax.imshow(np.clip(class_mean / 255.0, 0, 1))
        ax.set_title(CLASS_NAMES[class_id])
        ax.axis("off")
    fig.suptitle("Mean image by class")
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "class_means.png", dpi=160)
    plt.close(fig)

    # Pixel-level brightness distribution on a deterministic subset keeps the plot quick.
    sample = x_train[::10].astype("float32") / 255.0
    brightness = sample.mean(axis=(1, 2, 3))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(brightness, bins=30, color="slateblue", alpha=0.85)
    ax.set(xlabel="Mean normalized pixel brightness per image", ylabel="Images", title="Brightness distribution (10% sample)")
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "brightness_distribution.png", dpi=160)
    plt.close(fig)

    summary = {
        "dataset": "CIFAR-10 via keras.datasets.cifar10.load_data",
        "train_shape": list(x_train.shape),
        "test_shape": list(x_test.shape),
        "image_height": int(x_train.shape[1]),
        "image_width": int(x_train.shape[2]),
        "channels": int(x_train.shape[3]),
        "train_class_counts": {CLASS_NAMES[i]: int(train_counts[i]) for i in range(len(CLASS_NAMES))},
        "test_class_counts": {CLASS_NAMES[i]: int(test_counts[i]) for i in range(len(CLASS_NAMES))},
        "train_missing_labels": int(np.isnan(y_train.astype("float32")).sum()),
        "test_missing_labels": int(np.isnan(y_test.astype("float32")).sum()),
        "train_exact_duplicate_images": len(x_train) - len(train_hashes),
        "test_exact_duplicate_images": len(x_test) - len(test_hashes),
        "exact_duplicate_images_shared_between_splits": len(train_hashes & test_hashes),
        "train_mean_rgb_0_255": x_train.astype("float32").mean(axis=(0, 1, 2)).tolist(),
        "test_mean_rgb_0_255": x_test.astype("float32").mean(axis=(0, 1, 2)).tolist(),
        "sampled_brightness_mean_0_1": float(brightness.mean()),
        "sampled_brightness_std_0_1": float(brightness.std()),
        "class_mean_rgb_0_255": {CLASS_NAMES[i]: means[i] for i in range(len(CLASS_NAMES))},
        "corrupt_files": "Not applicable: Keras provides decoded NumPy arrays, not image files.",
    }
    (RESULT_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def make_augmentation() -> tf.keras.Sequential:
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=SEED),
            tf.keras.layers.RandomRotation(0.08, seed=SEED + 1),
            tf.keras.layers.RandomZoom(0.10, seed=SEED + 2),
        ],
        name="train_only_augmentation",
    )


def make_cnn() -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(32, 32, 3), dtype=tf.uint8, name="image_uint8")
    x = tf.keras.layers.Rescaling(1.0 / 255.0)(inputs)
    x = make_augmentation()(x)
    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
        x = tf.keras.layers.Dropout(0.15)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    outputs = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="cifar10_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def make_deep_cnn() -> tf.keras.Model:
    """Build a deeper CIFAR-10 CNN with randomly initialized weights."""
    inputs = tf.keras.Input(shape=(32, 32, 3), dtype=tf.uint8, name="image_uint8")
    x = tf.keras.layers.Rescaling(1.0 / 255.0)(inputs)
    x = make_augmentation()(x)
    for filters in (32, 64, 128, 256):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
        x = tf.keras.layers.Dropout(0.15)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    outputs = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="cifar10_deep_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def callbacks_for(name: str, *, save_checkpoint: bool = True) -> list[tf.keras.callbacks.Callback]:
    callbacks: list[tf.keras.callbacks.Callback] = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6),
    ]
    if save_checkpoint:
        callbacks.append(tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_DIR / f"{name}.keras"),
            monitor="val_loss", save_best_only=True,
        ))
    return callbacks


def make_transfer_learning_model() -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build a CIFAR-10 classifier on top of ImageNet-pretrained MobileNetV2."""
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(96, 96, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(32, 32, 3), dtype=tf.uint8, name="image_uint8")
    x = tf.keras.layers.Rescaling(1.0 / 255.0)(inputs)
    x = make_augmentation()(x)
    x = tf.keras.layers.Resizing(96, 96, interpolation="bilinear")(x)
    x = tf.keras.layers.Rescaling(scale=2.0, offset=-1.0)(x)
    # Keep pretrained Batch Normalization layers in inference mode when
    # fine-tuning, as recommended by the Keras transfer-learning guide.
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="cifar10_mobilenetv2_transfer")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def save_curves(history: dict[str, list[float]], filename: str, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for metric, ax, label in (("loss", axes[0], "Loss"), ("accuracy", axes[1], "Accuracy")):
        if metric in history:
            ax.plot(history[metric], label="train")
        validation_metric = f"val_{metric}"
        if validation_metric in history:
            ax.plot(history[validation_metric], label="validation")
        ax.set(xlabel="Epoch", ylabel=label, title=label)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / filename, dpi=160)
    plt.close(fig)


def baseline_features(images: np.ndarray) -> np.ndarray:
    resized = tf.image.resize(images, (16, 16), method="area").numpy()
    return (resized / 255.0).reshape((len(images), -1)).astype("float32")


def train_baseline(x_train: np.ndarray, y_train: np.ndarray,
                   x_val: np.ndarray, y_val: np.ndarray,
                   x_test: np.ndarray, y_test: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    labels = y_train.reshape(-1)
    selected = np.concatenate([
        rng.choice(np.flatnonzero(labels == class_id), size=1200, replace=False)
        for class_id in range(len(CLASS_NAMES))
    ])
    start = time.perf_counter()
    classifier = LogisticRegression(
        solver="saga", C=0.1, max_iter=50, n_jobs=-1, random_state=SEED
    )
    classifier.fit(baseline_features(x_train[selected]), labels[selected])
    seconds = time.perf_counter() - start
    joblib.dump(classifier, MODEL_DIR / "baseline_logistic_regression.joblib")
    np.savez_compressed(RESULT_DIR / "baseline_config.npz", resize=(16, 16), scale=255.0)
    val_pred = classifier.predict(baseline_features(x_val))
    test_pred = classifier.predict(baseline_features(x_test))
    row = metric_row("Baseline Logistic Regression", y_test.reshape(-1), test_pred, seconds,
                     classifier.coef_.size + classifier.intercept_.size,
                     accuracy_score(y_val.reshape(-1), val_pred))
    return row, val_pred, test_pred


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.asarray(y_true).reshape(-1) == np.asarray(y_pred).reshape(-1)))


def metric_row(name: str, y_true: np.ndarray, y_pred: np.ndarray,
               seconds: float, parameters: int, val_accuracy: float) -> dict:
    report = classification_report(
        y_true, y_pred, labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES, output_dict=True, zero_division=0,
    )
    return {
        "model": name,
        "validation_accuracy": float(val_accuracy),
        "accuracy": float(report["accuracy"]),
        "precision_macro": float(report["macro avg"]["precision"]),
        "recall_macro": float(report["macro avg"]["recall"]),
        "f1_macro": float(report["macro avg"]["f1-score"]),
        "parameters": int(parameters),
        "training_seconds": float(seconds),
    }


def fit_neural_model(name: str, model: tf.keras.Model,
                     x_train: np.ndarray, y_train: np.ndarray,
                     x_val: np.ndarray, y_val: np.ndarray,
                     epochs: int) -> tuple[tf.keras.Model, float, dict]:
    start = time.perf_counter()
    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=128,
        callbacks=callbacks_for(name),
        verbose=2,
    )
    elapsed = time.perf_counter() - start
    best_model = tf.keras.models.load_model(MODEL_DIR / f"{name}.keras")
    return best_model, elapsed, dict(history.history)


def fit_transfer_learning_model(
    name: str,
    model: tf.keras.Model,
    base_model: tf.keras.Model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
) -> tuple[tf.keras.Model, float, dict]:
    """Train a new classifier head, then fine-tune the top MobileNetV2 layers."""
    head_epochs = max(1, min(5, epochs // 3))
    fine_tune_epochs = max(0, epochs - head_epochs)
    temporary_head_path = MODEL_DIR / f"{name}_head.keras"
    final_model_path = MODEL_DIR / f"{name}.keras"
    start = time.perf_counter()

    head_history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=head_epochs,
        batch_size=128,
        callbacks=callbacks_for(name, save_checkpoint=False),
        verbose=2,
    )
    head_best_loss = min(head_history.history["val_loss"])
    model.save(temporary_head_path)
    histories = {key: list(values) for key, values in head_history.history.items()}

    if fine_tune_epochs:
        base_model.trainable = True
        fine_tune_at = max(0, len(base_model.layers) - 30)
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False
        for layer in base_model.layers[fine_tune_at:]:
            layer.trainable = not isinstance(layer, tf.keras.layers.BatchNormalization)

        # Keras requires recompilation after changing trainable layers.
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        fine_history = model.fit(
            x_train,
            y_train,
            validation_data=(x_val, y_val),
            epochs=fine_tune_epochs,
            batch_size=128,
            callbacks=callbacks_for(name, save_checkpoint=False),
            verbose=2,
        )
        fine_best_loss = min(fine_history.history["val_loss"])
        for key, values in fine_history.history.items():
            histories[key].extend(values)

        if fine_best_loss < head_best_loss:
            model.save(final_model_path)
        else:
            tf.keras.models.load_model(temporary_head_path).save(final_model_path)
    else:
        model.save(final_model_path)

    temporary_head_path.unlink(missing_ok=True)
    elapsed = time.perf_counter() - start
    best_model = tf.keras.models.load_model(final_model_path)
    return best_model, elapsed, histories


def predict_classes(model: tf.keras.Model, images: np.ndarray) -> np.ndarray:
    return model.predict(images, batch_size=128, verbose=0).argmax(axis=1)


def save_confusion_and_errors(model: tf.keras.Model, images: np.ndarray,
                              labels: np.ndarray, predictions: np.ndarray) -> None:
    true_labels = labels.reshape(-1)
    matrix = confusion_matrix(true_labels, predictions, labels=list(range(len(CLASS_NAMES))))
    display = ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(9, 9))
    display.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
    ax.set_title("Confusion matrix — selected by validation accuracy")
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "confusion_matrix.png", dpi=170)
    plt.close(fig)
    np.savetxt(RESULT_DIR / "confusion_matrix.csv", matrix, delimiter=",", fmt="%d")

    wrong = np.flatnonzero(true_labels != predictions)[:20]
    if len(wrong):
        probabilities = model.predict(images[wrong], batch_size=64, verbose=0)
        fig, axes = plt.subplots(4, 5, figsize=(13, 9))
        for index, ax in enumerate(axes.flat):
            if index >= len(wrong):
                ax.axis("off")
                continue
            sample_index = wrong[index]
            confidence = float(probabilities[index, predictions[sample_index]])
            ax.imshow(images[sample_index])
            ax.set_title(
                f"true: {CLASS_NAMES[true_labels[sample_index]]}\n"
                f"pred: {CLASS_NAMES[predictions[sample_index]]} ({confidence:.2f})",
                fontsize=8,
            )
            ax.axis("off")
        fig.suptitle("First 20 misclassified test images")
        fig.tight_layout()
        fig.savefig(IMAGE_DIR / "misclassified.png", dpi=160)
        plt.close(fig)

    report = classification_report(
        true_labels, predictions, labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES, zero_division=0,
    )
    (RESULT_DIR / "classification_report.txt").write_text(report, encoding="utf-8")


def run_experiment(epochs: int = 10, include_transfer_learning: bool = True) -> list[dict]:
    prepare_folders()
    set_seeds()
    (x_train_all, y_train_all), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    eda = run_eda(x_train_all, y_train_all, x_test, y_test)
    print("EDA summary saved:", eda)

    x_train, x_val, y_train_int, y_val_int = train_test_split(
        x_train_all, y_train_all.reshape(-1), test_size=0.15,
        random_state=SEED, stratify=y_train_all.reshape(-1),
    )
    y_test_int = y_test.reshape(-1)
    y_train = tf.keras.utils.to_categorical(y_train_int, len(CLASS_NAMES))
    y_val = tf.keras.utils.to_categorical(y_val_int, len(CLASS_NAMES))

    rows: list[dict] = []
    predictions_by_model: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    baseline_row, baseline_val_pred, baseline_test_pred = train_baseline(
        x_train, y_train_int, x_val, y_val_int, x_test, y_test_int
    )
    rows.append(baseline_row)
    predictions_by_model[baseline_row["model"]] = (baseline_val_pred, baseline_test_pred)

    cnn, cnn_seconds, cnn_history = fit_neural_model(
        "cnn_cifar10", make_cnn(), x_train, y_train, x_val, y_val, epochs
    )
    save_curves(cnn_history, "cnn_curves.png", "CNN trained from scratch")
    cnn_val_pred = predict_classes(cnn, x_val)
    cnn_test_pred = predict_classes(cnn, x_test)
    cnn_row = metric_row(
        "CNN from scratch", y_test_int, cnn_test_pred, cnn_seconds,
        cnn.count_params(), accuracy_score(y_val_int, cnn_val_pred),
    )
    rows.append(cnn_row)
    predictions_by_model[cnn_row["model"]] = (cnn_val_pred, cnn_test_pred)

    deep_cnn, deep_seconds, deep_history = fit_neural_model(
        "cnn_cifar10_deep", make_deep_cnn(), x_train, y_train, x_val, y_val, epochs
    )
    save_curves(deep_history, "deep_cnn_curves.png", "Deeper CNN trained from scratch")
    deep_val_pred = predict_classes(deep_cnn, x_val)
    deep_test_pred = predict_classes(deep_cnn, x_test)
    deep_row = metric_row(
        "Deep CNN from scratch", y_test_int, deep_test_pred, deep_seconds,
        deep_cnn.count_params(), accuracy_score(y_val_int, deep_val_pred),
    )
    rows.append(deep_row)
    predictions_by_model[deep_row["model"]] = (deep_val_pred, deep_test_pred)

    cnn_candidates = {
        "CNN from scratch": cnn,
        "Deep CNN from scratch": deep_cnn,
    }
    if include_transfer_learning:
        transfer_model, mobile_base = make_transfer_learning_model()
        transfer_model, transfer_seconds, transfer_history = fit_transfer_learning_model(
            "cnn_cifar10_mobilenetv2",
            transfer_model,
            mobile_base,
            x_train,
            y_train,
            x_val,
            y_val,
            epochs,
        )
        save_curves(
            transfer_history,
            "mobilenetv2_transfer_curves.png",
            "MobileNetV2 transfer learning",
        )
        transfer_val_pred = predict_classes(transfer_model, x_val)
        transfer_test_pred = predict_classes(transfer_model, x_test)
        transfer_row = metric_row(
            "MobileNetV2 transfer learning",
            y_test_int,
            transfer_test_pred,
            transfer_seconds,
            transfer_model.count_params(),
            accuracy_score(y_val_int, transfer_val_pred),
        )
        rows.append(transfer_row)
        predictions_by_model[transfer_row["model"]] = (transfer_val_pred, transfer_test_pred)
        cnn_candidates[transfer_row["model"]] = transfer_model

    selected_cnn_name = max(
        (row for row in rows if row["model"] in cnn_candidates),
        key=lambda row: row["validation_accuracy"],
    )["model"]
    cnn_candidates[selected_cnn_name].save(MODEL_DIR / "cnn_cifar10.keras")
    (RESULT_DIR / "selected_cnn_model.txt").write_text(selected_cnn_name, encoding="utf-8")

    with (RESULT_DIR / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Choose the displayed best model by validation accuracy, then report its
    # test results. The test set does not determine which model is selected.
    selected_name = max(rows, key=lambda row: row["validation_accuracy"])["model"]
    selected_test_predictions = predictions_by_model[selected_name][1]
    (RESULT_DIR / "selected_model.txt").write_text(selected_name, encoding="utf-8")
    selected_model = cnn_candidates.get(selected_name)
    if selected_model is not None:
        save_confusion_and_errors(selected_model, x_test, y_test_int, selected_test_predictions)
    else:
        # The baseline has no end-to-end image model; plot its errors directly.
        matrix = confusion_matrix(y_test_int, selected_test_predictions, labels=list(range(len(CLASS_NAMES))))
        display = ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES)
        fig, ax = plt.subplots(figsize=(9, 9))
        display.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
        ax.set_title("Baseline confusion matrix — selected by validation accuracy")
        fig.tight_layout()
        fig.savefig(IMAGE_DIR / "confusion_matrix.png", dpi=170)
        plt.close(fig)
        np.savetxt(RESULT_DIR / "confusion_matrix.csv", matrix, delimiter=",", fmt="%d")
        wrong = np.flatnonzero(y_test_int != selected_test_predictions)[:20]
        if len(wrong):
            fig, axes = plt.subplots(4, 5, figsize=(13, 9))
            for index, ax in enumerate(axes.flat):
                if index >= len(wrong):
                    ax.axis("off")
                    continue
                sample_index = wrong[index]
                ax.imshow(x_test[sample_index])
                ax.set_title(
                    f"true: {CLASS_NAMES[y_test_int[sample_index]]}\n"
                    f"pred: {CLASS_NAMES[selected_test_predictions[sample_index]]}",
                    fontsize=8,
                )
                ax.axis("off")
            fig.suptitle("First 20 baseline misclassified test images")
            fig.tight_layout()
            fig.savefig(IMAGE_DIR / "misclassified.png", dpi=160)
            plt.close(fig)
        (RESULT_DIR / "classification_report.txt").write_text(
            classification_report(y_test_int, selected_test_predictions, target_names=CLASS_NAMES, zero_division=0),
            encoding="utf-8",
        )

    (RESULT_DIR / "run_summary.json").write_text(
        json.dumps({
            "seed": SEED,
            "train_images": len(x_train),
            "validation_images": len(x_val),
            "test_images": len(x_test),
            "selected_by_validation_accuracy": selected_name,
            "selected_cnn_by_validation_accuracy": selected_cnn_name,
            "models": rows,
        }, indent=2),
        encoding="utf-8",
    )
    print("\nTest metrics:")
    for row in rows:
        print(
            f"{row['model']}: accuracy={row['accuracy']:.4f}, "
            f"precision={row['precision_macro']:.4f}, recall={row['recall_macro']:.4f}, "
            f"F1={row['f1_macro']:.4f}, train_seconds={row['training_seconds']:.1f}"
        )
    print(f"Selected by validation accuracy: {selected_name}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10, help="Maximum training epochs for each CNN")
    parser.add_argument(
        "--skip-transfer-learning",
        action="store_true",
        help="Train only randomly initialized CNNs (does not download ImageNet weights)",
    )
    args = parser.parse_args()
    run_experiment(epochs=args.epochs, include_transfer_learning=not args.skip_transfer_learning)
