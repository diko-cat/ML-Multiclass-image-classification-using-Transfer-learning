"""Compare longer CIFAR-10 training runs with controlled augmentation variants."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from train import CLASS_NAMES, SEED


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "results" / "augmentation_experiments"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
PAIR_IDS = ((3, 5, "cat_dog"), (1, 9, "automobile_truck"))
CONFIGURATIONS = {
    "current": "Current: flip + rotation + zoom",
    "translation": "Flip + translation + mild rotation",
}


def make_augmentation(variant: str) -> tf.keras.Sequential:
    layers: list[tf.keras.layers.Layer] = []
    if variant == "no_augmentation":
        pass
    elif variant == "current":
        layers = [
            tf.keras.layers.RandomFlip("horizontal", seed=SEED),
            tf.keras.layers.RandomRotation(0.08, seed=SEED + 1),
            tf.keras.layers.RandomZoom(0.10, seed=SEED + 2),
        ]
    elif variant == "translation":
        layers = [
            tf.keras.layers.RandomFlip("horizontal", seed=SEED),
            tf.keras.layers.RandomTranslation(
                0.10, 0.10, fill_mode="reflect", seed=SEED + 1
            ),
            tf.keras.layers.RandomRotation(0.04, seed=SEED + 2),
        ]
    else:
        raise ValueError(f"Unknown augmentation variant: {variant}")
    return tf.keras.Sequential(layers, name=f"{variant}_augmentation")


def make_deep_cnn(variant: str) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(32, 32, 3), dtype=tf.uint8, name="image_uint8")
    x = tf.keras.layers.Rescaling(1.0 / 255.0)(inputs)
    x = make_augmentation(variant)(x)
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
    model = tf.keras.Model(inputs, outputs, name=f"cifar10_deep_{variant}")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def set_seeds() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    tf.keras.utils.set_random_seed(SEED)


def write_metrics(rows: list[dict]) -> None:
    fields = [
        "variant", "augmentation", "max_epochs", "epochs_run", "best_epoch",
        "validation_accuracy", "validation_loss", "training_seconds",
    ]
    with (OUTPUT_DIR / "validation_metrics.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in rows)


def save_validation_plot(rows: list[dict], baseline_accuracy: float, epochs: int) -> None:
    names = []
    for row in rows:
        if row.get("status") == "stopped_by_user":
            names.append(f"{row['variant']}\n(stopped {row['epochs_run']}/{row['max_epochs']})")
        else:
            names.append(f"{row['variant']}\n({row.get('epochs_run', epochs)}/{epochs} epochs)")
    values = [float(row["validation_accuracy"]) for row in rows]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, values, color="#4472C4")
    ax.axhline(
        baseline_accuracy, color="#C0504D", linestyle="--", linewidth=1.5,
        label=f"Existing 20-epoch model: {baseline_accuracy:.4f}",
    )
    ax.set_ylim(max(0.0, min(values + [baseline_accuracy]) - 0.04), 1.0)
    ax.set_ylabel("Validation accuracy")
    ax.set_title(f"Deep CNN: augmentation comparison (max {epochs} epochs)")
    ax.tick_params(axis="x", rotation=15)
    ax.legend()
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.003, f"{value:.4f}",
                ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "validation_comparison.png", dpi=170)
    plt.close(fig)


def save_history_plot(histories: dict[str, dict[str, list[float]]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, history in histories.items():
        epochs = np.arange(1, len(history["val_accuracy"]) + 1)
        axes[0].plot(epochs, history["accuracy"], alpha=0.7, label=f"{name} train")
        axes[0].plot(epochs, history["val_accuracy"], label=f"{name} val")
        axes[1].plot(epochs, history["loss"], alpha=0.7, label=f"{name} train")
        axes[1].plot(epochs, history["val_loss"], label=f"{name} val")
    axes[0].set(xlabel="Epoch", ylabel="Accuracy", title="Accuracy")
    axes[1].set(xlabel="Epoch", ylabel="Cross-entropy", title="Loss")
    for ax in axes:
        ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.2)
    fig.suptitle("Training histories by augmentation variant")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "training_histories.png", dpi=170)
    plt.close(fig)


def pair_error_rows(matrix: np.ndarray, model_name: str) -> list[dict]:
    rows = []
    for first_id, second_id, pair_name in PAIR_IDS:
        first_to_second = int(matrix[first_id, second_id])
        second_to_first = int(matrix[second_id, first_id])
        rows.append({
            "model": model_name,
            "pair": pair_name,
            "first_to_second": first_to_second,
            "second_to_first": second_to_first,
            "total_pair_confusions": first_to_second + second_to_first,
            "pair_error_rate_percent": 100.0 * (first_to_second + second_to_first) / 2000,
        })
    return rows


def save_pair_examples(images: np.ndarray, labels: np.ndarray,
                       probabilities: np.ndarray, predictions: np.ndarray) -> None:
    true_labels = labels.reshape(-1)
    directions = ((3, 5), (5, 3), (1, 9), (9, 1))
    fig, axes = plt.subplots(4, 6, figsize=(14, 9))
    for row_id, (true_id, pred_id) in enumerate(directions):
        indices = np.flatnonzero((true_labels == true_id) & (predictions == pred_id))[:6]
        for col_id, ax in enumerate(axes[row_id]):
            if col_id >= len(indices):
                ax.axis("off")
                continue
            sample_id = int(indices[col_id])
            ax.imshow(images[sample_id])
            confidence = float(probabilities[sample_id, pred_id])
            ax.set_title(f"{CLASS_NAMES[true_id]} → {CLASS_NAMES[pred_id]}\n{confidence:.2f}",
                         fontsize=8)
            ax.axis("off")
        axes[row_id, 0].set_ylabel(
            f"{CLASS_NAMES[true_id]} → {CLASS_NAMES[pred_id]}", fontsize=9
        )
    fig.suptitle("Examples from the two requested confusion pairs")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "pair_error_examples.png", dpi=170)
    plt.close(fig)


def run_experiments(epochs: int) -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    set_seeds()
    (x_train_all, y_train_all), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    x_train, x_val, y_train_int, y_val_int = train_test_split(
        x_train_all, y_train_all.reshape(-1), test_size=0.15,
        random_state=SEED, stratify=y_train_all.reshape(-1),
    )
    y_train = tf.keras.utils.to_categorical(y_train_int, len(CLASS_NAMES))
    y_val = tf.keras.utils.to_categorical(y_val_int, len(CLASS_NAMES))
    rows: list[dict] = []
    histories: dict[str, dict[str, list[float]]] = {}

    for variant, label in CONFIGURATIONS.items():
        print(f"\n=== {label}; max epochs={epochs} ===", flush=True)
        tf.keras.backend.clear_session()
        set_seeds()
        model = make_deep_cnn(variant)
        checkpoint = CHECKPOINT_DIR / f"{variant}.keras"
        start = time.perf_counter()
        history = model.fit(
            x_train, y_train,
            validation_data=(x_val, y_val),
            epochs=epochs,
            batch_size=128,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=5, restore_best_weights=True
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6
                ),
                tf.keras.callbacks.ModelCheckpoint(
                    str(checkpoint), monitor="val_accuracy", mode="max", save_best_only=True
                ),
            ],
            verbose=2,
        )
        seconds = time.perf_counter() - start
        history_dict = {key: [float(value) for value in values]
                        for key, values in history.history.items()}
        histories[variant] = history_dict
        best_epoch = int(np.argmax(history_dict["val_accuracy"]) + 1)
        row = {
            "variant": variant,
            "augmentation": label,
            "max_epochs": epochs,
            "epochs_run": len(history_dict["val_loss"]),
            "best_epoch": best_epoch,
            "validation_accuracy": float(history_dict["val_accuracy"][best_epoch - 1]),
            "validation_loss": float(history_dict["val_loss"][best_epoch - 1]),
            "training_seconds": round(seconds, 1),
        }
        rows.append(row)
        (OUTPUT_DIR / "training_histories.json").write_text(
            json.dumps(histories, indent=2), encoding="utf-8"
        )
        write_metrics(rows)
        print(f"Best validation accuracy={row['validation_accuracy']:.4f} "
              f"at epoch {best_epoch}; trained {row['epochs_run']} epochs", flush=True)
        del model, history

    baseline_summary_path = ROOT / "results" / "run_summary.json"
    baseline_summary = json.loads(baseline_summary_path.read_text(encoding="utf-8"))
    baseline_deep = next(
        row for row in baseline_summary["models"] if row["model"] == "Deep CNN from scratch"
    )
    save_validation_plot(rows, baseline_deep["validation_accuracy"], epochs)
    save_history_plot(histories)

    winner = max(rows, key=lambda row: row["validation_accuracy"])
    best_model = tf.keras.models.load_model(CHECKPOINT_DIR / f"{winner['variant']}.keras")
    probabilities = best_model.predict(x_test, batch_size=128, verbose=0)
    predictions = probabilities.argmax(axis=1)
    y_test_int = y_test.reshape(-1)
    matrix = confusion_matrix(y_test_int, predictions, labels=list(range(len(CLASS_NAMES))))
    np.savetxt(OUTPUT_DIR / "confusion_matrix.csv", matrix, delimiter=",", fmt="%d")
    report = classification_report(
        y_test_int, predictions, labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES, zero_division=0,
    )
    (OUTPUT_DIR / "classification_report.txt").write_text(report, encoding="utf-8")
    pair_rows = pair_error_rows(matrix, winner["variant"])
    old_matrix = np.loadtxt(ROOT / "results" / "confusion_matrix.csv", delimiter=",", dtype=int)
    pair_rows.extend(pair_error_rows(old_matrix, "existing_20_epoch_model"))
    with (OUTPUT_DIR / "pair_errors.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pair_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pair_rows)
    save_pair_examples(x_test, y_test_int, probabilities, predictions)

    selected_test_metrics = {
        "accuracy": float(np.mean(predictions == y_test_int)),
        "selected_by": "validation_accuracy",
        "selected_variant": winner["variant"],
    }
    report_data = {
        "seed": SEED,
        "train_images": len(x_train),
        "validation_images": len(x_val),
        "test_images": len(x_test),
        "max_epochs": epochs,
        "early_stopping_patience": 5,
        "existing_model_validation_accuracy": float(baseline_deep["validation_accuracy"]),
        "existing_model_test_accuracy": float(baseline_deep["accuracy"]),
        "validation_runs": rows,
        "selected_variant": winner["variant"],
        "selected_test_metrics": selected_test_metrics,
        "pair_errors": pair_rows,
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(report_data, indent=2), encoding="utf-8")
    best_model.save(OUTPUT_DIR / "best_model.keras")
    for path in CHECKPOINT_DIR.glob("*.keras"):
        if path.stem != winner["variant"]:
            path.unlink()
    print("\nSelected by validation accuracy:", winner["variant"])
    print(f"Selected model test accuracy: {selected_test_metrics['accuracy']:.4f}")
    for row in pair_rows:
        print(row)
    return report_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=35,
                        help="Maximum training epochs for each augmentation variant")
    args = parser.parse_args()
    run_experiments(epochs=args.epochs)
