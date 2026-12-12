"""Train comparable CNNs on CIFAR-100 and STL-10."""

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
import tensorflow_datasets as tfds
from sklearn.model_selection import train_test_split


SEED = 42
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "tfds"
MODEL_DIR = ROOT / "models" / "additional_datasets"
RESULT_DIR = ROOT / "results" / "additional_datasets"
DATASET_NAMES = ("cifar100", "stl10")


def set_seeds() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    tf.keras.utils.set_random_seed(SEED)


def prepare_folders() -> None:
    for folder in (DATA_DIR, MODEL_DIR, RESULT_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def collect_tfds_split(dataset_name: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Read one labeled TensorFlow Datasets split into NumPy arrays."""
    dataset = tfds.load(
        dataset_name,
        split=split,
        as_supervised=True,
        shuffle_files=False,
        data_dir=str(DATA_DIR),
    )
    image_batches: list[np.ndarray] = []
    label_batches: list[np.ndarray] = []
    for images, labels in tfds.as_numpy(dataset.batch(64)):
        image_batches.append(images)
        label_batches.append(labels)
    if not image_batches:
        raise ValueError(f"The {dataset_name!r} {split!r} split is empty.")
    return np.concatenate(image_batches), np.concatenate(label_batches)


def load_dataset(dataset_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if dataset_name == "cifar100":
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar100.load_data(
            label_mode="fine"
        )
    elif dataset_name == "stl10":
        x_train, y_train = collect_tfds_split("stl10", "train")
        x_test, y_test = collect_tfds_split("stl10", "test")
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    y_train = np.asarray(y_train).reshape(-1).astype("int64")
    y_test = np.asarray(y_test).reshape(-1).astype("int64")
    return x_train, y_train, x_test, y_test


def split_training_data(
    x_train: np.ndarray, y_train: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return train_test_split(
        x_train,
        y_train,
        test_size=0.15,
        random_state=SEED,
        stratify=y_train,
    )


def make_model(input_shape: tuple[int, int, int], class_count: int) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=input_shape, dtype=tf.uint8, name="image_uint8")
    x = tf.keras.layers.Rescaling(1.0 / 255.0)(inputs)
    x = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=SEED),
            tf.keras.layers.RandomRotation(0.06, seed=SEED + 1),
        ],
        name="train_only_augmentation",
    )(x)

    # The 96x96 STL-10 images get one extra convolutional block; CIFAR-100
    # keeps the same three-block input scale as the CIFAR-10 experiment.
    widths = (32, 64, 128, 256) if input_shape[0] >= 64 else (32, 64, 128)
    for filters in widths:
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
    outputs = tf.keras.layers.Dense(class_count, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name=f"{input_shape[0]}px_cnn_{class_count}_classes")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def as_tf_dataset(
    images: np.ndarray, labels: np.ndarray, batch_size: int, *, shuffle: bool = False
) -> tf.data.Dataset:
    dataset = tf.data.Dataset.from_tensor_slices((images, labels))
    if shuffle:
        dataset = dataset.shuffle(len(images), seed=SEED, reshuffle_each_iteration=True)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def save_curves(history: dict[str, list[float]], dataset_name: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for metric, ax, label in (("loss", axes[0], "Loss"), ("accuracy", axes[1], "Accuracy")):
        ax.plot(history[metric], label="train")
        ax.plot(history[f"val_{metric}"], label="validation")
        ax.set(xlabel="Epoch", ylabel=label, title=label)
        ax.legend()
    fig.suptitle(f"{dataset_name.upper()} training curves")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / f"{dataset_name}_curves.png", dpi=160)
    plt.close(fig)


def train_one(dataset_name: str, epochs: int, batch_size: int) -> dict:
    print(f"\nLoading {dataset_name.upper()}...")
    x_train_all, y_train_all, x_test, y_test = load_dataset(dataset_name)
    x_train, x_val, y_train, y_val = split_training_data(x_train_all, y_train_all)
    input_shape = tuple(int(dimension) for dimension in x_train.shape[1:])
    class_count = 100 if dataset_name == "cifar100" else 10

    model = make_model(input_shape, class_count)
    model_path = MODEL_DIR / f"{dataset_name}.keras"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path), monitor="val_loss", save_best_only=True
        ),
    ]

    start = time.perf_counter()
    history = model.fit(
        as_tf_dataset(x_train, y_train, batch_size, shuffle=True),
        validation_data=as_tf_dataset(x_val, y_val, batch_size),
        epochs=epochs,
        callbacks=callbacks,
        verbose=2,
    )
    training_seconds = time.perf_counter() - start
    best_model = tf.keras.models.load_model(model_path)
    test_metrics = best_model.evaluate(
        as_tf_dataset(x_test, y_test, batch_size), return_dict=True, verbose=0
    )

    best_epoch_index = int(np.argmin(history.history["val_loss"]))
    row = {
        "dataset": dataset_name,
        "image_shape": list(input_shape),
        "classes": class_count,
        "train_images": int(len(x_train)),
        "validation_images": int(len(x_val)),
        "test_images": int(len(x_test)),
        "best_epoch": best_epoch_index + 1,
        "validation_accuracy": float(history.history["val_accuracy"][best_epoch_index]),
        "test_accuracy": float(test_metrics["accuracy"]),
        "test_loss": float(test_metrics["loss"]),
        "parameters": int(best_model.count_params()),
        "training_seconds": float(training_seconds),
        "model_path": str(model_path.relative_to(ROOT)),
    }
    save_curves(history.history, dataset_name)
    (RESULT_DIR / f"{dataset_name}_metrics.json").write_text(
        json.dumps(row, indent=2), encoding="utf-8"
    )
    print(
        f"{dataset_name.upper()}: validation_accuracy={row['validation_accuracy']:.4f}, "
        f"test_accuracy={row['test_accuracy']:.4f}, "
        f"training_seconds={training_seconds:.1f}"
    )
    return row


def run(epochs: int, batch_size: int, selected_dataset: str) -> list[dict]:
    prepare_folders()
    set_seeds()
    dataset_names = DATASET_NAMES if selected_dataset == "all" else (selected_dataset,)
    rows = [train_one(name, epochs, batch_size) for name in dataset_names]

    with (RESULT_DIR / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("all", *DATASET_NAMES),
        default="all",
        help="Which additional dataset to train on (default: both)",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Maximum epochs per dataset")
    parser.add_argument("--batch-size", type=int, default=64)
    arguments = parser.parse_args()
    if arguments.epochs < 1 or arguments.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive integers")
    run(arguments.epochs, arguments.batch_size, arguments.dataset)
