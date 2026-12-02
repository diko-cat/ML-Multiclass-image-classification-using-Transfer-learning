"""Multiclass dog-breed classification with a CNN trained from scratch.

Expected dataset layout (as in the referenced GeeksforGeeks tutorial)::

    data/dog/
    ├── labels.csv              # columns: id, breed
    ├── sample_submission.csv   # column: id
    ├── train/                   # <id>.jpg files
    └── test/                    # <id>.jpg files

Install TensorFlow, pandas, scikit-learn, and matplotlib, then run:

    python multiclass_image_classification.py --data-dir data/dog

The CNN uses randomly initialized weights and is trained only on the supplied
dog-breed dataset. No pretrained model or ImageNet weights are loaded.
"""

from __future__ import annotations

import argparse
import json
import random
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


def image_filename(image_id: object) -> str:
    """Return an image filename, adding .jpg when the id has no extension."""
    name = str(image_id).strip()
    return name if Path(name).suffix else f"{name}.jpg"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a dog-breed CNN from scratch."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/dog"),
        help="Folder containing labels.csv, train/, test/, and optionally sample_submission.csv.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def read_training_data(data_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    labels_path = data_dir / "labels.csv"
    train_dir = data_dir / "train"
    if not labels_path.is_file():
        raise FileNotFoundError(f"Labels CSV not found: {labels_path}")
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Training image folder not found: {train_dir}")

    labels = pd.read_csv(labels_path)
    required_columns = {"id", "breed"}
    if not required_columns.issubset(labels.columns):
        raise ValueError(
            f"{labels_path} must contain columns 'id' and 'breed'; "
            f"found: {list(labels.columns)}"
        )

    labels = labels[["id", "breed"]].dropna().copy()
    labels["filename"] = labels["id"].map(image_filename)
    labels["breed"] = labels["breed"].astype(str)
    missing = [name for name in labels["filename"] if not (train_dir / name).is_file()]
    if missing:
        sample = ", ".join(missing[:5])
        raise FileNotFoundError(
            f"{len(missing)} training image(s) listed in labels.csv are missing. "
            f"Examples: {sample}"
        )

    class_names = sorted(labels["breed"].unique().tolist())
    if len(class_names) < 2:
        raise ValueError("At least two distinct breeds are required for classification.")
    class_to_index = {name: index for index, name in enumerate(class_names)}
    labels["class_index"] = labels["breed"].map(class_to_index).astype("int32")
    return labels, class_names


def decode_and_resize(path: tf.Tensor, image_size: int) -> tf.Tensor:
    image_bytes = tf.io.read_file(path)
    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, [image_size, image_size])
    return tf.cast(image, tf.float32)


def make_labeled_dataset(
    filenames: list[str],
    class_indices: np.ndarray,
    train_dir: Path,
    image_size: int,
    batch_size: int,
    training: bool,
    seed: int,
) -> tf.data.Dataset:
    paths = [str(train_dir / name) for name in filenames]
    dataset = tf.data.Dataset.from_tensor_slices((paths, class_indices))
    if training:
        dataset = dataset.shuffle(
            buffer_size=len(paths), seed=seed, reshuffle_each_iteration=True
        )

    def load_example(path: tf.Tensor, label: tf.Tensor):
        return decode_and_resize(path, image_size), label

    dataset = dataset.map(load_example, num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def make_prediction_dataset(
    filenames: list[str], image_dir: Path, image_size: int, batch_size: int
) -> tf.data.Dataset:
    paths = [str(image_dir / name) for name in filenames]
    dataset = tf.data.Dataset.from_tensor_slices(paths)
    dataset = dataset.map(
        lambda path: decode_and_resize(path, image_size),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_model(image_size: int, class_count: int) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(image_size, image_size, 3), name="image")
    x = tf.keras.layers.Rescaling(1.0 / 255.0, name="normalize_pixels")(inputs)
    x = tf.keras.layers.RandomFlip("horizontal")(x)
    x = tf.keras.layers.RandomRotation(0.08)(x)
    x = tf.keras.layers.RandomZoom(0.1)(x)

    for filters in (32, 64, 128, 256):
        x = tf.keras.layers.Conv2D(
            filters, 3, padding="same", use_bias=False,
            kernel_initializer="he_normal",
        )(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.Conv2D(
            filters, 3, padding="same", use_bias=False,
            kernel_initializer="he_normal",
        )(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
        x = tf.keras.layers.Dropout(0.15)(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(256, activation="relu", kernel_initializer="he_normal")(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(class_count, activation="softmax", name="breed")(x)
    return tf.keras.Model(inputs, outputs, name="dog_breed_cnn_from_scratch")


def training_callbacks(model_path: Path) -> list[tf.keras.callbacks.Callback]:
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            min_delta=0.001,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=3, min_lr=1e-7, verbose=1
        ),
    ]


def save_training_plot(history: dict[str, list[float]], output_path: Path) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(12, 10))
    axes[0].plot(history.get("accuracy", []), label="Train accuracy")
    axes[0].plot(history.get("val_accuracy", []), label="Validation accuracy")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(history.get("loss", []), label="Train loss")
    axes[1].plot(history.get("val_loss", []), label="Validation loss")
    axes[1].set_ylabel("Categorical cross-entropy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def evaluate_model(
    model: tf.keras.Model,
    validation_dataset: tf.data.Dataset,
    validation_indices: np.ndarray,
    class_names: list[str],
    output_dir: Path,
) -> None:
    loss, accuracy = model.evaluate(validation_dataset, verbose=1)
    predictions = model.predict(validation_dataset, verbose=1).argmax(axis=1)
    report = classification_report(
        validation_indices,
        predictions,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0,
    )
    (output_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    matrix = confusion_matrix(
        validation_indices, predictions, labels=np.arange(len(class_names))
    )
    pd.DataFrame(matrix, index=class_names, columns=class_names).to_csv(
        output_dir / "confusion_matrix.csv", encoding="utf-8"
    )
    print(f"Validation loss: {loss:.4f}")
    print(f"Validation accuracy: {accuracy:.4%}")
    print(f"Detailed report: {output_dir / 'classification_report.txt'}")


def create_submission(
    model: tf.keras.Model,
    data_dir: Path,
    output_dir: Path,
    class_names: list[str],
    image_size: int,
    batch_size: int,
) -> None:
    sample_path = data_dir / "sample_submission.csv"
    test_dir = data_dir / "test"
    if not sample_path.is_file() or not test_dir.is_dir():
        warnings.warn(
            "sample_submission.csv or test/ is missing; skipping test predictions."
        )
        return

    sample = pd.read_csv(sample_path)
    if "id" not in sample.columns:
        raise ValueError(f"{sample_path} must contain an 'id' column.")
    filenames = sample["id"].map(image_filename).tolist()
    missing = [name for name in filenames if not (test_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} test image(s) from sample_submission.csv are missing. "
            f"Examples: {', '.join(missing[:5])}"
        )

    dataset = make_prediction_dataset(filenames, test_dir, image_size, batch_size)
    predicted_indices = model.predict(dataset, verbose=1).argmax(axis=1)
    submission = pd.DataFrame(
        {
            "image_id": filenames,
            "label": predicted_indices,
            "breed": [class_names[index] for index in predicted_indices],
        }
    )
    submission.to_csv(output_dir / "submission.csv", index=False)
    print(f"Test predictions saved to {output_dir / 'submission.csv'}")


def main() -> None:
    args = parse_args()
    if args.image_size < 32:
        raise ValueError("--image-size must be at least 32.")
    if not 0.0 < args.validation_split < 1.0:
        raise ValueError("--validation-split must be between 0 and 1.")

    set_random_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_dir = args.data_dir / "train"
    labels, class_names = read_training_data(args.data_dir)
    train_rows, validation_rows = train_test_split(
        labels,
        test_size=args.validation_split,
        random_state=args.seed,
        stratify=labels["class_index"],
    )

    train_dataset = make_labeled_dataset(
        train_rows["filename"].tolist(),
        train_rows["class_index"].to_numpy(dtype=np.int32),
        train_dir,
        args.image_size,
        args.batch_size,
        training=True,
        seed=args.seed,
    )
    validation_dataset = make_labeled_dataset(
        validation_rows["filename"].tolist(),
        validation_rows["class_index"].to_numpy(dtype=np.int32),
        train_dir,
        args.image_size,
        args.batch_size,
        training=False,
        seed=args.seed,
    )
    validation_indices = validation_rows["class_index"].to_numpy(dtype=np.int32)
    model_path = args.output_dir / "dog_breed_classifier.keras"
    model = build_model(args.image_size, len(class_names))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=args.epochs,
        callbacks=training_callbacks(model_path),
    ).history
    save_training_plot(history, args.output_dir / "training_curves.png")
    (args.output_dir / "class_names.json").write_text(
        json.dumps(class_names, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Reload the checkpoint with the highest validation accuracy.
    best_model = tf.keras.models.load_model(model_path)
    evaluate_model(
        best_model,
        validation_dataset,
        validation_indices,
        class_names,
        args.output_dir,
    )
    create_submission(
        best_model,
        args.data_dir,
        args.output_dir,
        class_names,
        args.image_size,
        args.batch_size,
    )


if __name__ == "__main__":
    main()
