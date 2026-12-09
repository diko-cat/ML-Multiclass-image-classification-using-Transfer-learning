"""Finalize reports for completed and user-stopped augmentation runs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

from augmentation_experiments import (
    OUTPUT_DIR,
    ROOT,
    pair_error_rows,
    save_history_plot,
    save_pair_examples,
    save_validation_plot,
)
from train import CLASS_NAMES, SEED


PARTIAL_TRANSLATION = {
    "accuracy": [0.4260, 0.5748, 0.6393, 0.6869, 0.7140, 0.7324, 0.7509, 0.7655, 0.7752, 0.7804],
    "loss": [1.5653, 1.1921, 1.0252, 0.9083, 0.8308, 0.7788, 0.7318, 0.6896, 0.6603, 0.6411],
    "val_accuracy": [0.1663, 0.5811, 0.6241, 0.6849, 0.5861, 0.6937, 0.7211, 0.7188, 0.7823, 0.7499],
    "val_loss": [3.4974, 1.2910, 1.1354, 0.9245, 1.3586, 0.9187, 0.8033, 0.8782, 0.6285, 0.7604],
}


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = ROOT / "results" / "run_summary.json"
    old = json.loads(summary_path.read_text(encoding="utf-8"))
    old_deep = next(row for row in old["models"] if row["model"] == "Deep CNN from scratch")
    current = json.loads((OUTPUT_DIR / "training_histories.json").read_text(encoding="utf-8"))["current"]
    histories = {"current": current, "translation (stopped at 10)": PARTIAL_TRANSLATION}
    (OUTPUT_DIR / "partial_translation_history.json").write_text(
        json.dumps({"epochs_completed": 10, "max_epochs": 35, "source": "captured training log", "history": PARTIAL_TRANSLATION}, indent=2),
        encoding="utf-8",
    )

    with (OUTPUT_DIR / "validation_metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
        current_row = next(csv.DictReader(handle))
    translation_row = {
        "variant": "translation",
        "augmentation": "Flip + translation + mild rotation (user-stopped)",
        "max_epochs": 35,
        "epochs_run": 10,
        "best_epoch": 9,
        "validation_accuracy": max(PARTIAL_TRANSLATION["val_accuracy"]),
        "validation_loss": min(PARTIAL_TRANSLATION["val_loss"]),
        "training_seconds": "",
    }
    current_row["status"] = "completed"
    translation_row["status"] = "stopped_by_user"
    fields = [
        "variant", "status", "augmentation", "max_epochs", "epochs_run", "best_epoch",
        "validation_accuracy", "validation_loss", "training_seconds",
    ]
    with (OUTPUT_DIR / "validation_metrics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow({key: current_row.get(key, "") for key in fields})
        writer.writerow(translation_row)

    save_validation_plot([current_row, translation_row], old_deep["validation_accuracy"], 35)
    save_history_plot(histories)

    (_, _), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    model_path = OUTPUT_DIR / "checkpoints" / "current.keras"
    model = tf.keras.models.load_model(model_path)
    probabilities = model.predict(x_test, batch_size=128, verbose=0)
    predictions = probabilities.argmax(axis=1)
    y_true = y_test.reshape(-1)
    matrix = confusion_matrix(y_true, predictions, labels=list(range(len(CLASS_NAMES))))
    np.savetxt(OUTPUT_DIR / "confusion_matrix.csv", matrix, delimiter=",", fmt="%d")
    display = ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(9, 9))
    display.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
    ax.set_title("35-epoch CNN: test confusion matrix")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=170)
    plt.close(fig)
    (OUTPUT_DIR / "classification_report.txt").write_text(
        classification_report(y_true, predictions, labels=list(range(len(CLASS_NAMES))),
                              target_names=CLASS_NAMES, zero_division=0),
        encoding="utf-8",
    )
    save_pair_examples(x_test, y_true, probabilities, predictions)

    pair_rows = pair_error_rows(matrix, "current_augmentation_35_epochs")
    old_matrix = np.loadtxt(ROOT / "results" / "confusion_matrix.csv", delimiter=",", dtype=int)
    pair_rows.extend(pair_error_rows(old_matrix, "existing_20_epoch_model"))
    with (OUTPUT_DIR / "pair_errors.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pair_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pair_rows)

    test_accuracy = float(np.mean(predictions == y_true))
    output_report = classification_report(
        y_true, predictions, labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    selected_row = {
        "accuracy": test_accuracy,
        "precision_macro": float(output_report["macro avg"]["precision"]),
        "recall_macro": float(output_report["macro avg"]["recall"]),
        "f1_macro": float(output_report["macro avg"]["f1-score"]),
    }
    top_confusions = sorted(
        ((int(matrix[i, j]), i, j) for i in range(len(CLASS_NAMES))
         for j in range(len(CLASS_NAMES)) if i != j), reverse=True
    )[:5]
    report_data = {
        "seed": SEED,
        "train_images": 42500,
        "validation_images": 7500,
        "test_images": len(y_true),
        "max_epochs": 35,
        "selection_rule": "validation accuracy; the test set was evaluated only for the completed current-augmentation model",
        "existing_model": {
            "epochs_from_original_run": 20,
            "validation_accuracy": old_deep["validation_accuracy"],
            "test_accuracy": old_deep["accuracy"],
        },
        "runs": [
            {
                "variant": "current",
                "status": "completed",
                "epochs_run": int(current_row["epochs_run"]),
                "best_epoch": int(current_row["best_epoch"]),
                "validation_accuracy": float(current_row["validation_accuracy"]),
                "test_metrics": selected_row,
                "checkpoint": "results/augmentation_experiments/checkpoints/current.keras",
            },
            {
                "variant": "translation",
                "status": "stopped_by_user",
                "epochs_run": 10,
                "max_epochs": 35,
                "best_epoch": 9,
                "best_validation_accuracy": max(PARTIAL_TRANSLATION["val_accuracy"]),
                "test_evaluation": "not run because this variant was incomplete",
            },
        ],
        "selected_completed_variant": "current",
        "top_test_confusions": [
            {"count": count, "true": CLASS_NAMES[true_id], "predicted": CLASS_NAMES[pred_id]}
            for count, true_id, pred_id in top_confusions
        ],
        "pair_errors": pair_rows,
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(report_data, indent=2), encoding="utf-8")
    print(json.dumps(report_data, indent=2))


if __name__ == "__main__":
    main()
