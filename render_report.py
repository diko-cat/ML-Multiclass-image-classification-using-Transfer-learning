"""Update README results from the latest training run."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parent
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
CLASS_NAMES_RU = [
    "самолёт", "автомобиль", "птица", "кошка", "олень",
    "собака", "лягушка", "лошадь", "корабль", "грузовик",
]


def replace_block(text: str, start: str, end: str, body: str) -> str:
    pattern = re.escape(start) + r".*?" + re.escape(end)
    replacement = f"{start}\n{body}\n{end}"
    updated, count = re.subn(pattern, lambda _match: replacement, text, count=1, flags=re.S)
    if count != 1:
        raise ValueError(f"README markers are missing or duplicated: {start}, {end}")
    return updated


def update_readme() -> None:
    results_dir = ROOT / "results"
    readme_path = ROOT / "README.md"
    with (results_dir / "metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    summary = json.loads((results_dir / "run_summary.json").read_text(encoding="utf-8"))
    by_name = {row["model"]: row for row in rows}

    labels = {
        "Baseline Logistic Regression": "Baseline: Logistic Regression",
        "CNN from scratch": "CNN, обученная с нуля",
        "Deep CNN from scratch": "Глубокая CNN, обученная с нуля",
        "MobileNetV2 transfer learning": "MobileNetV2 с transfer learning",
    }
    table = "\n".join([
        "| Модель | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Параметры | Время обучения |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *[
            f"| {labels.get(row['model'], row['model'])} | {float(row['accuracy']):.4f} | "
            f"{float(row['precision_macro']):.4f} | {float(row['recall_macro']):.4f} | "
            f"{float(row['f1_macro']):.4f} | "
            f"{format(int(float(row['parameters'])), ',').replace(',', ' ')} | "
            f"{float(row['training_seconds']):.1f} с |"
            for row in rows
        ],
    ])

    selected = summary["selected_by_validation_accuracy"]
    selected_row = by_name[selected]
    conclusions = "\n".join([
        f"- По validation accuracy выбрана модель **{labels.get(selected, selected)}**.",
        f"- Её метрики на отдельной test-выборке: accuracy {float(selected_row['accuracy']):.4f}, "
        f"precision (macro) {float(selected_row['precision_macro']):.4f}, "
        f"recall (macro) {float(selected_row['recall_macro']):.4f}, "
        f"F1 (macro) {float(selected_row['f1_macro']):.4f}.",
        f"- Для приложения выбрана **{labels.get(summary['selected_cnn_by_validation_accuracy'], summary['selected_cnn_by_validation_accuracy'])}** "
        f"(validation accuracy {float(by_name[summary['selected_cnn_by_validation_accuracy']]['validation_accuracy']):.4f}).",
        "- Дополнительные эксперименты с числом эпох, аугментацией и анализом ошибок описаны в `results/augmentation_experiments/experiment_report.md`.",
    ])

    confusion_path = results_dir / "confusion_matrix.csv"
    if confusion_path.exists():
        matrix = np.loadtxt(confusion_path, delimiter=",", dtype=int)
        pairs = sorted(
            ((int(matrix[true_id, pred_id]), true_id, pred_id)
             for true_id in range(len(CLASS_NAMES))
             for pred_id in range(len(CLASS_NAMES)) if true_id != pred_id),
            reverse=True,
        )
        top_pairs = [(count, true_id, pred_id) for count, true_id, pred_id in pairs if count > 0][:3]
        if top_pairs:
            pair_text = "; ".join(
                f"{CLASS_NAMES_RU[true_id]} → {CLASS_NAMES_RU[pred_id]}: {count}"
                for count, true_id, pred_id in top_pairs
            )
            analysis = f"Самые частые ошибки на test: {pair_text}. Примеры — в `images/misclassified.png`."
        else:
            analysis = "Ошибочных предсказаний на test не найдено."
    else:
        analysis = "Матрица ошибок появится после запуска обучения."

    text = readme_path.read_text(encoding="utf-8")
    text = replace_block(text, "<!-- GENERATED_METRICS_START -->", "<!-- GENERATED_METRICS_END -->", table)
    text = replace_block(text, "<!-- GENERATED_CONCLUSIONS_START -->", "<!-- GENERATED_CONCLUSIONS_END -->", conclusions)
    text = replace_block(text, "<!-- GENERATED_ERROR_ANALYSIS_START -->", "<!-- GENERATED_ERROR_ANALYSIS_END -->", analysis)
    readme_path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    update_readme()
    print("README.md updated from results/metrics.csv")
