"""Gradio demo for the CIFAR-10 CNN trained from scratch."""

from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image
import tensorflow as tf


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "cnn_cifar10.keras"
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def load_model() -> tf.keras.Model:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Модель не найдена: {MODEL_PATH}. Сначала выполните "
            "notebooks/cnn_from_scratch.ipynb или train.py."
        )
    return tf.keras.models.load_model(MODEL_PATH)


model = load_model()


def predict(image: Image.Image) -> dict[str, float]:
    if image is None:
        return {}
    rgb = image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
    batch = np.asarray(rgb, dtype=np.uint8)[None, ...]
    probabilities = model.predict(batch, verbose=0)[0]
    top_indices = np.argsort(probabilities)[-3:][::-1]
    return {CLASS_NAMES[index]: float(probabilities[index]) for index in top_indices}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Загрузите изображение"),
    outputs=gr.Label(num_top_classes=3, label="Топ-3 класса"),
    title="CIFAR-10: классификация изображений",
    description=(
        "CNN с лучшей validation accuracy, обученная с нуля, показывает три наиболее вероятных класса. "
        "Датасет обучен на небольших изображениях 32×32, поэтому результат "
        "для произвольных фотографий может быть неточным."
    ),
)


if __name__ == "__main__":
    demo.launch()
python --version
