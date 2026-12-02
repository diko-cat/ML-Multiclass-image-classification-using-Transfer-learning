# Классификация изображений CIFAR-10: CNN с нуля

## Цель

Обучить свёрточную нейронную сеть распознавать 10 классов изображений CIFAR-10. Все веса CNN изначально случайные: предобученные модели и веса ImageNet не используются.

## Данные

CIFAR-10 содержит 60 000 цветных изображений размером 32×32 пикселя: 50 000 изображений для обучения и 10 000 для тестирования. Классы: самолёт, автомобиль, птица, кошка, олень, собака, лягушка, лошадь, корабль и грузовик. Датасет загружается через `tf.keras.datasets.cifar10`.

Из официальной обучающей части 15% выделяется в validation выборку со стратификацией по классам. Официальная test выборка используется только для итоговой оценки.

## Модель и обучение

С нуля обучаются две разные CNN, а их результаты сравниваются с Logistic Regression baseline:

- CNN из трёх свёрточных блоков с 32, 64 и 128 фильтрами;
- более глубокая CNN из четырёх блоков с 32, 64, 128 и 256 фильтрами;
- обе сети используют Batch Normalization, MaxPooling и Dropout;
- Global Average Pooling и полносвязная голова на 10 классов;
- аугментация обучающих изображений: отражение, небольшой поворот и масштабирование;
- Adam, categorical cross-entropy, Early Stopping и сохранение лучшей модели.

У обеих CNN начальные веса случайные. Ни одна из сетей не загружает готовые веса. Logistic Regression baseline обучается отдельно на уменьшенных пикселях. Приложение использует CNN с лучшей validation accuracy.

### Примеры и графики

![Примеры изображений CIFAR-10](images/examples.png)

![Баланс классов CIFAR-10](images/class_balance.png)

Кривые обучения CNN с тремя и четырьмя блоками:

![Кривые обучения CNN](images/cnn_curves.png)

![Кривые обучения глубокой CNN](images/deep_cnn_curves.png)

## Установка и запуск

```bash
pip install -r requirements.txt
python train.py --epochs 20
python render_report.py
```

При первом запуске Keras загрузит CIFAR-10. CNN с лучшей validation accuracy сохраняется в `models/cnn_cifar10.keras`; обе модели и их графики сохраняются отдельно в `models/` и `images/`. Сводки и метрики находятся в `results/`.
`render_report.py` переносит итоговые метрики и анализ ошибок из `results/` в README.

Запуск приложения после обучения:

```bash
python app.py
```

Приложение принимает изображение, приводит его к размеру 32×32 и показывает три наиболее вероятных класса. Так как CNN обучена на маленьких изображениях CIFAR-10, качество на обычных фотографиях может быть ниже.

## Дополнительный вариант: породы собак

`multiclass_image_classification.py` обучает отдельную CNN с нуля на датасете пород собак. Для запуска нужны `data/dog/labels.csv` с колонками `id` и `breed`, изображения в `data/dog/train/` и, для тестовых предсказаний, `data/dog/test/` вместе с `sample_submission.csv`.

```bash
python multiclass_image_classification.py --data-dir data/dog --image-size 128 --epochs 25
```

Эта CNN тоже использует случайные начальные веса и не загружает ImageNet. Модель и отчёты сохраняются в `output/`. Архив `multiclass_image_classification.zip` содержит копию этого скрипта.

## Метрики

Обе CNN и baseline оцениваются на одной официальной test выборке. Для матрицы ошибок лучшая модель выбирается по validation accuracy. Приложение загружает CNN с лучшей validation accuracy.

<!-- GENERATED_METRICS_START -->
| Модель | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Параметры | Время обучения |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline: Logistic Regression | 0.3983 | 0.3944 | 0.3983 | 0.3952 | 7 690 | 15.1 с |
| CNN, обученная с нуля | 0.8002 | 0.8025 | 0.8002 | 0.7964 | 305 706 | 871.3 с |
| Глубокая CNN, обученная с нуля | 0.8396 | 0.8409 | 0.8396 | 0.8379 | 1 243 498 | 1392.9 с |
<!-- GENERATED_METRICS_END -->

**Примечание по baseline:** Logistic Regression достигла лимита `max_iter=50` и выдала предупреждение о сходимости, поэтому её результат может быть занижен.

## Результаты запуска

<!-- GENERATED_CONCLUSIONS_START -->
- По validation accuracy среди трёх моделей выбрана **глубокая CNN** (0.8436).
- Её метрики на отдельной test-выборке: accuracy 0.8396, precision (macro) 0.8409, recall (macro) 0.8396, F1 (macro) 0.8379.
- Для приложения выбрана глубокая CNN с validation accuracy 0.8436.
- Возможные улучшения: увеличить число эпох, сравнить варианты аугментации и изучить ошибочные предсказания.
<!-- GENERATED_CONCLUSIONS_END -->

**Анализ ошибок:** <!-- GENERATED_ERROR_ANALYSIS_START -->На test-выборке сеть чаще всего путала собаку с кошкой (115 раз), автомобиль с грузовиком (67 раз) и кошку с лягушкой (61 раз). Ещё 61 раз птица была классифицирована как лягушка.<!-- GENERATED_ERROR_ANALYSIS_END -->

![Матрица ошибок глубокой CNN](images/confusion_matrix.png)

![Примеры ошибочных предсказаний](images/misclassified.png)

Графики обучения: `images/cnn_curves.png` и `images/deep_cnn_curves.png`. Матрица ошибок: `images/confusion_matrix.png`. Примеры ошибок: `images/misclassified.png`.

## Файлы проекта

- `train.py` — загрузка и анализ данных, обучение моделей и расчёт метрик;
- `multiclass_image_classification.py` — отдельная CNN с нуля для набора изображений пород собак;
- `app.py` — Gradio-приложение для предсказаний;
- `notebooks/cnn_from_scratch.ipynb` — запуск и просмотр эксперимента в Jupyter;
- `render_report.py` — обновление метрик и выводов в этом README после обучения;
- `models/` — сохранённая CNN;
- `images/` и `results/` — графики, отчёты и метрики.
