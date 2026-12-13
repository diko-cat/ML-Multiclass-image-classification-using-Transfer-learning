# Классификация изображений CIFAR-10: CNN и transfer learning

## Цель

Сравнить baseline и модели CNN для распознавания 10 классов CIFAR-10: две сети обучаются с нуля, третья использует transfer learning с MobileNetV2, предварительно обученной на ImageNet.

## Данные

CIFAR-10 содержит 60 000 цветных изображений размером 32×32 пикселя: 50 000 изображений для обучения и 10 000 для тестирования. Классы: самолёт, автомобиль, птица, кошка, олень, собака, лягушка, лошадь, корабль и грузовик. Датасет загружается через `tf.keras.datasets.cifar10`.

Из официальной обучающей части 15% выделяется в validation выборку со стратификацией по классам. Официальная test выборка используется только для итоговой оценки.

## Модель и обучение

Обучаются и сравниваются с Logistic Regression baseline три CNN:

- CNN с нуля из трёх свёрточных блоков с 32, 64 и 128 фильтрами;
- более глубокая CNN с нуля из четырёх блоков с 32, 64, 128 и 256 фильтрами;
- MobileNetV2 с весами ImageNet: сначала обучается новая классификационная голова, затем частично дообучаются верхние слои;
- все сети используют Batch Normalization, MaxPooling/Global Average Pooling, Dropout и аугментацию обучающих изображений;
- Adam, categorical cross-entropy, Early Stopping и выбор модели по validation accuracy.

У двух обычных CNN начальные веса случайные. MobileNetV2 использует готовые ImageNet веса, а её выходной слой обучается на 10 классах CIFAR-10. Logistic Regression baseline обучается отдельно на уменьшенных пикселях. Приложение использует CNN с лучшей validation accuracy.

## Математическая модель

Формулы ниже описывают то, что делает код в `train.py`: две CNN, которые обучаются с нуля, MobileNetV2 с transfer learning и Logistic Regression baseline.

### Подготовка изображения

Изображение CIFAR-10 записывается как тензор $X \in \lbrace 0,\ldots,255 \rbrace^{32\times32\times3}$: высота, ширина и три канала RGB. Перед подачей в сеть значения пикселей делятся на 255:

```math
X'_{i,j,c} = \frac{X_{i,j,c}}{255}, \qquad X'_{i,j,c} \in [0,1].
```

Только при обучении к изображению применяется случайная аугментация $\widetilde X = T(X')$. С вероятностью 0.5 картинка отражается по горизонтали, затем поворачивается на угол $\varphi$ и масштабируется с коэффициентом $s$. Точка с координатами $(u,v)$ относительно центра изображения переходит в точку

```math
\begin{pmatrix} u' \\ v' \end{pmatrix}
= s \begin{pmatrix} \cos\varphi & -\sin\varphi \\ \sin\varphi & \cos\varphi \end{pmatrix}
\begin{pmatrix} u \\ v \end{pmatrix},
\qquad \varphi \sim U(-0.08\cdot 2\pi,\ 0.08\cdot 2\pi),\quad s \sim U(0.9,\ 1.1).
```

Угол поворота не больше 28.8°, масштаб меняется в пределах 10%. На validation и test аугментации нет.

Для MobileNetV2 изображение после аугментации увеличивается до 96×96 билинейной интерполяцией и переводится в диапазон $[-1,1]$, на котором обучались веса ImageNet:

```math
X'' = 2\,\operatorname{Resize}_{96\times96}(\widetilde X) - 1.
```

Из 50 000 официальных тренировочных изображений 42 500 идут в обучение и 7 500 в validation, разбиение стратифицировано по классам. Ещё 10 000 официальных тестовых изображений нужны только для итоговой оценки.

### Нейрон и полносвязный слой

Один нейрон умножает входы на веса, прибавляет смещение и пропускает сумму через функцию активации:

```math
z = \sum_{i=1}^{n} w_i x_i + b, \qquad a = f(z).
```

Полносвязный слой (Dense) из $m$ нейронов считает то же самое сразу для всех нейронов: $z = xW + b$, где $x \in \mathbb{R}^{1\times n}$, $W \in \mathbb{R}^{n\times m}$ и $b \in \mathbb{R}^{1\times m}$. В скрытых слоях проекта стоит ReLU, на выходе softmax:

```math
\operatorname{ReLU}(z) = \max(0, z), \qquad
p_c = \operatorname{softmax}(s)_c = \frac{e^{s_c}}{\sum_{j=1}^{10} e^{s_j}}, \quad c = 1,\ldots,10.
```

Softmax превращает 10 выходных оценок $s_c$ в вероятности, которые в сумме дают 1. Сигмоида $\sigma(z) = 1/(1+e^{-z})$ подходит для двух классов, а в CIFAR-10 их десять, поэтому на выходе стоит softmax. Предсказанный класс равен $\hat y = \arg\max_c p_c$.

### Свёрточный слой

Свёрточный слой проходит по изображению фильтрами 3×3. Для входной карты признаков $A$ с $C$ каналами значение фильтра $k$ в позиции $(i,j)$ равно

```math
Z_{i,j,k} = b_k + \sum_{u=-1}^{1}\sum_{v=-1}^{1}\sum_{c=1}^{C} W_{u,v,c,k}\,A_{i+u,\,j+v,\,c},
\qquad A^{\text{out}}_{i,j,k} = \operatorname{ReLU}(Z_{i,j,k}).
```

Здесь $W$ обозначает обучаемые веса фильтров, $b_k$ смещение фильтра $k$. Высота выхода (ширина считается так же) равна

```math
H_{\text{out}} = \left\lfloor \frac{H + 2P - K}{S} \right\rfloor + 1,
```

где $K=3$ размер ядра, $S=1$ шаг (stride) и $P=1$ ширина нулевой рамки (`padding="same"`). При этих значениях $H_{\text{out}} = H$, и свёртка не уменьшает картинку.

Batch Normalization нормирует каждый канал по текущему пакету и потом масштабирует его обучаемыми $\gamma$ и $\beta$:

```math
\operatorname{BN}(z) = \gamma\,\frac{z-\mu_B}{\sqrt{\sigma_B^2+\varepsilon}} + \beta,
```

где $\mu_B$ и $\sigma_B^2$ это среднее и дисперсия канала по пакету. При предсказании вместо них берутся скользящие средние, накопленные за обучение.

MaxPooling с окном 2×2 оставляет в каждом окне максимум, поэтому ширина и высота карты уменьшаются вдвое:

```math
A^{\text{pool}}_{i,j,k} = \max_{u,v \in \lbrace 0,1 \rbrace} A_{2i+u,\,2j+v,\,k}.
```

Dropout с долей $q$ во время обучения обнуляет случайные активации, а оставшиеся делит на $1-q$, чтобы среднее значение не менялось. При предсказании слой ничего не делает:

```math
r_i \sim \operatorname{Bernoulli}(1-q), \qquad \tilde a_i = \frac{r_i\,a_i}{1-q}.
```

Global Average Pooling усредняет каждую карту признаков размером $M\times N$ в одно число:

```math
g_k = \frac{1}{MN}\sum_{i=1}^{M}\sum_{j=1}^{N} A_{i,j,k}.
```

### Прямой проход через сеть

Обычная CNN состоит из трёх блоков с 32, 64 и 128 фильтрами. Блок с номером $l$ считает

```math
A^{(l)} = \operatorname{Dropout}_{0.15}\Big(\operatorname{MaxPool}\big(\operatorname{ReLU}(\operatorname{Conv}_{l,2}(\operatorname{BN}(\operatorname{ReLU}(\operatorname{Conv}_{l,1}(A^{(l-1)})))))\big)\Big),
\qquad A^{(0)} = \widetilde X,
```

а за блоками идёт классификатор:

```math
g = \operatorname{GAP}(A^{(3)}), \quad
h = \operatorname{Dropout}_{0.35}\big(\operatorname{ReLU}(g W_1 + b_1)\big), \quad
s = h W_2 + b_2, \quad
p = \operatorname{softmax}(s).
```

Карты признаков уменьшаются так: 32×32, 16×16, 8×8, 4×4, а число каналов растёт с 3 до 32, 64 и 128. После GAP получается вектор $g$ из 128 чисел, скрытый слой $h$ тоже имеет 128 нейронов, выход $p$ состоит из 10 вероятностей.

Глубокая CNN устроена так же, только блоков в ней четыре (32, 64, 128 и 256 фильтров), внутри блока дважды повторяется Conv, BN, ReLU, а в скрытом полносвязном слое 256 нейронов и Dropout 0.4. Её свёртки идут без смещения $b_k$: сразу за ними стоит BN, и его $\beta$ делает ту же работу. Карты признаков в ней уменьшаются до 2×2.

### Функция ошибки

Метка класса записывается one-hot вектором $y$: единица на месте правильного класса, нули на остальных. Для одного изображения categorical cross-entropy равна

```math
L(y,p) = -\sum_{c=1}^{10} y_c \log p_c = -\log p_{\text{true}},
```

то есть ошибка тем меньше, чем выше вероятность правильного класса. По пакету из $B = 128$ изображений берётся среднее:

```math
J(\theta) = -\frac{1}{B}\sum_{n=1}^{B}\sum_{c=1}^{10} y_{n,c}\log p_{n,c},
```

где $\theta$ обозначает все обучаемые веса и смещения сети.

### Обратное распространение ошибки

Градиент $\nabla_\theta J$ считается обратным распространением ошибки (backpropagation): по правилу цепочки ошибка идёт от выхода сети к входу. Запись ниже сделана для пакета, каждая строка матрицы соответствует одному изображению. $G$ это входы скрытого слоя, $Z_1 = G W_1 + b_1$, $H = \operatorname{ReLU}(Z_1)$, $S = H W_2 + b_2$, $P = \operatorname{softmax}(S)$, а $Y$ содержит one-hot метки. Dropout для краткости не показан.

Для softmax вместе с cross-entropy производная по выходным оценкам получается простой:

```math
\delta_S = \frac{\partial J}{\partial S} = \frac{1}{B}\,(P - Y).
```

Дальше ошибка переходит на предыдущий слой:

```math
\frac{\partial J}{\partial W_2} = H^{\top}\delta_S, \qquad
\frac{\partial J}{\partial b_2} = \sum_{n=1}^{B} (\delta_S)_n, \qquad
\delta_{Z_1} = \big(\delta_S W_2^{\top}\big) \odot \mathbf{1}[Z_1 > 0], \qquad
\frac{\partial J}{\partial W_1} = G^{\top}\delta_{Z_1}.
```

Здесь $\odot$ означает поэлементное умножение, а $\mathbf{1}[Z_1 \gt 0]$ это производная ReLU: 1 там, где значение больше нуля, и 0 в остальных местах.

Через свёрточный слой ошибка $\delta$ проходит так же, только суммирование идёт по всем изображениям пакета и всем позициям, где применялся фильтр:

```math
\frac{\partial J}{\partial W_{u,v,c,k}} = \sum_{n,i,j} \delta_{n,i,j,k}\,A_{n,\,i+u,\,j+v,\,c}, \qquad
\frac{\partial J}{\partial b_k} = \sum_{n,i,j} \delta_{n,i,j,k}.
```

MaxPooling передаёт ошибку только в ту клетку окна, где был максимум. GAP делит её поровну между всеми $MN$ позициями карты. Dropout пропускает её через ту же маску $r/(1-q)$, что и при прямом проходе.

### Обновление весов

Простой градиентный спуск сдвигает каждый параметр против градиента с шагом $\eta$:

```math
\theta \leftarrow \theta - \eta\,\nabla_\theta J.
```

В проекте вместо него работает Adam. Он хранит скользящие средние градиента и его квадрата и подбирает шаг отдельно для каждого параметра:

```math
g_t = \nabla_\theta J, \qquad
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,
```

```math
\widehat m_t=\frac{m_t}{1-\beta_1^t},\qquad
\widehat v_t=\frac{v_t}{1-\beta_2^t},\qquad
\theta_t=\theta_{t-1}-\alpha\frac{\widehat m_t}{\sqrt{\widehat v_t}+\varepsilon}.
```

Значения взяты по умолчанию из Keras: $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\varepsilon = 10^{-7}$, начальный шаг $\alpha = 10^{-3}$. Если validation loss не улучшается две эпохи подряд, ReduceLROnPlateau уменьшает шаг:

```math
\alpha \leftarrow \max(0.3\,\alpha,\ 10^{-6}).
```

Early Stopping останавливает обучение, когда validation loss не улучшается три эпохи подряд, и возвращает веса лучшей эпохи:

```math
\theta^{*} = \theta^{(e^{*})}, \qquad e^{*} = \arg\min_{e} J_{\text{val}}\big(\theta^{(e)}\big).
```

### Transfer learning с MobileNetV2

MobileNetV2 заранее обучена на ImageNet (около 1.2 млн изображений, 1000 классов). Параметры модели делятся на две части, $\theta = (\theta_{\text{base}}, \theta_{\text{head}})$. Базовая сеть $F$ без своего выходного слоя превращает изображение $X''$ размером 96×96 в карту признаков 3×3×1280. Сверху ставится новая голова на 10 классов:

```math
g = \operatorname{GAP}\big(F(X''; \theta_{\text{base}})\big) \in \mathbb{R}^{1280}, \qquad
p = \operatorname{softmax}\big(\operatorname{Dropout}_{0.3}(g)\,W + b\big), \qquad W \in \mathbb{R}^{1280\times10}.
```

Обучение идёт в два этапа. Первый этап длится $E_1 = \max(1, \min(5, \lfloor E/3 \rfloor))$ эпох, при $E = 20$ это 5 эпох. Базовая сеть в это время заморожена, и обучаются только 12 810 параметров головы:

```math
\theta_{\text{head}} \leftarrow \arg\min_{\theta_{\text{head}}} J\big(\theta_{\text{base}}^{\text{ImageNet}}, \theta_{\text{head}}\big), \qquad \alpha = 10^{-3}.
```

На втором этапе (оставшиеся $E - E_1 = 15$ эпох) размораживаются последние 30 слоёв базовой сети, кроме слоёв Batch Normalization. Обозначим их веса $\theta_{\text{top}}$. Шаг уменьшается в 100 раз, чтобы не испортить веса ImageNet:

```math
(\theta_{\text{top}}, \theta_{\text{head}}) \leftarrow \arg\min J, \qquad \alpha = 10^{-5}.
```

Слои BN базовой сети всё время работают в режиме предсказания и берут сохранённые $\mu$ и $\sigma^2$ из ImageNet. Из двух этапов остаётся вариант с меньшим validation loss.

Основной блок MobileNetV2 (inverted residual) расширяет число каналов свёрткой 1×1, применяет depthwise-свёртку 3×3, в которой у каждого канала свой фильтр, и сжимает каналы обратно свёрткой 1×1 без активации:

```math
\begin{aligned}
U &= \operatorname{ReLU6}\big(\operatorname{BN}(\operatorname{Conv}_{1\times1}(A))\big), \\
V_{i,j,c} &= \operatorname{ReLU6}\Big(\operatorname{BN}\Big(\textstyle\sum_{u,v} K_{u,v,c}\,U_{i+u,\,j+v,\,c}\Big)\Big), \\
\operatorname{out} &= A + \operatorname{BN}(\operatorname{Conv}_{1\times1}(V)),
\end{aligned}
\qquad \operatorname{ReLU6}(z) = \min(\max(0,z),\,6).
```

Сложение с $A$ (residual-связь) есть только в блоках, где шаг равен 1 и число каналов на входе и выходе совпадает. Depthwise-свёртка экономит параметры. Обычной свёртке 3×3 из $C$ каналов в $C'$ каналов нужно $9CC'$ весов, а depthwise 3×3 вместе со свёрткой 1×1 обходится $9C + CC'$ весами. При $C = C' = 128$ это 147 456 против 17 536, примерно в 8.4 раза меньше.

### Число параметров

Число параметров слоя считается так:

```math
N_{\text{Conv}} = (K\cdot K\cdot C_{\text{in}} + 1)\cdot C_{\text{out}}, \qquad
N_{\text{Dense}} = (n_{\text{in}} + 1)\cdot n_{\text{out}}, \qquad
N_{\text{BN}} = 4\,C.
```

Единица в скобках это смещение $b$. У BN на каждый канал приходится 4 числа: обучаемые $\gamma$ и $\beta$ и накопленные за обучение $\mu$ и $\sigma^2$. У MaxPooling, Dropout и GAP параметров нет. Для обычной CNN:

| Слой | Расчёт | Параметры |
| --- | --- | ---: |
| Conv 3→32 | (3·3·3 + 1)·32 | 896 |
| BN 32 | 4·32 | 128 |
| Conv 32→32 | (3·3·32 + 1)·32 | 9 248 |
| Conv 32→64 | (3·3·32 + 1)·64 | 18 496 |
| BN 64 | 4·64 | 256 |
| Conv 64→64 | (3·3·64 + 1)·64 | 36 928 |
| Conv 64→128 | (3·3·64 + 1)·128 | 73 856 |
| BN 128 | 4·128 | 512 |
| Conv 128→128 | (3·3·128 + 1)·128 | 147 584 |
| Dense 128→128 | (128 + 1)·128 | 16 512 |
| Dense 128→10 | (128 + 1)·10 | 1 290 |
| Всего | | 305 706 |

В глубокой CNN свёртки без смещения, поэтому для них $N = K\cdot K\cdot C_{\text{in}}\cdot C_{\text{out}}$. Например, последняя свёртка 256→256 содержит 3·3·256·256 = 589 824 веса, а вся сеть 1 243 498 параметров. У MobileNetV2 базовая сеть даёт 2 257 984 параметра, новая голова (1280 + 1)·10 = 12 810, всего 2 270 794. У Logistic Regression (768 + 1)·10 = 7 690 параметров. Эти суммы совпадают со столбцом «Параметры» в таблице метрик.

### Baseline и оценка качества

Logistic Regression уменьшает изображение до 16×16, разворачивает RGB-пиксели в вектор $x\in\mathbb{R}^{768}$ (16·16·3 = 768) и считает вероятности классов линейной моделью:

```math
p_c = \frac{\exp(w_c^\top x+b_c)}{\sum_{j=1}^{10}\exp(w_j^\top x+b_j)}.
```

Её параметры тоже подбираются минимизацией кросс-энтропии. Основная метрика accuracy показывает долю правильных ответов:

```math
\operatorname{Accuracy} = \frac{1}{N}\sum_{n=1}^{N}\mathbf{1}(\hat y_n=y_n),
```

где $N$ это количество тестовых изображений, а $\mathbf{1}$ равна 1 при правильном ответе и 0 иначе. Для каждого класса $c$ считаются precision, recall и F1:

```math
P_c=\frac{TP_c}{TP_c+FP_c},\qquad
R_c=\frac{TP_c}{TP_c+FN_c},\qquad
F1_c=\frac{2P_cR_c}{P_c+R_c}.
```

$TP_c$ это число верно найденных изображений класса $c$, $FP_c$ число изображений других классов, которые модель ошибочно отнесла к $c$, а $FN_c$ число изображений класса $c$, которые модель пропустила. Macro-метрика усредняет значения по классам, например $F1_{\text{macro}}=\frac{1}{10}\sum_{c=1}^{10}F1_c$. На test-выборке глубокая CNN получила accuracy 0.8396, а MobileNetV2 0.8798 (таблица в разделе «Метрики»).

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

При первом запуске Keras загрузит CIFAR-10 и предобученные веса MobileNetV2. Модель с лучшей validation accuracy сохраняется в `models/cnn_cifar10.keras`; все кандидаты и графики сохраняются отдельно в `models/` и `images/`. Чтобы пропустить загрузку ImageNet весов и обучить только две CNN с нуля, добавьте `--skip-transfer-learning`. Сводки и метрики находятся в `results/`.
`render_report.py` переносит итоговые метрики и анализ ошибок из `results/` в README.

### Дополнительные наборы изображений: CIFAR-100 и STL-10

Для сравнения доступны ещё две отдельные CNN, обучаемые с нуля:

- **CIFAR-100** — 50 000 обучающих и 10 000 тестовых цветных изображений 32×32; используется разметка по 100 классам (`fine`).
- **STL-10** — 5 000 размеченных обучающих и 8 000 тестовых цветных изображений 96×96; 100 000 неразмеченных изображений в этом эксперименте не используются.

Установите зависимости и запустите обучение обеих моделей:

```bash
pip install -r requirements.txt
python train_additional_datasets.py --dataset all --epochs 15
```

Можно обучить только одну модель: `--dataset cifar100` или `--dataset stl10`. Для STL-10 TensorFlow Datasets скачает и подготовит набор данных; первая загрузка требует примерно 2,5 ГБ. Модели сохраняются в `models/additional_datasets/`, а метрики и графики — в `results/additional_datasets/`. Тестовая выборка используется только для итоговой оценки; для выбора лучшей эпохи выделяется validation-часть обучающей выборки.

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
| Baseline: Logistic Regression | 0.3983 | 0.3944 | 0.3983 | 0.3952 | 7 690 | 14.9 с |
| CNN, обученная с нуля | 0.8002 | 0.8025 | 0.8002 | 0.7964 | 305 706 | 762.6 с |
| Глубокая CNN, обученная с нуля | 0.8396 | 0.8409 | 0.8396 | 0.8379 | 1 243 498 | 1150.6 с |
| MobileNetV2 с transfer learning | 0.8798 | 0.8796 | 0.8798 | 0.8785 | 2 270 794 | 1879.0 с |
<!-- GENERATED_METRICS_END -->

**Примечание по baseline:** Logistic Regression достигла лимита `max_iter=50` и выдала предупреждение о сходимости, поэтому её результат может быть занижен.

## Результаты запуска

<!-- GENERATED_CONCLUSIONS_START -->
- По validation accuracy выбрана модель **MobileNetV2 с transfer learning**.
- Её метрики на отдельной test-выборке: accuracy 0.8798, precision (macro) 0.8796, recall (macro) 0.8798, F1 (macro) 0.8785.
- Для приложения выбрана **MobileNetV2 с transfer learning** (validation accuracy 0.8808).
- Дополнительные эксперименты с числом эпох, аугментацией и анализом ошибок описаны в `results/augmentation_experiments/experiment_report.md`.
<!-- GENERATED_CONCLUSIONS_END -->

**Анализ ошибок:** <!-- GENERATED_ERROR_ANALYSIS_START -->
Самые частые ошибки на test: кошка → собака: 111; собака → кошка: 86; кошка → лягушка: 77. Примеры — в `images/misclassified.png`.
<!-- GENERATED_ERROR_ANALYSIS_END -->

![Матрица ошибок глубокой CNN](images/confusion_matrix.png)

![Примеры ошибочных предсказаний](images/misclassified.png)

Графики обучения: `images/cnn_curves.png` и `images/deep_cnn_curves.png`. Матрица ошибок: `images/confusion_matrix.png`. Примеры ошибок: `images/misclassified.png`.

## Файлы проекта

- `train.py` — загрузка и анализ данных, обучение двух CNN с нуля и MobileNetV2 с transfer learning, расчёт метрик;
- `train_additional_datasets.py` — обучение CNN на CIFAR-100 и STL-10;
- `multiclass_image_classification.py` — отдельная CNN с нуля для набора изображений пород собак;
- `app.py` — Gradio-приложение для предсказаний;
- `notebooks/cnn_from_scratch.ipynb` — запуск и просмотр эксперимента в Jupyter;
- `render_report.py` — обновление метрик и выводов в этом README после обучения;
- `augmentation_experiments.py` — сравнение вариантов аугментации и лимита эпох;
- `finalize_augmentation_experiments.py` — формирование отчёта по текущему завершённому и остановленному запускам;
- `models/` — сохранённая CNN;
- `images/` и `results/` — графики, отчёты и метрики.

## Дополнительный эксперимент: эпохи и аугментация

При увеличении лимита до 35 эпох глубокая CNN с текущей аугментацией достигла validation accuracy **0.8552** и test accuracy **0.8498**, улучшив прежний test результат **0.8396**. Подробные метрики и разбор ошибок кошка/собака и автомобиль/грузовик находятся в [отчёте эксперимента](results/augmentation_experiments/experiment_report.md).

Альтернативную аугментацию со сдвигами остановили после 10 из 35 эпох; её результат предварительный и в test-метриках не участвовал. Завершённый кандидат сохранён отдельно в `results/augmentation_experiments/checkpoints/current.keras`; модель приложения не заменялась.
