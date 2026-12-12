# Лабораторная работа № 4. Вариант 2

## 1. Цель работы

Изучить и сравнить методы машинного обучения с учителем при классификации цветных изображений CIFAR-100: одиночные классификаторы, ансамбли и свёрточные нейронные сети. Рассмотреть четыре способа постановки задачи и оценить точность на независимой тестовой выборке.

## 2. Задачи

Выполнить предобработку изображений, сформировать целевые метки варианта 2, подобрать гиперпараметры шести традиционных алгоритмов, реализовать три CNN, построить матрицы ошибок и кривые обучения, сравнить Accuracy и объяснить результаты.

| Задача | Целевые метки |
| --- | --- |
| Бинарная | fish = 1, прочие классы = 0 |
| Категориальная | ray = 0, shark = 1, trout = 2 |
| One-hot | ray = [1,0,0]; shark = [0,1,0]; trout = [0,0,1] |
| Multilabel | clock, plain, spider; соответствующие суперклассы и точные классы |

## 3. Структура проекта

| Модуль | Назначение |
| --- | --- |
| main.py; config.py | Запуск эксперимента, настройки варианта |
| src/data/ | Загрузка CIFAR-100, метки и признаки |
| src/models/ | Одиночные методы, ансамбли, CNN |
| src/training/ | Перебор параметров, обучение и выбор эпохи |
| src/evaluation/ | Метрики, матрицы ошибок, графики и отчёт |
| src/utils/; tests/ | Seed, устройство, автономная проверка |
| data/; results/ | Датасет (не в Git), результаты эксперимента |

Структура соответствует общей организации предоставленного примера варианта 12. Реализация и параметры адаптированы к варианту 2.

## 4. Ход выполнения работы

### 4.1. Данные и формирование выборок

CIFAR-100 включает 50 000 обучающих и 10 000 тестовых изображений RGB размером 32 × 32, 100 точных классов и 20 суперклассов. Используются исходные fine_labels и coarse_labels из официального архива. В бинарной задаче положительными считаются aquarium_fish, flatfish, ray, shark и trout.

Из официальной обучающей части выделяется 20 % на Validation со стратификацией и seed = 42. Для бинарной задачи в Train оставляются все 2 000 положительных объектов и случайные 2 000 отрицательных. Validation и Test сохраняют исходный дисбаланс 5 % / 95 %. Тестовые метки используются только для формирования заданных подмножеств и вычисления метрик, но не передаются модели для предсказания.

| Задача | Train | Validation | Test |
| --- | --- | --- | --- |
| Бинарная | 4 000 | 10 000 | 10 000 |
| Категориальная | 1 200 | 300 | 300 |
| One-hot | 1 200 | 300 | 300 |
| Multilabel | 1 200 | 300 | 300 |

В многоклассовых задачах используются одни и те же изображения и разбиение. В multilabel выход содержит шесть независимых индикаторов, сначала три суперкласса, затем три точных класса.

| Класс | Суперкласс | Вектор меток |
| --- | --- | --- |
| clock | household_electrical_devices | [1,0,0,1,0,0] |
| plain | large_natural_outdoor_scenes | [0,1,0,0,1,0] |
| spider | non-insect_invertebrates | [0,0,1,0,0,1] |

### 4.2. Предварительная обработка

Для классических алгоритмов изображение преобразуется в 540 признаков: 192 средних RGB по блокам 4 × 4, 24 значения цветовых гистограмм и 324 компоненты HOG. HOG описывает распределение направлений градиента яркости. StandardScaler обучается только на Train. CNN получают исходную пространственную структуру 3 × 32 × 32; пиксели делятся на 255 и нормализуются по среднему и стандартному отклонению Train для каждого канала.

## 4.3. Одиночные и ансамблевые методы

Для каждого метода перебирается конечная сетка ParameterGrid. Модели обучаются на Train, выбирается максимальная Accuracy на Validation. Test не участвует в подборе. При равенстве сохраняется первая конфигурация. В one-hot используется OneVsRestClassifier и argmax оценок, в multilabel — MultiOutputClassifier с независимым бинарным решением для каждой метки.

| Метод | Сетка гиперпараметров |
| --- | --- |
| KNN | k = 3, 7; weights = uniform, distance |
| SVM (RBF) | C = 1, 10; gamma = scale, 0.001 |
| DecisionTree | max_depth = 8, 16, None; min_samples_leaf = 1, 5 |
| RandomForest | n_estimators = 60, 120; max_depth = 12, None |
| Bagging | n_estimators = 30, 60; max_samples = 0.7, 1.0 |
| GradientBoosting | max_iter = 60, 120; learning_rate = 0.05, 0.1; max_leaf_nodes = 15 |

KNN: Метод опирается на расстояния между компактными признаками; сходство цвета и границ не всегда означает сходство объектов.

SVM: RBF-ядро формирует нелинейную границу в пространстве признаков; качество зависит от C, gamma и информативности признаков.

DecisionTree: Одиночное дерево строит пороговые правила; глубокие деревья могут подстраиваться под шум, мелкие — недообучаться.

RandomForest: Усреднение деревьев на случайных подвыборках уменьшает дисперсию, но не восстанавливает утраченную при предобработке информацию.

Bagging: Бутстреп и голосование деревьев снижают нестабильность одиночного дерева; предел качества определяется базовыми признаками.

GradientBoosting: Последовательное добавление деревьев уменьшает ошибку предыдущих этапов; число итераций и скорость обучения влияют на сложность.

## 4.4. Свёрточные нейронные сети

Свёрточный слой применяет обучаемые фильтры к локальным областям изображения. ReLU вводит нелинейность. Сравниваются три архитектуры PyTorch с различной глубиной, пространственным уменьшением и нормализацией. В каждой выходной слой формирует логиты.

| Архитектура | Структура |
| --- | --- |
| CNN_SingleConv | Conv(3→16, 3×3), ReLU, Flatten, Linear(16384→32), ReLU, Linear |
| CNN_MultiConv | 3 Conv (16, 32, 64; stride 2), ReLU, Flatten, Linear(1024→64), ReLU, Linear |
| CNN_Pool_BN | 3 блока Conv (16, 32, 64), BatchNorm, ReLU, MaxPool(2); Flatten, Linear(1024→64), ReLU, Dropout(0.3), Linear |

Размер выхода: 1 для binary, 3 для двух многоклассовых задач и 6 для multilabel. Функции потерь: BCEWithLogitsLoss для binary/multilabel, CrossEntropyLoss для целых меток, −Σ yᵢ log softmax(z)ᵢ для one-hot. Для бинарных индикаторов порог вероятности 0,5; для трёх взаимоисключающих классов — argmax.

Оптимизатор AdamW: lr = 0,001, weight_decay = 0,0001; batch size по умолчанию 64, 20 эпох. Сохраняется состояние с максимальной Validation Accuracy. Графики отражают Loss и Accuracy по эпохам на Train/Validation. Train-метрики агрегируются во время обновления весов, Validation — после эпохи.

| Архитектура | 1 выход | 3 выхода | 6 выходов |
| --- | --- | --- | --- |
| CNN_SingleConv | 524 801 | 524 867 | 524 966 |
| CNN_MultiConv | 89 249 | 89 379 | 89 574 |
| CNN_Pool_BN | 89 473 | 89 603 | 89 798 |

Число обучаемых параметров вычисляется программно. Один свёрточный слой может содержать больше параметров всей сети из-за большого входа полносвязного слоя.

## 5. Результаты и интерпретация

Accuracy = число полностью правильных предсказаний / число изображений. Для multilabel применяется subset accuracy: совпадение всех шести индикаторов. Дополнительно рассчитываются macro-F1, balanced accuracy (кроме multilabel) и доля правильных отдельных меток (Hamming Accuracy) для multilabel.

В бинарной задаче стратегия «всё other» даёт Accuracy 0,95 при balanced accuracy 0,5. Поэтому высокая обычная точность сама по себе не доказывает распознавание рыб. Для каждой матрицы ошибок строки — фактические классы, столбцы — предсказанные; диагональ — правильные ответы. Для multilabel строятся шесть отдельных матриц 2 × 2.

Параметры запуска: устройство cpu, эпох CNN: 20; режим: обычный. Выполнено моделей: 36 из 36.

## 5. Бинарная классификация

Фактические размеры: Train 4000, Validation 10000, Test 10000.

| Модель | Val Acc | Test Acc | Macro-F1 | Bal Acc / Ham Acc | Парам. |
| --- | --- | --- | --- | --- | --- |
| KNN | 0.7818 | 0.7854 | 0.5620 | 0.7506 | — |
| SVM | 0.8075 | 0.8084 | 0.5911 | 0.8016 | — |
| DecisionTree | 0.6539 | 0.6592 | 0.4759 | 0.6681 | — |
| RandomForest | 0.8041 | 0.8025 | 0.5746 | 0.7568 | — |
| Bagging | 0.7946 | 0.7928 | 0.5672 | 0.7526 | — |
| GradientBoosting | 0.7942 | 0.7957 | 0.5762 | 0.7788 | — |
| CNN_SingleConv | 0.8566 | 0.8590 | 0.6097 | 0.7354 | 524801 |
| CNN_MultiConv | 0.8235 | 0.8217 | 0.5728 | 0.7091 | 89249 |
| CNN_Pool_BN | 0.8695 | 0.8680 | 0.6310 | 0.7723 | 89473 |

Максимальная Accuracy: CNN_Pool_BN (0.8680); минимальная: DecisionTree (0.6592). Разрыв: 20.88 п.п.

Сравнение с константным прогнозом other (0,95): лучший результат отличается на -8.20 п.п. Следует отдельно оценивать balanced accuracy и ошибки fish.

Возможное объяснение результата лидера: Pooling уменьшает разрешение и чувствительность к небольшим смещениям, BatchNorm стабилизирует обучение, Dropout ограничивает переобучение.

Возможное ограничение аутсайдера: Одиночное дерево строит пороговые правила; глубокие деревья могут подстраиваться под шум, мелкие — недообучаться.

![Сравнение точности на Test.](plots/binary/accuracy_comparison.png)

### Выбранные гиперпараметры и примеры изображений

| Модель | Параметры, выбранные по Validation / настройки CNN |
| --- | --- |
| KNN | n_neighbors=7, weights=distance |
| SVM | C=1, gamma=scale |
| DecisionTree | max_depth=8, min_samples_leaf=5 |
| RandomForest | max_depth=12, n_estimators=120 |
| Bagging | max_samples=1.0, n_estimators=60 |
| GradientBoosting | learning_rate=0.1, max_iter=120, max_leaf_nodes=15 |
| CNN_SingleConv | lr=0.001, batch_size=64, epochs=20, best_epoch=3 |
| CNN_MultiConv | lr=0.001, batch_size=64, epochs=20, best_epoch=2 |
| CNN_Pool_BN | lr=0.001, batch_size=64, epochs=20, best_epoch=20 |

![Примеры изображений из Train.](plots/binary/examples.png)

### Кривые обучения и число параметров CNN

![Loss и Accuracy по эпохам.](plots/binary/cnn_learning_curves.png)

![Число обучаемых параметров.](plots/binary/cnn_parameters_comparison.png)

Снижение Train Loss при росте Validation Loss может свидетельствовать о переобучении. Сохранение лучшей эпохи по Validation Accuracy снижает влияние последующих ухудшений.

### Матрицы ошибок — Бинарная классификация

![KNN](plots/binary/confusion_matrices/KNN.png)

![SVM](plots/binary/confusion_matrices/SVM.png)

![DecisionTree](plots/binary/confusion_matrices/DecisionTree.png)

### Матрицы ошибок — Бинарная классификация

![RandomForest](plots/binary/confusion_matrices/RandomForest.png)

![Bagging](plots/binary/confusion_matrices/Bagging.png)

![GradientBoosting](plots/binary/confusion_matrices/GradientBoosting.png)

### Матрицы ошибок — Бинарная классификация

![CNN_SingleConv](plots/binary/confusion_matrices/CNN_SingleConv.png)

![CNN_MultiConv](plots/binary/confusion_matrices/CNN_MultiConv.png)

![CNN_Pool_BN](plots/binary/confusion_matrices/CNN_Pool_BN.png)

## 5. Многоклассовая классификация (категориальные метки)

Фактические размеры: Train 1200, Validation 300, Test 300.

| Модель | Val Acc | Test Acc | Macro-F1 | Bal Acc / Ham Acc | Парам. |
| --- | --- | --- | --- | --- | --- |
| KNN | 0.7033 | 0.6733 | 0.6625 | 0.6733 | — |
| SVM | 0.7500 | 0.6633 | 0.6600 | 0.6633 | — |
| DecisionTree | 0.6400 | 0.5433 | 0.5445 | 0.5433 | — |
| RandomForest | 0.7500 | 0.7100 | 0.7082 | 0.7100 | — |
| Bagging | 0.7167 | 0.6800 | 0.6808 | 0.6800 | — |
| GradientBoosting | 0.7567 | 0.7167 | 0.7150 | 0.7167 | — |
| CNN_SingleConv | 0.7567 | 0.6967 | 0.6961 | 0.6967 | 524867 |
| CNN_MultiConv | 0.7300 | 0.6900 | 0.6917 | 0.6900 | 89379 |
| CNN_Pool_BN | 0.7667 | 0.7300 | 0.7290 | 0.7300 | 89603 |

Максимальная Accuracy: CNN_Pool_BN (0.7300); минимальная: DecisionTree (0.5433). Разрыв: 18.67 п.п.

Возможное объяснение результата лидера: Pooling уменьшает разрешение и чувствительность к небольшим смещениям, BatchNorm стабилизирует обучение, Dropout ограничивает переобучение.

Возможное ограничение аутсайдера: Одиночное дерево строит пороговые правила; глубокие деревья могут подстраиваться под шум, мелкие — недообучаться.

![Сравнение точности на Test.](plots/multiclass_cat/accuracy_comparison.png)

### Выбранные гиперпараметры и примеры изображений

| Модель | Параметры, выбранные по Validation / настройки CNN |
| --- | --- |
| KNN | n_neighbors=3, weights=uniform |
| SVM | C=10, gamma=0.001 |
| DecisionTree | max_depth=8, min_samples_leaf=5 |
| RandomForest | max_depth=None, n_estimators=60 |
| Bagging | max_samples=0.7, n_estimators=30 |
| GradientBoosting | learning_rate=0.1, max_iter=120, max_leaf_nodes=15 |
| CNN_SingleConv | lr=0.001, batch_size=64, epochs=20, best_epoch=20 |
| CNN_MultiConv | lr=0.001, batch_size=64, epochs=20, best_epoch=17 |
| CNN_Pool_BN | lr=0.001, batch_size=64, epochs=20, best_epoch=12 |

![Примеры изображений из Train.](plots/multiclass_cat/examples.png)

### Кривые обучения и число параметров CNN

![Loss и Accuracy по эпохам.](plots/multiclass_cat/cnn_learning_curves.png)

![Число обучаемых параметров.](plots/multiclass_cat/cnn_parameters_comparison.png)

Снижение Train Loss при росте Validation Loss может свидетельствовать о переобучении. Сохранение лучшей эпохи по Validation Accuracy снижает влияние последующих ухудшений.

### Матрицы ошибок — Многоклассовая классификация (категориальные метки)

![KNN](plots/multiclass_cat/confusion_matrices/KNN.png)

![SVM](plots/multiclass_cat/confusion_matrices/SVM.png)

![DecisionTree](plots/multiclass_cat/confusion_matrices/DecisionTree.png)

### Матрицы ошибок — Многоклассовая классификация (категориальные метки)

![RandomForest](plots/multiclass_cat/confusion_matrices/RandomForest.png)

![Bagging](plots/multiclass_cat/confusion_matrices/Bagging.png)

![GradientBoosting](plots/multiclass_cat/confusion_matrices/GradientBoosting.png)

### Матрицы ошибок — Многоклассовая классификация (категориальные метки)

![CNN_SingleConv](plots/multiclass_cat/confusion_matrices/CNN_SingleConv.png)

![CNN_MultiConv](plots/multiclass_cat/confusion_matrices/CNN_MultiConv.png)

![CNN_Pool_BN](plots/multiclass_cat/confusion_matrices/CNN_Pool_BN.png)

## 5. Многоклассовая классификация (one-hot)

Фактические размеры: Train 1200, Validation 300, Test 300.

| Модель | Val Acc | Test Acc | Macro-F1 | Bal Acc / Ham Acc | Парам. |
| --- | --- | --- | --- | --- | --- |
| KNN | 0.7033 | 0.6733 | 0.6625 | 0.6733 | — |
| SVM | 0.7633 | 0.6967 | 0.6948 | 0.6967 | — |
| DecisionTree | 0.6100 | 0.5567 | 0.5559 | 0.5567 | — |
| RandomForest | 0.7500 | 0.7067 | 0.7064 | 0.7067 | — |
| Bagging | 0.7167 | 0.7033 | 0.7029 | 0.7033 | — |
| GradientBoosting | 0.7700 | 0.7100 | 0.7081 | 0.7100 | — |
| CNN_SingleConv | 0.7567 | 0.6967 | 0.6961 | 0.6967 | 524867 |
| CNN_MultiConv | 0.7300 | 0.6900 | 0.6917 | 0.6900 | 89379 |
| CNN_Pool_BN | 0.7667 | 0.7300 | 0.7290 | 0.7300 | 89603 |

Максимальная Accuracy: CNN_Pool_BN (0.7300); минимальная: DecisionTree (0.5567). Разрыв: 17.33 п.п.

Возможное объяснение результата лидера: Pooling уменьшает разрешение и чувствительность к небольшим смещениям, BatchNorm стабилизирует обучение, Dropout ограничивает переобучение.

Возможное ограничение аутсайдера: Одиночное дерево строит пороговые правила; глубокие деревья могут подстраиваться под шум, мелкие — недообучаться.

![Сравнение точности на Test.](plots/multiclass_onehot/accuracy_comparison.png)

### Выбранные гиперпараметры и примеры изображений

| Модель | Параметры, выбранные по Validation / настройки CNN |
| --- | --- |
| KNN | n_neighbors=3, weights=uniform |
| SVM | C=10, gamma=scale |
| DecisionTree | max_depth=16, min_samples_leaf=5 |
| RandomForest | max_depth=12, n_estimators=60 |
| Bagging | max_samples=0.7, n_estimators=60 |
| GradientBoosting | learning_rate=0.1, max_iter=120, max_leaf_nodes=15 |
| CNN_SingleConv | lr=0.001, batch_size=64, epochs=20, best_epoch=20 |
| CNN_MultiConv | lr=0.001, batch_size=64, epochs=20, best_epoch=17 |
| CNN_Pool_BN | lr=0.001, batch_size=64, epochs=20, best_epoch=12 |

![Примеры изображений из Train.](plots/multiclass_onehot/examples.png)

### Кривые обучения и число параметров CNN

![Loss и Accuracy по эпохам.](plots/multiclass_onehot/cnn_learning_curves.png)

![Число обучаемых параметров.](plots/multiclass_onehot/cnn_parameters_comparison.png)

Снижение Train Loss при росте Validation Loss может свидетельствовать о переобучении. Сохранение лучшей эпохи по Validation Accuracy снижает влияние последующих ухудшений.

### Матрицы ошибок — Многоклассовая классификация (one-hot)

![KNN](plots/multiclass_onehot/confusion_matrices/KNN.png)

![SVM](plots/multiclass_onehot/confusion_matrices/SVM.png)

![DecisionTree](plots/multiclass_onehot/confusion_matrices/DecisionTree.png)

### Матрицы ошибок — Многоклассовая классификация (one-hot)

![RandomForest](plots/multiclass_onehot/confusion_matrices/RandomForest.png)

![Bagging](plots/multiclass_onehot/confusion_matrices/Bagging.png)

![GradientBoosting](plots/multiclass_onehot/confusion_matrices/GradientBoosting.png)

### Матрицы ошибок — Многоклассовая классификация (one-hot)

![CNN_SingleConv](plots/multiclass_onehot/confusion_matrices/CNN_SingleConv.png)

![CNN_MultiConv](plots/multiclass_onehot/confusion_matrices/CNN_MultiConv.png)

![CNN_Pool_BN](plots/multiclass_onehot/confusion_matrices/CNN_Pool_BN.png)

## 5. Многометочная классификация

Фактические размеры: Train 1200, Validation 300, Test 300.

| Модель | Val Acc | Test Acc | Macro-F1 | Bal Acc / Ham Acc | Парам. |
| --- | --- | --- | --- | --- | --- |
| KNN | 0.8933 | 0.9100 | 0.9152 | 0.9456 | — |
| SVM | 0.8967 | 0.9067 | 0.9289 | 0.9533 | — |
| DecisionTree | 0.6633 | 0.6300 | 0.7667 | 0.8478 | — |
| RandomForest | 0.8433 | 0.8467 | 0.8977 | 0.9356 | — |
| Bagging | 0.8367 | 0.8233 | 0.8848 | 0.9278 | — |
| GradientBoosting | 0.8733 | 0.8733 | 0.9142 | 0.9444 | — |
| CNN_SingleConv | 0.8633 | 0.8533 | 0.8902 | 0.9267 | 524966 |
| CNN_MultiConv | 0.9000 | 0.8867 | 0.9009 | 0.9344 | 89574 |
| CNN_Pool_BN | 0.9200 | 0.9300 | 0.9396 | 0.9600 | 89798 |

Максимальная Accuracy: CNN_Pool_BN (0.9300); минимальная: DecisionTree (0.6300). Разрыв: 30.00 п.п.

Возможное объяснение результата лидера: Pooling уменьшает разрешение и чувствительность к небольшим смещениям, BatchNorm стабилизирует обучение, Dropout ограничивает переобучение.

Возможное ограничение аутсайдера: Одиночное дерево строит пороговые правила; глубокие деревья могут подстраиваться под шум, мелкие — недообучаться.

![Сравнение точности на Test.](plots/multilabel/accuracy_comparison.png)

### Выбранные гиперпараметры и примеры изображений

| Модель | Параметры, выбранные по Validation / настройки CNN |
| --- | --- |
| KNN | n_neighbors=7, weights=uniform |
| SVM | C=1, gamma=scale |
| DecisionTree | max_depth=8, min_samples_leaf=1 |
| RandomForest | max_depth=12, n_estimators=120 |
| Bagging | max_samples=0.7, n_estimators=60 |
| GradientBoosting | learning_rate=0.1, max_iter=120, max_leaf_nodes=15 |
| CNN_SingleConv | lr=0.001, batch_size=64, epochs=20, best_epoch=13 |
| CNN_MultiConv | lr=0.001, batch_size=64, epochs=20, best_epoch=19 |
| CNN_Pool_BN | lr=0.001, batch_size=64, epochs=20, best_epoch=14 |

![Примеры изображений из Train.](plots/multilabel/examples.png)

### Кривые обучения и число параметров CNN

![Loss и Accuracy по эпохам.](plots/multilabel/cnn_learning_curves.png)

![Число обучаемых параметров.](plots/multilabel/cnn_parameters_comparison.png)

Снижение Train Loss при росте Validation Loss может свидетельствовать о переобучении. Сохранение лучшей эпохи по Validation Accuracy снижает влияние последующих ухудшений.

### Матрицы ошибок — Многометочная классификация

![KNN](plots/multilabel/confusion_matrices/KNN.png)

![SVM](plots/multilabel/confusion_matrices/SVM.png)

### Матрицы ошибок — Многометочная классификация

![DecisionTree](plots/multilabel/confusion_matrices/DecisionTree.png)

![RandomForest](plots/multilabel/confusion_matrices/RandomForest.png)

### Матрицы ошибок — Многометочная классификация

![Bagging](plots/multilabel/confusion_matrices/Bagging.png)

![GradientBoosting](plots/multilabel/confusion_matrices/GradientBoosting.png)

### Матрицы ошибок — Многометочная классификация

![CNN_SingleConv](plots/multilabel/confusion_matrices/CNN_SingleConv.png)

![CNN_MultiConv](plots/multilabel/confusion_matrices/CNN_MultiConv.png)

### Матрицы ошибок — Многометочная классификация

![CNN_Pool_BN](plots/multilabel/confusion_matrices/CNN_Pool_BN.png)

## 6. Вывод

Бинарная классификация: лучшие — CNN_Pool_BN (0.8680); худшие — DecisionTree (0.6592).

Многоклассовая классификация (категориальные метки): лучшие — CNN_Pool_BN (0.7300); худшие — DecisionTree (0.5433).

Многоклассовая классификация (one-hot): лучшие — CNN_Pool_BN (0.7300); худшие — DecisionTree (0.5567).

Многометочная классификация: лучшие — CNN_Pool_BN (0.9300); худшие — DecisionTree (0.6300).

Сравнение выполнено на фиксированных тестовых выборках. Сопоставлять Accuracy разных постановок напрямую некорректно: различаются число классов, дисбаланс и критерий полного совпадения. Выводы относятся к использованным признакам, сеткам гиперпараметров, архитектурам и одному разбиению. Для устойчивого сравнения полезны повторные запуски с разными seed.

### Источники

1. Методические указания «Лаб 4 Классификация» (предоставленный PDF). 2. CIFAR-100: https://www.cs.toronto.edu/~kriz/cifar.html. 3. Пример структуры: https://github.com/Absult56/Ml_lab4. 4. Документация scikit-learn и PyTorch.
