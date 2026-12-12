# Лабораторная работа № 4 — Классификация CIFAR-100 (вариант 2)

Качуков Кирилл Дмитриевич, ИПБП42. Машинное обучение, ДГТУ.

## Постановка задачи

| Задача | Метки |
|---|---|
| `binary` | fish (aquarium_fish, flatfish, ray, shark, trout) = 1; остальные 95 классов = 0 |
| `multiclass_cat` | ray = 0, shark = 1, trout = 2 |
| `multiclass_onehot` | ray = [1,0,0], shark = [0,1,0], trout = [0,0,1] |
| `multilabel` | clock, plain, spider; 3 индикатора суперклассов + 3 индикатора точных классов |

Multilabel: порядок выходов — household_electrical_devices, large_natural_outdoor_scenes, non-insect_invertebrates, clock, plain, spider. Например, clock → [1,0,0,1,0,0].

## Структура

```text
lab4_variant2/
├── main.py
├── config.py
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── data/
│   │   ├── cifar100_loader.py
│   │   └── preprocessing.py
│   ├── models/
│   │   ├── classical_ml.py
│   │   ├── ensemble_ml.py
│   │   └── cnn_models.py
│   ├── training/
│   │   ├── ml_trainer.py
│   │   └── cnn_trainer.py
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── visualization.py
│   │   └── report_generator.py
│   └── utils/seed.py
├── tests/test_pipeline.py
└── results/                  # создаётся/заполняется при запуске
```

## Установка и запуск

Рекомендуется Python 3.10–3.12. В Windows PowerShell, из корня проекта:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m tests.test_pipeline
.\.venv\Scripts\python.exe main.py
```

В Linux/macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

Для проверки можно запустить `python main.py --quick --output results_quick` (один набор гиперпараметров и 3 эпохи). Полный режим: 20 эпох, перебор сеток, четыре задачи. `--tasks binary multiclass_cat`, `--epochs 30`, `--device cpu` или `--device cuda` позволяют менять параметры. Если установлен PyTorch с CUDA и есть совместимая GPU, устройство выбирается автоматически. На CPU полный перебор может быть продолжительным. Не используйте быстрый режим вместо полного без указания этого в отчёте.

Датасет загружается автоматически из официального источника. Если автоматическая загрузка не работает, скачайте [CIFAR-100 Python](https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz) вручную и положите архив в `data/cifar-100-python.tar.gz` (распаковывать необязательно). Либо разместите оригинальные `train`, `test`, `meta` в `data/cifar-100-python/`. Датасет не нужно коммитить.

## Методы и предобработка

- KNN, SVM (RBF), DecisionTree, RandomForest, Bagging, HistGradientBoostingClassifier. Подбор методом ParameterGrid на Validation, оптимум внутри заданной сетки.
- CNN_SingleConv, CNN_MultiConv, CNN_Pool_BN. PyTorch, AdamW; состояние с лучшей validation accuracy.
- Для ML: пространственные RGB-средние, гистограммы и HOG (540 признаков), StandardScaler только по Train. CNN получают нормализованные RGB 32×32. В one-hot для ML используется OneVsRest, для multilabel — MultiOutput; CNN обучаются на соответствующих метках.
- Разбиение 80/20 официального train; только бинарный Train сбалансирован (2000 fish + 2000 other); Validation и Test сохраняют исходный дисбаланс. Test не используется для настройки. Бинарная стратегия «всё other» имеет точность 95%, поэтому дополнительно считаются balanced accuracy и macro-F1. Multilabel Accuracy — строгое совпадение всех шести индикаторов, Hamming Accuracy — доля совпавших отдельных меток.

## Артефакты после полного запуска

- `results/summary_metrics.csv` — 36 строк с Accuracy, вспомогательными метриками, параметрами и временем;
- `results/search/` — результаты каждого перебора гиперпараметров;
- `results/learning/` — Loss и Accuracy по эпохам;
- `results/predictions/` — предсказания, правильные метки, исходные индексы и численные матрицы ошибок (NPZ);
- `results/plots/` — сравнение точности, параметров CNN, кривые обучения, примеры изображений, 36 графиков матриц ошибок (6 пометочных матриц на каждый multilabel-метод);
- `results/Kachukov_Lab4_Report.pdf` и `results/report.md` — автоматически формируемый отчёт с титульным листом, фактическими таблицами, графиками и интерпретацией.

PDF можно пересоздать без обучения: `python -m src.evaluation.report_generator`. Для генерации требуется установленный системный шрифт Times New Roman, Liberation Serif или DejaVu Serif.

## Статус проверки

Автономный smoke-тест на искусственных изображениях пройден (4 задачи × 9 моделей), но исходный CIFAR-100 не удалось скачать в среде подготовки. Синтетические метрики не включены в отчёт как экспериментальные. Для окончательной сдачи требуется выполнить полный запуск на CIFAR-100 и проверить сформированные результаты. Предварительный PDF содержит описание реализации, а не неподтверждённые численные результаты.

Источники: методические указания к лабораторной работе; [официальный CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html); [пример структуры варианта 12](https://github.com/Absult56/Ml_lab4).
