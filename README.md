# Fine-Tuning лабораторная работа

Готовый шаблон проекта для лабораторной работы по дообучению моделей компьютерного зрения с использованием `timm`, экспортом лучшей модели в ONNX и локальным приложением для инференса.

## Что реализовано

- воспроизводимая структура проекта;
- `train.py` с конфигурацией на основе Python dataclass;
- фиксирование генераторов случайных чисел;
- дообучение двух семейств моделей (`resnet18`, `efficientnet_b0`) через transfer learning;
- стратегии замораживания и поэтапного размораживания слоёв;
- аугментации данных;
- расчёт `accuracy` и матрицы ошибок;
- сохранение кривых обучения;
- экспорт лучшей модели в ONNX;
- локальное приложение Streamlit + ONNX Runtime для классификации изображения.

## Структура проекта

```text
fine_tuning_lab/
  app/
    app.py
  data/
    README.md
    raw/
    processed/
      train/
      val/
      test/
  experiments/
    artifacts/
    notebooks/
      experiments.ipynb
    train.py
  models/
  requirements.txt
  README.md
```

## Подготовка окружения

### macOS / Linux

```bash
cd fine_tuning_lab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Подготовка данных

1. Самостоятельно соберите изображения.
2. Разложите их по папкам `train`, `val`, `test`.
3. Названия папок будут именами классов.
4. Во всех трёх поднаборах должен быть одинаковый список классов.

Пример:

```text
data/processed/train/cats
 data/processed/train/dogs
 data/processed/train/birds
```

## Обучение

Базовый запуск:

```bash
python3 experiments/train.py \
  --data-dir data/processed \
  --model-name resnet18 \
  --epochs 8 \
  --batch-size 16
```

Обучение второй модели:

```bash
python3 experiments/train.py \
  --data-dir data/processed \
  --model-name efficientnet_b0 \
  --epochs 8 \
  --batch-size 16
```

Пример с поэтапным размораживанием:

```bash
python3 experiments/train.py \
  --data-dir data/processed \
  --model-name resnet18 \
  --freeze-backbone true \
  --unfreeze-at-epoch 3
```

## Что сохраняется

В `experiments/artifacts/<model_name>/` будут сохранены:

- `best_model.pth` — веса лучшей модели;
- `history.csv` — история обучения;
- `learning_curves.png` — кривые обучения;
- `confusion_matrix.png` — матрица ошибок;
- `metrics.json` — итоговые метрики;
- `class_names.txt` — список классов;
- `best_model.onnx` — ONNX-модель.

## Запуск локального приложения

После обучения и экспорта ONNX:

```bash
streamlit run app/app.py
```

В интерфейсе выберите:

- путь к ONNX-модели;
- путь к файлу `class_names.txt`;
- изображение для классификации.

## Что показать в отчёте

- описание собственного набора данных;
- сравнение минимум двух моделей из разных семейств;
- обоснование стратегии замораживания/размораживания;
- сравнительную таблицу accuracy;
- матрицы ошибок;
- кривые обучения;
- вывод о лучшей модели и причинах выбора.

## Идея сравнения моделей

- `resnet18` — простая и быстрая CNN, удобно обучать без GPU;
- `efficientnet_b0` — более современная и компактная архитектура, часто даёт лучшее качество при сходной вычислительной стоимости.

## Воспроизводимость

В проекте фиксируются генераторы случайных чисел для:

- `random`;
- `numpy`;
- `torch`.

Также конфигурация собрана в дата-классах и логируется в `metrics.json`.

## Ноутбук

В `experiments/notebooks/experiments.ipynb` есть заготовка ноутбука для проведения экспериментов и фиксации выводов.
