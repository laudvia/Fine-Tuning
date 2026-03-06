from __future__ import annotations

# Модуль для работы с аргументами командной строки:
# например, чтобы запускать файл так:
# python3 train.py --model-name resnet18 --epochs 8
import argparse

# Модуль для сохранения итоговых метрик и конфигурации в JSON-файл.
import json

# Нужен для фиксирования случайности в стандартной библиотеке Python.
import random

# dataclass позволяет удобно хранить конфигурацию обучения как объект.
# asdict нужен, чтобы потом преобразовать объект конфигурации в словарь.
from dataclasses import asdict, dataclass

# Path удобен для кроссплатформенной работы с путями к папкам и файлам.
from pathlib import Path

# Аннотации типов для словарей, списков и кортежей.
from typing import Dict, List, Tuple

# matplotlib используется для построения и сохранения графиков обучения.
import matplotlib.pyplot as plt

# numpy нужен для работы с массивами и усреднения значений.
import numpy as np

# pandas используется для хранения истории обучения в таблице DataFrame
# и дальнейшего сохранения в CSV.
import pandas as pd

# timm — библиотека с большим набором готовых предобученных моделей.
import timm

# torch — основная библиотека PyTorch для нейросетей.
import torch

# Модуль с готовыми слоями и функциями потерь.
import torch.nn as nn

# accuracy_score считает точность классификации.
# confusion_matrix строит матрицу ошибок.
from sklearn.metrics import accuracy_score, confusion_matrix

# AdamW — оптимизатор для обучения нейросети.
from torch.optim import AdamW

# Планировщик скорости обучения:
# уменьшает learning rate, если качество не улучшается.
from torch.optim.lr_scheduler import ReduceLROnPlateau

# DataLoader нужен для пакетной загрузки изображений.
from torch.utils.data import DataLoader

# datasets.ImageFolder загружает изображения из структуры папок по классам.
# transforms применяет преобразования к изображениям.
from torchvision import datasets, transforms

# tqdm показывает прогресс-бар при проходе по батчам.
from tqdm import tqdm


# dataclass для хранения всех параметров обучения в одном объекте.
@dataclass
class TrainConfig:
    # Путь к папке с данными:
    # ожидается структура data/processed/train, val, test
    data_dir: str = "data/processed"

    # Имя модели из timm, например resnet18 или efficientnet_b0
    model_name: str = "resnet18"

    # Размер изображения, к которому будут приводиться все входные картинки
    image_size: int = 224

    # Размер батча: сколько изображений подаётся за один шаг обучения
    batch_size: int = 16

    # Количество эпох обучения
    epochs: int = 8

    # Скорость обучения
    lr: float = 1e-3

    # Коэффициент weight decay для регуляризации
    weight_decay: float = 1e-4

    # Количество потоков для DataLoader
    num_workers: int = 0

    # Seed для воспроизводимости
    seed: int = 42

    # Нужно ли сначала заморозить backbone модели
    freeze_backbone: bool = True

    # На какой эпохе размораживать все слои
    unfreeze_at_epoch: int = 3

    # Корневая папка для сохранения результатов
    output_root: str = "experiments/artifacts"

    # Устройство для вычислений:
    # если доступна CUDA, используем GPU, иначе CPU
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Нужно ли экспортировать модель в ONNX
    export_onnx: bool = True


# Преобразует строку в bool.
# Например:
# "true" -> True
# "yes" -> True
# "1" -> True
# всё остальное -> False
def str2bool(value: str) -> bool:
    return str(value).lower() in {"1", "true", "yes", "y"}


# Разбор аргументов командной строки и создание объекта TrainConfig.
def parse_args() -> TrainConfig:
    # Создаём парсер аргументов
    parser = argparse.ArgumentParser(description="Fine-tuning image classification models from timm")

    # Добавляем все возможные аргументы запуска
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--model-name", type=str, default="resnet18")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze-backbone", type=str, default="true")
    parser.add_argument("--unfreeze-at-epoch", type=int, default=3)
    parser.add_argument("--output-root", type=str, default="experiments/artifacts")
    parser.add_argument("--export-onnx", type=str, default="true")

    # Считываем переданные аргументы
    args = parser.parse_args()

    # Возвращаем объект конфигурации со всеми параметрами
    return TrainConfig(
        data_dir=args.data_dir,
        model_name=args.model_name,
        image_size=args.image_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        seed=args.seed,
        freeze_backbone=str2bool(args.freeze_backbone),
        unfreeze_at_epoch=args.unfreeze_at_epoch,
        output_root=args.output_root,
        export_onnx=str2bool(args.export_onnx),
    )


# Фиксируем все генераторы случайных чисел,
# чтобы результаты были более воспроизводимыми.
def set_seed(seed: int) -> None:
    # Стандартная библиотека Python
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # PyTorch на CPU
    torch.manual_seed(seed)

    # PyTorch на всех GPU
    torch.cuda.manual_seed_all(seed)

    # Делает вычисления более детерминированными
    torch.backends.cudnn.deterministic = True

    # Отключает автоматический поиск самого быстрого алгоритма,
    # чтобы повысить воспроизводимость
    torch.backends.cudnn.benchmark = False


# Создаёт преобразования для изображений.
# Отдельные аугментации для train и обычные преобразования для val/test.
def build_transforms(image_size: int) -> Dict[str, transforms.Compose]:
    # Нормализация под стандартные значения ImageNet,
    # так как предобученные модели timm обучались на ImageNet
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    # Преобразования для обучающей выборки:
    # добавляем аугментации, чтобы улучшить обобщающую способность модели
    train_tfms = transforms.Compose([
        # Изменяем размер изображения
        transforms.Resize((image_size, image_size)),

        # С вероятностью 50% отражаем изображение по горизонтали
        transforms.RandomHorizontalFlip(p=0.5),

        # Поворачиваем на небольшой угол
        transforms.RandomRotation(10),

        # Случайно меняем яркость, контраст и насыщенность
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),

        # Переводим изображение в тензор
        transforms.ToTensor(),

        # Нормализуем
        normalize,
    ])

    # Преобразования для валидации и теста:
    # без случайных искажений, чтобы оценка была честной
    eval_tfms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        normalize,
    ])

    # Возвращаем словарь преобразований по типам выборок
    return {"train": train_tfms, "val": eval_tfms, "test": eval_tfms}


# Создаёт DataLoader для train/val/test и возвращает имена классов.
def build_dataloaders(config: TrainConfig):
    # Получаем набор преобразований
    transforms_map = build_transforms(config.image_size)

    # Базовая папка с данными
    base_dir = Path(config.data_dir)

    # Ожидаемые подпапки
    required = [base_dir / split for split in ["train", "val", "test"]]

    # Проверяем, что все нужные папки существуют
    for path in required:
        if not path.exists():
            raise FileNotFoundError(f"Не найдена папка: {path}")

    # Для каждого split создаём датасет ImageFolder.
    # ImageFolder автоматически считает подпапки именами классов.
    datasets_map = {
        split: datasets.ImageFolder(required[idx], transform=transforms_map[split])
        for idx, split in enumerate(["train", "val", "test"])
    }

    # Получаем список названий классов из train-датасета
    class_names = datasets_map["train"].classes

    # Создаём DataLoader для каждого split
    loaders = {
        split: DataLoader(
            datasets_map[split],
            batch_size=config.batch_size,

            # Перемешиваем только обучающую выборку
            shuffle=(split == "train"),

            # Количество потоков загрузки
            num_workers=config.num_workers,
        )
        for split in ["train", "val", "test"]
    }

    return loaders, class_names


# Создаёт предобученную модель из timm
# и подстраивает последний классификационный слой под num_classes.
def build_model(model_name: str, num_classes: int) -> nn.Module:
    model = timm.create_model(model_name, pretrained=True, num_classes=num_classes)
    return model


# Замораживает все параметры модели, кроме классификационной головы.
# Это нужно для transfer learning:
# сначала обучается только финальный слой, а не вся сеть целиком.
def freeze_backbone(model: nn.Module) -> None:
    # Сначала запрещаем обучение всех параметров
    for param in model.parameters():
        param.requires_grad = False

    # Ключевые слова, по которым пытаемся найти классификационный слой
    classifier_keywords = ["classifier", "fc", "head"]

    # Разрешаем обучение только классификатору
    for name, param in model.named_parameters():
        if any(keyword in name for keyword in classifier_keywords):
            param.requires_grad = True


# Размораживает все параметры модели.
# После этого fine-tuning будет идти уже по всей сети.
def unfreeze_all(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = True


# Выполняет одну эпоху обучения или валидации.
# Возвращает среднюю ошибку и accuracy.
def run_epoch(model, loader, criterion, optimizer, device, train: bool = True) -> Tuple[float, float]:
    # Если train=True, модель в режиме обучения.
    # Если False — в режиме оценки.
    model.train(train)

    # Списки для накопления потерь, правильных ответов и предсказаний
    losses: List[float] = []
    all_targets: List[int] = []
    all_preds: List[int] = []

    # Если обучение — включаем вычисление градиентов.
    # Если валидация — отключаем, чтобы сэкономить память и ускорить работу.
    context = torch.enable_grad() if train else torch.no_grad()

    with context:
        # tqdm показывает прогресс по батчам
        for images, targets in tqdm(loader, leave=False):
            # Переносим данные на CPU или GPU
            images, targets = images.to(device), targets.to(device)

            # Прямой проход: получаем logits модели
            outputs = model(images)

            # Считаем ошибку
            loss = criterion(outputs, targets)

            # Если это этап обучения, делаем шаг оптимизации
            if train:
                # Обнуляем старые градиенты
                optimizer.zero_grad()

                # Считаем градиенты
                loss.backward()

                # Обновляем параметры модели
                optimizer.step()

            # Получаем предсказанный класс как индекс максимального logit
            preds = torch.argmax(outputs, dim=1)

            # Сохраняем loss текущего батча
            losses.append(loss.item())

            # Сохраняем целевые классы и предсказания для подсчёта accuracy
            all_targets.extend(targets.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())

    # Возвращаем среднюю потерю за эпоху и accuracy
    return float(np.mean(losses)), accuracy_score(all_targets, all_preds)


# Выполняет полную оценку модели на датасете и возвращает
# реальные метки и предсказанные метки.
def evaluate_full(model, loader, device) -> Tuple[np.ndarray, np.ndarray]:
    # Переводим модель в режим оценки
    model.eval()

    all_targets: List[int] = []
    all_preds: List[int] = []

    # Отключаем вычисление градиентов
    with torch.no_grad():
        for images, targets in loader:
            # Переносим изображения на нужное устройство
            images = images.to(device)

            # Получаем выход модели
            outputs = model(images)

            # Выбираем класс с максимальным значением
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            # Сохраняем предсказания
            all_preds.extend(preds.tolist())

            # Сохраняем реальные ответы
            all_targets.extend(targets.numpy().tolist())

    # Возвращаем всё как numpy-массивы
    return np.array(all_targets), np.array(all_preds)


# Сохраняет графики обучения: loss и accuracy по эпохам.
def save_learning_curves(history: pd.DataFrame, out_dir: Path) -> None:
    # Создаём график
    plt.figure(figsize=(10, 5))

    # Линия train loss
    plt.plot(history["epoch"], history["train_loss"], label="train_loss")

    # Линия val loss
    plt.plot(history["epoch"], history["val_loss"], label="val_loss")

    # Линия train accuracy
    plt.plot(history["epoch"], history["train_acc"], label="train_acc")

    # Линия val accuracy
    plt.plot(history["epoch"], history["val_acc"], label="val_acc")

    # Подписи осей и заголовок
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.title("Learning Curves")

    # Легенда
    plt.legend()

    # Компактное размещение элементов
    plt.tight_layout()

    # Сохраняем изображение графика
    plt.savefig(out_dir / "learning_curves.png", dpi=150)

    # Закрываем график
    plt.close()


# Сохраняет матрицу ошибок в виде картинки.
def save_confusion_matrix(cm: np.ndarray, class_names: List[str], out_dir: Path) -> None:
    # Создаём фигуру и ось
    fig, ax = plt.subplots(figsize=(7, 6))

    # Показываем матрицу как heatmap
    im = ax.imshow(cm)

    # Задаём подписи по осям
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)

    # Подписи осей
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    # Заголовок
    ax.set_title("Confusion Matrix")

    # Вписываем значения в каждую ячейку матрицы
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center")

    # Цветовая шкала справа
    fig.colorbar(im, ax=ax)

    # Подгоняем макет
    plt.tight_layout()

    # Сохраняем картинку
    plt.savefig(out_dir / "confusion_matrix.png", dpi=150)

    # Закрываем фигуру
    plt.close(fig)


# Экспортирует обученную модель в формат ONNX.
def export_to_onnx(model: nn.Module, config: TrainConfig, out_path: Path) -> None:
    # Режим оценки
    model.eval()

    # Создаём фиктивный входной тензор нужной формы:
    # batch_size=1, 3 канала, image_size x image_size
    dummy = torch.randn(1, 3, config.image_size, config.image_size).to(config.device)

    # Экспортируем модель в ONNX
    torch.onnx.export(
        model,
        dummy,
        out_path,

        # Имя входа модели
        input_names=["input"],

        # Имя выхода модели
        output_names=["logits"],

        # Указываем, что размер batch может меняться
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},

        # Версия ONNX opset
        opset_version=17,
    )


# Главная функция программы.
def main() -> None:
    # Считываем конфигурацию из аргументов командной строки
    config = parse_args()

    # Фиксируем случайность
    set_seed(config.seed)

    # Папка для сохранения результатов конкретной модели
    out_dir = Path(config.output_root) / config.model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Загружаем train/val/test и список классов
    loaders, class_names = build_dataloaders(config)

    # Создаём модель и переносим на нужное устройство
    model = build_model(config.model_name, num_classes=len(class_names)).to(config.device)

    # Если включён режим заморозки backbone,
    # сначала обучаем только классификационную голову
    if config.freeze_backbone:
        freeze_backbone(model)

    # Функция потерь для многоклассовой классификации
    criterion = nn.CrossEntropyLoss()

    # Создаём оптимизатор только для обучаемых параметров
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.lr,
        weight_decay=config.weight_decay
    )

    # Планировщик learning rate:
    # если val_acc не улучшается, learning rate уменьшается
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    # Список строк истории обучения
    history_rows = []

    # Лучшая точность на валидации
    best_val_acc = -1.0

    # Файл, куда будет сохранена лучшая модель
    best_model_path = out_dir / "best_model.pth"

    # Основной цикл по эпохам
    for epoch in range(1, config.epochs + 1):
        # Если backbone был заморожен и пришло время разморозить всю сеть
        if config.freeze_backbone and epoch == config.unfreeze_at_epoch:
            # Размораживаем все слои
            unfreeze_all(model)

            # Создаём новый оптимизатор уже для всех параметров,
            # но с меньшим learning rate
            optimizer = AdamW(model.parameters(), lr=config.lr / 10, weight_decay=config.weight_decay)

            # Сбрасываем планировщик
            scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

        # Одна эпоха обучения на train
        train_loss, train_acc = run_epoch(
            model, loaders["train"], criterion, optimizer, config.device, train=True
        )

        # Одна эпоха валидации на val
        val_loss, val_acc = run_epoch(
            model, loaders["val"], criterion, optimizer, config.device, train=False
        )

        # Обновляем scheduler по качеству на валидации
        scheduler.step(val_acc)

        # Сохраняем все метрики эпохи
        history_rows.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": optimizer.param_groups[0]["lr"],
        })

        # Печатаем краткую информацию по эпохе
        print(f"Epoch {epoch:02d}/{config.epochs} | train_acc={train_acc:.4f} | val_acc={val_acc:.4f}")

        # Если текущая модель лучше всех предыдущих — сохраняем её веса
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)

    # Историю обучения переводим в таблицу pandas
    history = pd.DataFrame(history_rows)

    # Сохраняем историю в CSV
    history.to_csv(out_dir / "history.csv", index=False)

    # Сохраняем графики обучения
    save_learning_curves(history, out_dir)

    # Загружаем веса лучшей модели
    model.load_state_dict(torch.load(best_model_path, map_location=config.device))

    # Оцениваем модель на тестовой выборке
    y_true, y_pred = evaluate_full(model, loaders["test"], config.device)

    # Считаем точность на тесте
    test_acc = accuracy_score(y_true, y_pred)

    # Строим матрицу ошибок
    cm = confusion_matrix(y_true, y_pred)

    # Сохраняем матрицу ошибок как изображение
    save_confusion_matrix(cm, class_names, out_dir)

    # Сохраняем названия классов в txt-файл
    with open(out_dir / "class_names.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(class_names))

    # Готовим словарь с метриками и конфигурацией
    metrics = {
        "config": asdict(config),
        "class_names": class_names,
        "best_val_accuracy": best_val_acc,
        "test_accuracy": float(test_acc),
        "confusion_matrix": cm.tolist(),
    }

    # Сохраняем всё в JSON
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # При необходимости экспортируем модель в ONNX
    if config.export_onnx:
        export_to_onnx(model, config, out_dir / "best_model.onnx")

    # Финальное сообщение
    print("Готово. Артефакты сохранены в:", out_dir)


# Точка входа в программу.
# main() будет вызвана только если файл запускается напрямую.
if __name__ == "__main__":
    main()



#ResNet18 — это свёрточная сеть с residual connections (остаточными связями).

#EfficientNet-B0 — это тоже свёрточная сеть, но из семейства EfficientNet, где упор на compound scaling — сбалансированное масштабирование глубины, ширины и разрешения.