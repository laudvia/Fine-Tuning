from __future__ import annotations

# Path нужен для удобной проверки существования файлов и работы с путями.
from pathlib import Path

# List используется для аннотации типов.
from typing import List

# numpy нужен для подготовки изображения, вычисления softmax и работы с массивами.
import numpy as np

# onnxruntime выполняет инференс по ONNX-модели.
import onnxruntime as ort

# streamlit используется для создания простого веб-интерфейса.
import streamlit as st

# PIL.Image нужен для открытия и обработки загруженного изображения.
from PIL import Image


# Средние значения по каналам RGB для нормализации.
# Эти значения соответствуют стандартной нормализации ImageNet,
# которая обычно используется для предобученных моделей.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)

# Стандартные отклонения по каналам RGB для нормализации.
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# Подготавливает изображение к подаче в модель.
def preprocess(image: Image.Image, image_size: int) -> np.ndarray:
    # Переводим изображение в RGB,
    # чтобы гарантированно было 3 цветовых канала.
    image = image.convert("RGB").resize((image_size, image_size))

    # Преобразуем изображение в numpy-массив и приводим значения пикселей к диапазону [0, 1].
    arr = np.asarray(image, dtype=np.float32) / 255.0

    # Нормализуем изображение по каналам:
    # (x - mean) / std
    arr = (arr - MEAN) / STD

    # Меняем порядок осей:
    # было (height, width, channels),
    # станет (channels, height, width),
    # так как модель ожидает именно такой формат.
    arr = np.transpose(arr, (2, 0, 1))

    # Добавляем размерность batch,
    # чтобы из (C, H, W) получить (1, C, H, W).
    arr = np.expand_dims(arr, axis=0)

    # Возвращаем итоговый тензор в формате float32.
    return arr.astype(np.float32)


# Загружает список названий классов из текстового файла.
# Ожидается, что в class_names.txt каждый класс записан с новой строки.
def load_classes(path: str | Path) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        # strip() удаляет пробелы и переносы строк,
        # а условие if line.strip() отбрасывает пустые строки.
        return [line.strip() for line in f if line.strip()]


# Выполняет предсказание через ONNX Runtime
# и возвращает вероятности по классам.
def predict(session: ort.InferenceSession, image_tensor: np.ndarray) -> np.ndarray:
    # Получаем имя входа модели.
    # У ONNX-модели вход может называться, например, "input".
    input_name = session.get_inputs()[0].name

    # Запускаем модель:
    # None означает "вернуть все выходы модели".
    # На вход подаём словарь вида {имя_входа: тензор}.
    outputs = session.run(None, {input_name: image_tensor})[0]

    # Убираем batch-измерение:
    # если выход был формы (1, num_classes),
    # то logits станет формы (num_classes,)
    logits = outputs[0]

    # Вычисляем softmax вручную:
    # сначала вычитаем максимум для численной устойчивости,
    # затем берём exp и нормируем на сумму.
    exps = np.exp(logits - np.max(logits))
    probs = exps / exps.sum()

    # Возвращаем вероятности по классам.
    return probs


# Настройка страницы Streamlit:
# заголовок вкладки браузера и ширина макета.
st.set_page_config(page_title="Fine-Tuning ONNX Classifier", layout="centered")

# Основной заголовок приложения.
st.title("Классификация изображения через ONNX")

# Краткое описание назначения приложения.
st.write("Загрузите экспортированную модель и изображение для локального инференса на CPU.")

# Поле ввода пути к ONNX-модели.
# По умолчанию подставлен путь к resnet18.
onnx_path = st.text_input("Путь к ONNX-модели", value="experiments/artifacts/resnet18/best_model.onnx")

# Поле ввода пути к файлу с названиями классов.
classes_path = st.text_input("Путь к class_names.txt", value="experiments/artifacts/resnet18/class_names.txt")

# Поле ввода размера изображения.
# Оно должно соответствовать размеру, на котором модель обучалась.
image_size = st.number_input("Размер изображения", min_value=64, max_value=512, value=224, step=32)

# Виджет загрузки изображения.
# Разрешены только форматы png, jpg, jpeg.
uploaded = st.file_uploader("Выберите изображение", type=["png", "jpg", "jpeg"])

# Если пользователь загрузил изображение, продолжаем обработку.
if uploaded is not None:
    # Открываем изображение через PIL.
    image = Image.open(uploaded)

    # Показываем загруженное изображение в интерфейсе.
    st.image(image, caption="Загруженное изображение", use_container_width=True)

    # Проверяем, существуют ли файл модели и файл с классами.
    if Path(onnx_path).exists() and Path(classes_path).exists():
        # Загружаем список классов.
        class_names = load_classes(classes_path)

        # Создаём ONNX-сессию для выполнения модели на CPU.
        session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

        # Подготавливаем изображение к подаче в модель.
        tensor = preprocess(image, int(image_size))

        # Получаем вероятности по классам.
        probs = predict(session, tensor)

        # Находим индекс класса с максимальной вероятностью.
        pred_idx = int(np.argmax(probs))

        # Выводим основной результат классификации.
        st.subheader("Результат")
        st.write(f"**Предсказанный класс:** {class_names[pred_idx]}")
        st.write(f"**Уверенность:** {float(probs[pred_idx]):.4f}")

        # Выводим вероятности по всем классам.
        st.subheader("Вероятности по классам")
        for idx, class_name in enumerate(class_names):
            st.write(f"{class_name}: {float(probs[idx]):.4f}")
    else:
        # Если один из путей указан неправильно,
        # показываем сообщение об ошибке.
        st.error("Проверьте пути к ONNX-модели и class_names.txt")
        