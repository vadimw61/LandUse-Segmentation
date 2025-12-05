# 🌍 Land Use Segmentation App

Веб-приложение для семантической сегментации типов землепользования на спутниковых снимках с использованием глубокого обучения.

Проект выполнен в рамках курса **«Технологии искусственного интеллекта при обработке геодезических и гравиметрических данных»**.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.25%2B-red)

## 📋 Описание проекта

Приложение решает задачу автоматического дешифрирования спутниковых снимков. Пользователь загружает изображение (RGB), а нейросеть возвращает карту классификации поверхности и векторные данные для использования в ГИС.

### Основные возможности:
*   **AI-Сегментация:** Использование архитектуры U-Net с энкодером ResNet34.
*   **Интерактивный интерфейс:** Удобный веб-UI на базе Streamlit.
*   **REST API:** Быстрый бэкенд на FastAPI для обработки запросов.
*   **Экспорт результатов:**
    *   📷 **PNG:** Визуальная маска с цветовым кодированием.
    *   🗺️ **GeoJSON:** Векторные полигоны объектов (для QGIS/ArcGIS).
    *   🌍 **GeoTIFF:** Растровый файл с метками классов.

### Классы объектов:
Модель обучена распознавать 7 типов поверхности (на базе датасета DeepGlobe Land Cover):
1.  🟦 **Urban** (Городская застройка)
2.  🟨 **Agriculture** (Сельское хозяйство)
3.  🟪 **Rangeland** (Пастбища/Луга)
4.  🟩 **Forest** (Лес)
5.  🔵 **Water** (Вода)
6.  ⬜ **Barren** (Пустырь/Грунт)
7.  ⚫ **Unknown** (Неизвестно)

## 🛠 Технологический стек

*   **Deep Learning:** TensorFlow, Keras, Segmentation Models.
*   **Backend:** FastAPI, Uvicorn, Python-Multipart.
*   **Frontend:** Streamlit, Pillow.
*   **Data Processing:** OpenCV, NumPy, Rasterio, Shapely.

## 📂 Структура проекта

```text
LandUse-Segmentation/
├── api/
│   └── main.py           # Серверная часть (FastAPI + загрузка модели)
├── ui/
│   └── app.py            # Клиентская часть (Streamlit интерфейс)
├── models/
│   └── best_land_use_model.h5  # Обученные веса нейросети
├── notebooks/
│   └── Training.ipynb    # Jupyter Notebook с процессом обучения и EDA
├── src/                  # Вспомогательные скрипты
├── requirements.txt      # Список зависимостей
└── README.md             # Документация
```

## 🚀 Установка и запуск

Для запуска проекта на локальной машине выполните следующие шаги:

### 1. Клонирование репозитория
```bash
git clone https://github.com/ВАШ_ЮЗЕРНЕЙМ/LandUse-Segmentation.git
cd LandUse-Segmentation
```

### 2. Создание окружения (Рекомендуется)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. Установка зависимостей
```bash
pip install -r requirements.txt
```

### 4. Запуск приложения
Вам потребуется открыть **два терминала** (командные строки).

**Терминал 1: Запуск Бэкенда (Сервер обработки)**
Находитесь в корневой папке проекта.
```bash
python -m uvicorn api.main:app --reload
```
*Сервер запустится по адресу: `http://127.0.0.1:8000`*

**Терминал 2: Запуск Фронтенда (Интерфейс)**
Находитесь в корневой папке проекта.
```bash
streamlit run ui/app.py
```
*Сайт автоматически откроется в браузере по адресу: `http://localhost:8501`*

"⚠️ **Важно:** Скачайте файл модели [по этой ссылке](https://drive.google.com/file/d/1kzsw7VF0Wm3-6yDp5jqMXpmQgk0ibs74/view?usp=sharing) и положите его в папку `models/`."
