import streamlit as st
import requests
from PIL import Image
import io
import base64
import json
import numpy as np

# Настройка страницы
st.set_page_config(layout="wide", page_title="Land Use AI")

st.title("🌍 Сегментация спутниковых снимков")

# Сайдбар
with st.sidebar:
    st.header("Легенда")
    st.markdown("""
    - 🟦 **Голубой:** Город (Urban)
    - 🟨 **Желтый:** Поля (Agri)
    - 🟪 **Фиолетовый:** Луга (Range)
    - 🟩 **Зеленый:** Лес (Forest)
    - 🔵 **Синий:** Вода (Water)
    - ⬜ **Белый:** Пустырь (Barren)
    """)

uploaded_file = st.file_uploader("Загрузить снимок", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🛰️ Исходный снимок")
        st.image(image, use_column_width=True)

    if st.button("Запустить сегментацию", type="primary"):
        with st.spinner('Обработка и векторизация...'):
            try:
                # Отправляем на сервер
                files = {"file": uploaded_file.getvalue()}
                response = requests.post("http://127.0.0.1:8000/predict", files=files)
                
                if response.status_code == 200:
                    data = response.json()
                    
                    # 1. Декодируем картинку из Base64
                    img_data = base64.b64decode(data["image_base64"])
                    result_image = Image.open(io.BytesIO(img_data))
                    
                    with col2:
                        st.subheader("🎨 Результат")
                        st.image(result_image, use_column_width=True)
                    
                    st.divider()
                    st.subheader("📥 Экспорт результатов")
                    
                    # Кнопка 1: Скачать PNG (Картинка)
                    st.download_button(
                        label="📷 Скачать маску (PNG)",
                        data=img_data,
                        file_name="segmentation_mask.png",
                        mime="image/png"
                    )
                    
                    # Кнопка 2: Скачать GeoJSON (Вектор)
                    geojson_str = json.dumps(data["geojson"], indent=2)
                    st.download_button(
                        label="🗺️ Скачать вектор (GeoJSON)",
                        data=geojson_str,
                        file_name="segmentation_vectors.geojson",
                        mime="application/json"
                    )
                    
                    # Кнопка 3: Скачать GeoTIFF (Растр)
                    # Создаем TIFF на лету из сырой маски
                    mask_arr = np.array(data["mask_raw"], dtype=np.uint8)
                    tiff_buffer = io.BytesIO()
                    tiff_img = Image.fromarray(mask_arr)
                    tiff_img.save(tiff_buffer, format="TIFF")
                    
                    st.download_button(
                        label="🌍 Скачать растр (GeoTIFF)",
                        data=tiff_buffer.getvalue(),
                        file_name="segmentation_raster.tif",
                        mime="image/tiff"
                    )
                    
                else:
                    st.error(f"Ошибка сервера: {response.status_code}")
                    
            except Exception as e:
                st.error(f"Ошибка: {e}")