import os
import numpy as np
import cv2
import tensorflow as tf
from fastapi import FastAPI, UploadFile, File, Response
from fastapi.responses import JSONResponse
import rasterio.features
from shapely.geometry import shape, mapping
import base64

# === 1. НАСТРОЙКА И ЗАГРУЗКА МОДЕЛИ ===
os.environ["SM_FRAMEWORK"] = "tf.keras"
import keras.utils
if not hasattr(keras.utils, 'generic_utils'):
    keras.utils.generic_utils = keras.utils
import segmentation_models as sm

print("Загрузка модели...")
MODEL_PATH = "models/land_use_model.h5" 

model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        'jaccard_loss': sm.losses.cce_jaccard_loss,
        'iou_score': sm.metrics.iou_score,
        'focal_loss': sm.losses.cce_jaccard_loss,
        'categorical_focal_jaccard_loss': sm.losses.categorical_focal_jaccard_loss
    },
    compile=False
)
print("✅ Модель загружена!")

# === 2. ЦВЕТА И КЛАССЫ ===
RGB_MAP = {
    0: (0, 255, 255), 1: (255, 255, 0), 2: (255, 0, 255),
    3: (0, 255, 0),   4: (0, 0, 255),   5: (255, 255, 255), 6: (0, 0, 0)
}

CLASS_NAMES = {
    0: "Urban", 1: "Agriculture", 2: "Rangeland",
    3: "Forest", 4: "Water", 5: "Barren", 6: "Unknown"
}

def decode_prediction_to_img(pred_mask):
    h, w = pred_mask.shape
    img_color = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id, color in RGB_MAP.items():
        color_bgr = color[::-1]
        img_color[pred_mask == class_id] = color_bgr
    return img_color

# === 3. ФУНКЦИЯ СОЗДАНИЯ GEOJSON ===
def mask_to_geojson(mask):
    """Превращает маску классов в векторы"""

    mask = mask.astype(np.uint8)
    
    # Генератор форм
    shapes = rasterio.features.shapes(mask, transform=rasterio.Affine(1.0, 0, 0, 0, 1.0, 0))
    
    features = []
    for geom, val in shapes:
        class_id = int(val)
        # Создаем GeoJSON Feature
        feature = {
            "type": "Feature",
            "geometry": geom,
            "properties": {
                "class_id": class_id,
                "class_name": CLASS_NAMES.get(class_id, "Unknown")
            }
        }
        features.append(feature)
        
    return {"type": "FeatureCollection", "features": features}

# === 4. ВЕБ-ПРИЛОЖЕНИЕ ===
app = FastAPI(title="Land Use Segmentation API")

@app.post("/predict")
async def predict_segmentation(file: UploadFile = File(...)):
    # 1. Читаем и готовим картинку
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img_resized = cv2.resize(img, (256, 256))
    img_input = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB) / 255.0
    img_input = np.expand_dims(img_input, axis=0)
    
    # 2. Предсказание
    prediction = model.predict(img_input)
    pred_mask = np.argmax(prediction, axis=-1)[0] # (256, 256)
    
    # 3. Готовим цветную картинку (PNG)
    color_result = decode_prediction_to_img(pred_mask)
    _, encoded_img = cv2.imencode('.png', color_result)
    img_base64 = base64.b64encode(encoded_img).decode('utf-8')
    
    # 4. Готовим GeoJSON
    geojson_data = mask_to_geojson(pred_mask)
    
    # 5. Возвращаем всё вместе (JSON с картинкой и векторами)
    return JSONResponse(content={
        "image_base64": img_base64,
        "geojson": geojson_data,
        "mask_raw": pred_mask.tolist() 
    })