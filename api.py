from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import numpy as np
import tensorflow as tf
from PIL import Image
import io

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# تحميل الموديل مرة واحدة عند التشغيل
print("Loading Model...")
model = tf.keras.models.load_model('weather_model.keras')
CLASSES = ['dew', 'fogsmog', 'frost', 'glaze', 'hail', 'lightning', 'rain', 'rainbow', 'rime', 'sandstorm', 'snow']
print("Model Loaded!")

def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img = img.resize((224, 224))
    img_array = np.array(img)
    # VGG16 Preprocessing logic (mean subtraction if needed, or simple normalize)
    # هنا سنستخدم نفس طريقة التدريب (VGG16 preprocess_input عادة تتوقع 0-255 inputs لكن keras application function أفضل)
    # للتبسيط سنستخدم الطريقة اليدوية الشائعة:
    img_array = tf.keras.applications.vgg16.preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    processed_img = preprocess_image(contents)
    
    prediction = model.predict(processed_img)
    class_index = np.argmax(prediction[0])
    confidence = float(np.max(prediction[0]))
    
    return {
        "class": CLASSES[class_index],
        "confidence": f"{confidence:.2f}"
    }

# تشغيل السيرفر على الشبكة المحلية لكي يراه الموبايل
if __name__ == "__main__":
    # 0.0.0.0 تعني السماح بالاتصال من أي جهاز على الشبكة
    uvicorn.run(app, host="0.0.0.0", port=8000)