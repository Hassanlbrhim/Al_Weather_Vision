import os
import zipfile
import shutil
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout
from sklearn.model_selection import train_test_split

# 1. إعداد وتنزيل البيانات
print("Checking for dataset...")
if not os.path.exists('dataset'):
    print("Dataset not found. Downloading from Kaggle...")
    # إعداد بيئة Kaggle
    os.environ['KAGGLE_CONFIG_DIR'] = os.getcwd()
    
    # محاولة التحميل
    if os.system('kaggle datasets download -d jehanbhathena/weather-dataset') != 0:
        print("Error: Could not download dataset. Make sure 'kaggle.json' is in this folder.")
        exit()

    # فك الضغط
    print("Unzipping dataset...")
    with zipfile.ZipFile("weather-dataset.zip", 'r') as zip_ref:
        zip_ref.extractall(".")
    print("Dataset unzipped.")

# 2. تنظيم البيانات
data_dir = "dataset"
train_dir = "split/train"
val_dir = "split/val"

if not os.path.exists(train_dir):
    print("Organizing data folders...")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    # التحقق من وجود المجلد dataset أو weather-dataset (أحيانا يختلف الاسم بعد فك الضغط)
    if not os.path.exists(data_dir) and os.path.exists("weather-dataset"):
        data_dir = "weather-dataset"

    for cls in os.listdir(data_dir):
        cls_path = os.path.join(data_dir, cls)
        if os.path.isdir(cls_path):
            os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
            os.makedirs(os.path.join(val_dir, cls), exist_ok=True)
            
            images = os.listdir(cls_path)
            # تقسيم سريع للبيانات (لغرض العرض)
            train_imgs, val_imgs = train_test_split(images, test_size=0.2, random_state=42)
            
            for img in train_imgs:
                shutil.copy(os.path.join(cls_path, img), os.path.join(train_dir, cls, img))
            for img in val_imgs:
                shutil.copy(os.path.join(cls_path, img), os.path.join(val_dir, cls, img))

# 3. تجهيز الصور
print("Preparing Data Generators...")
train_datagen = ImageDataGenerator(rescale=1./255, horizontal_flip=True)
val_datagen = ImageDataGenerator(rescale=1./255)

train_batch = train_datagen.flow_from_directory(
    train_dir, target_size=(224, 224), batch_size=32, class_mode='categorical'
)
val_batch = val_datagen.flow_from_directory(
    val_dir, target_size=(224, 224), batch_size=32, class_mode='categorical'
)

# 4. بناء النموذج (VGG16)
print("Building Model...")
base_model = VGG16(include_top=False, weights='imagenet', input_shape=(224, 224, 3))
base_model.trainable = False  # تجميد الطبقات لتسريع التدريب

model = Sequential([
    base_model,
    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.3),
    Dense(train_batch.num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 5. التدريب (عدد قليل من Epochs للسرعة)
print("Starting Training (This may take a few minutes)...")
model.fit(train_batch, validation_data=val_batch, epochs=3) 

# 6. حفظ الموديل
print("Saving Model...")
model.save('weather_model.keras')
print("DONE! Model saved as 'weather_model.keras'")