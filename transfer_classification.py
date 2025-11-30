import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from keras.models import load_model

# -----------------------------
# 1️⃣ Load Model
# -----------------------------
model = load_model(r'C:\sem-7\deep learning\ModelExam\transfer_learning_model.h5')

eval_dir = r'C:\sem-7\deep learning\ModelExam\test'

# -----------------------------
# 3️⃣ Prediction Utilities
# -----------------------------
classes = ['CNV', 'DME', 'DRUSEN', 'NORMAL']

def preprocess_image(img_path, target_size=(224,224)):
    """Load and preprocess an image for prediction"""
    img = load_img(img_path, target_size=target_size)
    x = img_to_array(img) / 255.0
    x = np.expand_dims(x, axis=0)
    return x

def predict_image(img_path):
    """Predict class from image path"""
    x = preprocess_image(img_path)
    preds = model.predict(x)
    pred_idx = np.argmax(preds)
    return pred_idx, classes[pred_idx]

# -----------------------------
# 4️⃣ Test Folder
# -----------------------------
for class_name in classes:
    folder_path = os.path.join(eval_dir, class_name)
    for file in os.listdir(folder_path):
        if file.lower().endswith((".jpeg", ".jpg", ".png")):
            image_path = os.path.join(folder_path, file)
            pred_idx, pred_name = predict_image(image_path)
            print(f"{file} --> Predicted: {pred_name}")
