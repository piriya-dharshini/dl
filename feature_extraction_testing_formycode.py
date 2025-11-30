
import os
import numpy as np
from keras.preprocessing.image import load_img, img_to_array
from keras.models import load_model
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
from keras.applications.densenet import DenseNet169
from keras.models import Model
from keras.applications.densenet import preprocess_input
# -------------------------
# Load Model
# -------------------------

feature_extractor = DenseNet169(weights='imagenet', include_top=False,
                          input_shape=(224,224,3))

# -----------------------------
# 2️⃣ Load Classifier (feature-based)
# -----------------------------
classifier = load_model(r"C:\Users\tigco\Downloads\densenet169_brain_tumour_feature_extraction_ex_6.h5")
classes = ["glioma", "meningioma", "pituitary", "notumor"]


# -----------------------------
# 3️⃣ Extract features from image
# -----------------------------
def extract_features(img_path):
    img = load_img(img_path, target_size=(224,224))
    x = img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    features = feature_extractor.predict(x)
    return features


def predict_image(img_path):
    features = extract_features(img_path)
    preds = classifier.predict(features)
    pred_idx = np.argmax(preds)
    return pred_idx
# -------------------------
# Test entire dataset folder
# -------------------------
true_labels = []
pred_labels = []

base_folder = r"C:\sem-7\deep learning\ModelExam\Testing"

for class_index, class_name in enumerate(classes):
    
    folder_path = base_folder + "\\"+ class_name 
    print(class_name,folder_path)
    for file in os.listdir(folder_path):
        if file.endswith(".jpg"):
            image_path = os.path.join(folder_path, file)

            pred_idx = predict_image(image_path)

            # Store results
            true_labels.append(class_index)
            pred_labels.append(pred_idx)

            print(file, "-->", classes[pred_idx])


# -------------------------
# Evaluation Metrics
# -------------------------
print("\n\n========= RESULTS =========\n")

# Accuracy
acc = accuracy_score(true_labels, pred_labels)
print("Accuracy:", acc)

# Classification Report
print("\nClassification Report:\n")
print(classification_report(true_labels, pred_labels, target_names=classes))

# Confusion Matrix
print("\nConfusion Matrix:\n")
cm=confusion_matrix(true_labels, pred_labels)
plt.imshow(cm)
plt.show()