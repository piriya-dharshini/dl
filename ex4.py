from tensorflow.keras.applications.vgg16 import VGG16
from tensorflow.keras.preprocessing.image import img_to_array,load_img
from tensorflow.keras.applications.vgg16 import preprocess_input,decode_predictions
import numpy as np

model=VGG16(weights="imagenet")
img=load_img(r"C:\sem-7\deep learning\ModelExam\Testing\notumor\Te-no_0010.jpg",target_size=(224,224))
x=img_to_array(img)
x=np.expand_dims(x,axis=0)
x=preprocess_input(x)

preds=model.predict(x)
preds=decode_predictions(preds,top=3)[0]

for pred in preds:
    print(pred)


