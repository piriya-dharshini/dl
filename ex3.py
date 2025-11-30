from tensorflow.keras.preprocessing.image import load_img,img_to_array,ImageDataGenerator
import numpy as np
import matplotlib.pyplot as plt

img=load_img("C:\sem-7\deep learning\ModelExam\Screenshot 2025-10-08 153159.png",target_size=(224,224))
x=img_to_array(img)
samples=np.expand_dims(x,axis=0)

datagen=ImageDataGenerator(height_shift_range=0.5)
it=datagen.flow(samples,batch_size=1)

for i in range(9):
    plt.subplot(330+1+i)
    batch=next(it)
    image=batch[0].astype("uint8")
    plt.imshow(image)
plt.show()


datagen=ImageDataGenerator(width_shift_range=0.5)
it=datagen.flow(samples,batch_size=1)

for i in range(9):
    plt.subplot(330+1+i)
    batch=next(it)
    image=batch[0].astype("uint8")
    plt.imshow(image)
plt.show()


datagen=ImageDataGenerator(brightness_range=[0.2,1.0])
it=datagen.flow(samples,batch_size=1)

for i in range(9):
    plt.subplot(330+1+i)
    batch=next(it)
    image=batch[0].astype("uint8")
    plt.imshow(image)
plt.show()

datagen=ImageDataGenerator(horizontal_flip=True)
it=datagen.flow(samples,batch_size=1)

for i in range(9):
    plt.subplot(330+1+i)
    batch=next(it)
    image=batch[0].astype("uint8")
    plt.imshow(image)
plt.show()

datagen=ImageDataGenerator(rotation_range=60)
it=datagen.flow(samples,batch_size=1)

for i in range(9):
    plt.subplot(330+1+i)
    batch=next(it)
    image=batch[0].astype("uint8")
    plt.imshow(image)
plt.show()


datagen=ImageDataGenerator(zoom_range=[0.5,0.2])
it=datagen.flow(samples,batch_size=1)

for i in range(9):
    plt.subplot(330+1+i)
    batch=next(it)
    image=batch[0].astype("uint8")
    plt.imshow(image)
plt.show()