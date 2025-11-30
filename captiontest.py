# test_caption_model.py
import pickle
import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Dropout, add
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.densenet import DenseNet169, preprocess_input

# -----------------------------
# Load tokenizer
# -----------------------------
tokenizer = pickle.load(open(r"C:\Users\tigco\Downloads\caption_densenet_oct.pkl", "rb"))
vocab_size = len(tokenizer.word_index) + 1
max_len = 34  # same max_len used in training

# -----------------------------
# Rebuild the same model architecture
# -----------------------------
def define_model(vocab_size, max_length):
    inputs1 = Input(shape=(1664,))
    fe1 = Dropout(0.5)(inputs1)
    fe2 = Dense(256, activation='relu')(fe1)

    inputs2 = Input(shape=(max_length,))
    se1 = Embedding(vocab_size, 256, mask_zero=True)(inputs2)
    se2 = Dropout(0.5)(se1)
    se3 = LSTM(256)(se2)

    decoder1 = add([fe2, se3])
    decoder2 = Dense(256, activation='relu')(decoder1)
    outputs = Dense(vocab_size, activation='softmax')(decoder2)

    model = Model(inputs=[inputs1, inputs2], outputs=outputs)
    model.compile(loss='categorical_crossentropy', optimizer='adam')
    return model

# -----------------------------
# Rebuild and load weights
# -----------------------------
model = define_model(vocab_size, max_len)
model.load_weights(r"C:\Users\tigco\Downloads\caption_densenet_oct.h5")
print("✅ Model rebuilt and weights loaded successfully!")

# -----------------------------
# Save rebuilt model in modern format
# -----------------------------
rebuilt_keras_file = r"caption_DenseNet169_braintumor_rebuilt1.h5"
model.save(rebuilt_keras_file)
print(f"✅ Rebuilt model saved as '{rebuilt_keras_file}' for direct future use!")

# -----------------------------
# Feature extractor (DenseNet169)
# -----------------------------
vgg_base = DenseNet169(weights='imagenet', include_top=False, pooling='avg')

def preprocess_image(img_path):
    img = load_img(img_path, target_size=(224,224))
    img = img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)
    feat = vgg_base.predict(img, verbose=0)
    return feat

# -----------------------------
# Caption generation
# -----------------------------
def generate_caption(model, tokenizer, photo_feat, max_len):
    in_text = "startseq"
    for i in range(max_len):
        sequence = tokenizer.texts_to_sequences([in_text])[0]
        sequence = np.pad(sequence, (0, max_len - len(sequence)), 'constant')
        yhat = model.predict([photo_feat, sequence.reshape(1, max_len)], verbose=0)
        yhat = np.argmax(yhat)
        word = tokenizer.index_word.get(yhat)
        if word is None:
            break
        in_text += ' ' + word
        if word == 'endseq':
            break
    return in_text

        
photo_feat = preprocess_image(r"C:\sem-7\deep learning\ModelExam\test\DME\DME-9583225-2.jpeg")
caption = generate_caption(model, tokenizer, photo_feat, max_len)
print(f" {caption}")
