import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
import cv2

# Load model
model = load_model("model.h5")

# Fashion labels
labels = [
    "T-shirt/top","Trouser","Pullover","Dress","Coat",
    "Sandal","Shirt","Sneaker","Bag","Ankle boot"
]

st.title("👕 Fashion MNIST Classifier App")
st.write("Upload an image and get prediction")

# Upload image
uploaded_file = st.file_uploader("Upload Image", type=["jpg","png","jpeg"])

# Preprocessing function
def preprocess(image):
    img = Image.open(image).convert('L')   # grayscale
    img = img.resize((28,28))
    img = np.array(img)

    img = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY_INV)[1]
    img = img / 255.0
    img = img.reshape(1,28,28,1)

    return img

# Prediction
if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded Image", width=200)

    img = preprocess(uploaded_file)

    prediction = model.predict(img)

    label_index = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    st.success(f"Prediction: {labels[label_index]}")
    st.info(f"Confidence: {confidence:.2f}%")