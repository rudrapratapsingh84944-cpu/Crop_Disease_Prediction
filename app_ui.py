import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

# Load trained model
model = tf.keras.models.load_model("crop_disease_model.keras")

# Load class names
with open("class_names.json", "r") as f:
    class_names = json.load(f)

# Page settings
st.set_page_config(
    page_title="Crop Disease Prediction",
    page_icon="🌱",
    layout="centered"
)

st.title("🌱 Crop Disease Prediction")
st.write("Upload a crop/plant image to predict its disease.")

# Upload image
uploaded_file = st.file_uploader(
    "Choose a plant image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Prepare image
    img = image.resize((160, 160))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    predictions = model.predict(img_array)

    predicted_index = np.argmax(predictions[0])
    predicted_class = class_names[predicted_index]
    confidence = np.max(predictions[0]) * 100

    st.success(f"Prediction: {predicted_class}")
    st.info(f"Confidence: {confidence:.2f}%")