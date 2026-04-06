import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import json

model = tf.keras.models.load_model("herbal_model.keras")

with open("class_names.json", "r") as f:
    class_names = json.load(f)

plant_info = {
    "Ocimum Tenuiflorum (Tulsi)": "Tulsi is used for immunity, cough and stress relief.",
    "Azadirachta Indica (Neem)": "Neem is used for skin diseases and antibacterial treatment.",
    "Mentha (Mint)": "Mint helps digestion and relieves headache.",
    "Murraya Koenigii (Curry)": "Curry leaves help digestion and diabetes control."
}

st.title("🌿 Intelligent Virtual Herbal Garden")

uploaded_file = st.file_uploader("Upload a medicinal leaf image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    img = image.resize((224, 224))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    index = np.argmax(prediction)

    predicted_class = class_names[index]
    confidence = float(np.max(prediction)) * 100

    st.subheader("Predicted Plant")
    st.success(predicted_class)

    st.subheader("Confidence")
    st.write(f"{confidence:.2f}%")

    if predicted_class in plant_info:
        st.subheader("Medicinal Use")
        st.info(plant_info[predicted_class])