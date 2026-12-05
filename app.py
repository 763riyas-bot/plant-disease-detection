import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import os

st.set_page_config(page_title="Plant Disease Diagnoser", layout="centered")
st.title("🌱 Plant Leaf Disease Detection & Care")

def build_model(num_classes=38):
    base_model = tf.keras.applications.MobileNetV2(weights=None, include_top=False, input_shape=(224, 224, 3))
    x = base_model.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    predictions = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
    model = tf.keras.models.Model(inputs=base_model.input, outputs=predictions)
    return model

@st.cache_resource
def load_resources():
    model = build_model(num_classes=38)
    weights_file = 'best_leaf_disease_model_weights.weights.h5'
    if not os.path.exists(weights_file):
        raise FileNotFoundError(f"Missing weights file: {weights_file}")
    model.load_weights(weights_file)
    with open('class_indices.json', 'r') as f:
        indices = json.load(f)
    labels = list(indices.keys())
    return model, labels

try:
    model, labels = load_resources()
    st.success("✅ Deep Learning Diagnostic Engine loaded successfully!")
except Exception as e:
    st.error(f"❌ Initialization Error: {e}")

uploaded_file = st.file_uploader("Choose a crop leaf image...", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption='Uploaded Image', use_container_width=True)
    img_resized = img.resize((224, 224))
    img_array = np.array(img_resized) / 255.0
    img_batch = np.expand_dims(img_array, axis=0)
    if st.button("Run Diagnostics"):
        with st.spinner("Analyzing..."):
            preds = model.predict(img_batch)
            class_idx = np.argmax(preds[0])
            confidence = preds[0][class_idx] * 100
            st.metric(label="Predicted Condition", value=labels[class_idx], delta=f"{confidence:.2f}% Confidence")
