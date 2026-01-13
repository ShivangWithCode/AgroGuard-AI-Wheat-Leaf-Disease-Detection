import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load model
model = tf.keras.models.load_model("model/wheat_leaf_mobilenet.h5")

st.set_page_config(page_title="AgroGuard AI", page_icon="🌾")

st.title("🌾 AgroGuard AI")
st.write("Wheat Leaf Disease Detection using Deep Learning")

uploaded_file = st.file_uploader(
    "Upload a Wheat Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    if st.button("🔍 Predict"):
      prediction = model.predict(img_array)[0][0]
      st.write("Prediction value:", prediction)

      if prediction < 0.5:
        st.error("❌ Diseased Wheat Leaf")
      else:
        st.success("✅ Healthy Wheat Leaf")

