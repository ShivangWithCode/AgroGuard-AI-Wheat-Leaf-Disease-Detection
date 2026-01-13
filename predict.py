import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load trained model
model = tf.keras.models.load_model("model/wheat_leaf_mobilenet.h5")

# Image path
img_path = "test_image.jpg"   # yahan image ka naam

# Load & preprocess image
img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
prediction = model.predict(img_array)[0][0]

print("Prediction value:", prediction)

if prediction < 0.5:
    print("❌ Diseased Wheat Leaf")
else:
    print("✅ Healthy Wheat Leaf")
