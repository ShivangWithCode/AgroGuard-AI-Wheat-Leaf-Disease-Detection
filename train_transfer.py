import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# -------------------------
# BASIC SETTINGS
# -------------------------
IMG_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 5

# -------------------------
# DATASET PATH
# -------------------------
train_path = "dataset/train"

# -------------------------
# IMAGE GENERATOR
# -------------------------
train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2   # 20% data validation ke liye
)

train_data = train_gen.flow_from_directory(
    train_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="training"
)

val_data = train_gen.flow_from_directory(
    train_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation"
)

# -------------------------
# PRETRAINED MODEL
# -------------------------
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base_model.trainable = False  # IMPORTANT (Transfer Learning)

# -------------------------
# CUSTOM LAYERS
# -------------------------
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(64, activation="relu")(x)
output = Dense(1, activation="sigmoid")(x)

model = Model(inputs=base_model.input, outputs=output)

# -------------------------
# COMPILE MODEL
# -------------------------
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# -------------------------
# TRAIN MODEL
# -------------------------
model.fit(
    train_data,
    epochs=EPOCHS,
    validation_data=val_data
)

# -------------------------
# SAVE MODEL
# -------------------------
model.save("model/wheat_leaf_mobilenet.h5")

print("✅ Model training complete. Model saved successfully.")
