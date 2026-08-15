import os
import json
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Dataset location
DATASET_DIR = r"C:\Users\intel 2025\Downloads\PlantVillage-Dataset-master\PlantVillage-Dataset-master\raw\color"

IMG_SIZE = (160, 160)
BATCH_SIZE = 32
SEED = 42

print("Checking dataset...")
print("Dataset path:", DATASET_DIR)

if not os.path.exists(DATASET_DIR):
    raise FileNotFoundError("Dataset folder not found. Check the DATASET_DIR path.")

# Load dataset
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names

print("\nClasses found:", len(class_names))
print(class_names)

# Save class names
with open("class_names.json", "w") as f:
    json.dump(class_names, f)

# Improve performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# Data augmentation
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

# Pretrained MobileNetV2
base_model = MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

# Build model
inputs = layers.Input(shape=(160, 160, 3))

x = data_augmentation(inputs)
x = preprocess_input(x)

x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)

outputs = layers.Dense(len(class_names), activation="softmax")(x)

model = models.Model(inputs, outputs)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nStarting training...")
print("This may take some time depending on your laptop.\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=3
)

# Save model
model.save("crop_disease_model.keras")

print("\n===================================")
print("TRAINING COMPLETED SUCCESSFULLY!")
print("Model saved as: crop_disease_model.keras")
print("Classes saved as: class_names.json")
print("===================================")