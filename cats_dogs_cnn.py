# ------------------------------------------------------------
# Cats vs Dogs CNN (TensorFlow)
# Train using PetImages folder
# Test using custom image
# ------------------------------------------------------------

import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing import image

# ---------------- CONFIG ----------------

IMG_SIZE = (128,128)
BATCH_SIZE = 32
EPOCHS = 5

DATASET_PATH = "PetImages"

print("\n===== Cats vs Dogs CNN Training =====")

# ------------------------------------------------
# STEP 1 : REMOVE CORRUPTED IMAGES
# ------------------------------------------------

def clean_dataset(path):

    removed = 0

    for folder in ["Cat","Dog"]:

        folder_path = os.path.join(path,folder)

        for file in os.listdir(folder_path):

            file_path = os.path.join(folder_path,file)

            try:
                img = Image.open(file_path)
                img.verify()

            except:
                os.remove(file_path)
                removed += 1

    print("Corrupted images removed:", removed)

clean_dataset(DATASET_PATH)

# ------------------------------------------------
# STEP 2 : DATA GENERATOR
# ------------------------------------------------

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

train_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training'
)

val_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation'
)

# ------------------------------------------------
# STEP 3 : CNN MODEL
# ------------------------------------------------

model = Sequential([

Conv2D(32,(3,3),activation='relu',input_shape=(128,128,3)),
MaxPooling2D(2,2),

Conv2D(64,(3,3),activation='relu'),
MaxPooling2D(2,2),

Conv2D(128,(3,3),activation='relu'),
MaxPooling2D(2,2),

Flatten(),

Dense(128,activation='relu'),

Dense(1,activation='sigmoid')

])

model.compile(
optimizer='adam',
loss='binary_crossentropy',
metrics=['accuracy']
)

model.summary()

# ------------------------------------------------
# STEP 4 : TRAIN MODEL
# ------------------------------------------------

print("\nTraining started...\n")

model.fit(
train_data,
epochs=EPOCHS,
validation_data=val_data
)

print("\nTraining finished!")

# ------------------------------------------------
# STEP 5 : TEST CUSTOM IMAGE
# ------------------------------------------------

def predict_image(img_path):

    img = image.load_img(img_path,target_size=IMG_SIZE)

    img_array = image.img_to_array(img)/255.0

    img_array = np.expand_dims(img_array,axis=0)

    prediction = model.predict(img_array)[0][0]

    if prediction > 0.5:
        print("\nPrediction : DOG 🐶")
    else:
        print("\nPrediction : CAT 🐱")

# Ask user for image path
test_image = input("\nEnter image path to test: ")

predict_image(test_image)

print("\n===== DONE =====")