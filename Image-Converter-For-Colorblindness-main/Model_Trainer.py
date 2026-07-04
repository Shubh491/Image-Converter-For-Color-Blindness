import os
import base64
import numpy as np
import pandas as pd
import tensorflow as tf
import cv2
from tensorflow.keras.models import Sequential # type: ignore
from tensorflow.keras.layers import Conv2D, MaxPooling2D, GlobalAveragePooling2D, Dense, Dropout, BatchNormalization # type: ignore
from tensorflow.keras.regularizers import l2 # type: ignore
from tensorflow.keras.preprocessing.image import ImageDataGenerator # type: ignore
from tensorflow.keras.optimizers import Adam # type: ignore
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau # type: ignore
from tensorflow.keras.utils import to_categorical # type: ignore

csv_files = {
    "normal": "normal.csv",
    "protanopia": "protonopia.csv",
    "deuteranopia": "deuteranopia.csv",
    "tritanopia": "tritanopia.csv"
}

IMG_SIZE = (64, 64)

def decode_base64_image(encoded_str):
    try:
        img_data = base64.b64decode(encoded_str)
        np_arr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        img = cv2.resize(img, IMG_SIZE)
        return img
    except Exception as e:
        print(f"Error decoding image: {e}")
        return None

def load_data():
    X, y = [], []
    label_map = {"normal": 0, "protanopia": 1, "deuteranopia": 2, "tritanopia": 3}

    for label, csv_file in csv_files.items():
        df = pd.read_csv(csv_file)
        for encoded_str in df["image_base64"]:
            img = decode_base64_image(encoded_str)
            if img is not None:
                X.append(img)
                y.append(label_map[label])

    X = np.array(X, dtype=np.float32) / 255.0 
    y = to_categorical(y, num_classes=4)
    return X, y

X, y = load_data()
print(f"Loaded dataset: {X.shape[0]} images.")


datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.2,
    zoom_range=0.25,
    horizontal_flip=True,
    validation_split=0.2
)


model = Sequential([
    Conv2D(64, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(0.0005), input_shape=(64, 64, 3)),
    BatchNormalization(),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(0.0005)),
    BatchNormalization(),
    MaxPooling2D(2, 2),

    Conv2D(256, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(0.0005)),
    BatchNormalization(),
    MaxPooling2D(2, 2),

    Conv2D(512, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(0.0005)),
    BatchNormalization(),
    MaxPooling2D(2, 2),

    Conv2D(512, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(0.0005)),
    BatchNormalization(),

    GlobalAveragePooling2D(),

    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(4, activation='softmax')
])


optimizer = Adam(learning_rate=0.001)

model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])

reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.4, patience=4, verbose=1)
early_stopping = EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True, verbose=1)

model.fit(
    datagen.flow(X, y, batch_size=64, subset='training', shuffle=True),
    validation_data=datagen.flow(X, y, batch_size=64, subset='validation'),
    epochs=50,
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)


model.save("colorblind_conversion_model")
print("Model training complete and saved as 'colorblind_conversion_model'.")
