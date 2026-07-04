import os
import base64
import numpy as np
import pandas as pd
import tensorflow as tf
import cv2
from tensorflow.keras.models import load_model # type: ignore
from tensorflow.keras.utils import to_categorical # type: ignore
import matplotlib.pyplot as plt
import time
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay



try:
    model = load_model("colorblind_conversion_model")
except:
    model = load_model("colorblind_conversion_model.h5")


label_map = {"normal": 0, "protanopia": 1, "deuteranopia": 2, "tritanopia": 3}
reverse_label_map = {v: k for k, v in label_map.items()}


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


def load_test_data():
    X_test, y_test = [], []

    for label, csv_file in csv_files.items():
        df = pd.read_csv(csv_file)
        for encoded_str in df["image_base64"]:
            img = decode_base64_image(encoded_str)
            if img is not None:
                X_test.append(img)
                y_test.append(label_map[label])

    X_test = np.array(X_test, dtype=np.float32) / 255.0
    y_test = np.array(y_test)
    y_test_cat = to_categorical(y_test, num_classes=4)
    return X_test, y_test, y_test_cat

X_test, y_test, y_test_cat = load_test_data()
print(f"Loaded {X_test.shape[0]} test images.")

if X_test.shape[0] == 0:
    print("Error: No test images found. Check your CSV files.")
    exit()


start_time = time.time()
test_loss, test_accuracy = model.evaluate(X_test, y_test_cat, verbose=1)
end_time = time.time()
latency = (end_time - start_time) / len(X_test)

print(f"\n Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"Average Latency per Image: {latency:.5f} seconds\n")


y_pred = np.argmax(model.predict(X_test), axis=1)


print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=label_map.keys()))


cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_map.keys())
disp.plot(cmap="Blues", xticks_rotation=20)
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()
