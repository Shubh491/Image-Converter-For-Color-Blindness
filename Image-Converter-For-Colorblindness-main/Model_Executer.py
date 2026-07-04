import cv2
import numpy as np
import tensorflow as tf
import tkinter as tk
from tkinter import filedialog
import time
import os   


model_path = "colorblind_conversion_model"
if os.path.exists(model_path):
    model = tf.keras.models.load_model(model_path)
    print("Model loaded successfully from directory.")
else:
    print("Error: Model directory not found!")
    exit()


TRANSFORMATION_MATRICES = {
    "protanopia": np.array([[0.56667, 0.43333, 0],
                            [0.55833, 0.44167, 0],
                            [0, 0.24167, 0.75833]]),
    "deuteranopia": np.array([[0.625, 0.375, 0],
                               [0.7, 0.3, 0],
                               [0, 0.3, 0.7]]),
    "tritanopia": np.array([[0.95, 0.05, 0],
                             [0, 0.43333, 0.56667],
                             [0, 0.475, 0.525]])
}

def apply_colorblind_transformation(image, transformation_type):
    """Applies color transformation for Protanopia, Deuteranopia, or Tritanopia."""
    matrix = TRANSFORMATION_MATRICES.get(transformation_type)
    if matrix is None:
        return image  

    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    transformed_img = np.dot(img_rgb, matrix.T)
    transformed_img = np.clip(transformed_img, 0, 255).astype(np.uint8)
    
    return cv2.cvtColor(transformed_img, cv2.COLOR_RGB2BGR)

def preprocess_image(image_path):
    """Loads an image, resizes, and normalizes it for model prediction."""
    img = cv2.imread(image_path)
    img_resized = cv2.resize(img, (64, 64)) / 255.0  
    img_resized = np.expand_dims(img_resized, axis=0)  
    return img, img_resized

def convert_image(image_path, target_type):
    """Predicts colorblindness and applies transformation."""
    original_img, img_resized = preprocess_image(image_path)

   
    prediction = model.predict(img_resized)
    labels = ["Normal", "Protanopia", "Deuteranopia", "Tritanopia"]
    predicted_label = labels[np.argmax(prediction)]
    
    print(f"Model predicts: {predicted_label}")

    
    transformed_img = apply_colorblind_transformation(original_img, target_type)

    
    timestamp = int(time.time())
    output_filename = f"converted_{target_type}_{timestamp}.png"
    cv2.imwrite(output_filename, transformed_img)
    print(f"Converted image saved as {output_filename}")
    
    
    cv2.imshow("Original Image", original_img)
    cv2.imshow(f"Colorblind Simulation ({target_type})", transformed_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


root = tk.Tk()
root.withdraw()
image_path = filedialog.askopenfilename(title="Select an Image", filetypes=[("Image Files", "*.png;*.jpg;*.jpeg")])

if not image_path:
    print("No image selected!")
else:
    target_type = input("Enter the target type (protanopia, deuteranopia, tritanopia): ").lower()
    if target_type in ["protanopia", "deuteranopia", "tritanopia"]:
        convert_image(image_path, target_type)
    else:
        print("Invalid choice! Please enter protanopia, deuteranopia, or tritanopia.")
