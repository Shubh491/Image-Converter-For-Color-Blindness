# 🎨 Color Blindness Detection & Vision Simulation System

A Deep Learning-based computer vision system that detects color vision deficiency and simulates how an image appears to people with different types of color blindness.

This project uses a **Convolutional Neural Network (CNN)** trained on image datasets representing multiple color vision types.

---

# 📌 Features

* Detects color vision category from image input
* Supports 4 classes:

  * Normal Vision
  * Protanopia
  * Deuteranopia
  * Tritanopia
* Simulates colorblind vision transformations
* Evaluates model performance with:

  * Accuracy
  * Classification Report
  * Confusion Matrix
* GUI-based image selection using Tkinter

---

# 🛠 Tech Stack

* Python
* TensorFlow / Keras
* OpenCV
* NumPy
* Pandas
* Matplotlib
* Scikit-Learn
* Tkinter

---

# 📂 Project Structure

```bash id="rkqdr7"
ColorBlindness-Detection-System/
│
├── Model_Trainer.py
├── Accuracy_Checker.py
├── Model_Executer.py
│
├── normal.csv
├── protonopia.csv
├── deuteranopia.csv
├── tritanopia.csv
│
├── colorblind_conversion_model/
│
├── requirements.txt
└── README.md
```

---

# 🧠 Problem Statement

Color blindness affects millions of people worldwide.

The most common types are:

* Protanopia (Red deficiency)
* Deuteranopia (Green deficiency)
* Tritanopia (Blue deficiency)

This project aims to:

* Detect color blindness type using deep learning
* Simulate how colorblind people perceive images

---

# 📊 Dataset

The dataset consists of CSV files containing base64 encoded images.

Files:

* normal.csv
* protonopia.csv
* deuteranopia.csv
* tritanopia.csv

Example CSV format:

```csv id="c8m2av"
image_base64
iVBORw0KGgoAAAANSUhEUgAA...
```

Each row contains one encoded image.

---

# ⚙️ Installation

Clone repository:

```bash id="hckxts"
git clone <repository-url>
cd ColorBlindness-Detection-System
```

Install dependencies:

```bash id="h4d8cx"
pip install -r requirements.txt
```

Or install manually:

```bash id="vgjj9g"
pip install tensorflow opencv-python numpy pandas matplotlib scikit-learn
```

---

# 🚀 Workflow

---

# 1. Train Model

Run:

```bash id="v9j8xq"
python Model_Trainer.py
```

This script:

* Loads CSV datasets
* Decodes base64 images
* Resizes images to 64×64
* Normalizes pixel values
* Augments training data
* Trains CNN model
* Saves trained model

---

# CNN Architecture

Model contains:

* Conv2D Layers
* Batch Normalization
* MaxPooling
* GlobalAveragePooling
* Dense Layers
* Dropout
* Softmax Output

Architecture flow:

```text id="s4qy1r"
Input → Conv → Pool → Conv → Pool → Conv → Pool → Dense → Softmax
```

Output classes:

* Normal
* Protanopia
* Deuteranopia
* Tritanopia

---

# 2. Evaluate Model

Run:

```bash id="dg3l7j"
python Accuracy_Checker.py
```

Metrics generated:

* Test Accuracy
* Prediction Latency
* Classification Report
* Confusion Matrix

Example Output:

```text id="r5ku4n"
Test Accuracy: 96.42%
Average Latency: 0.002 sec
```

---

# 3. Execute / Test on New Image

Run:

```bash id="vkk9gq"
python Model_Executer.py
```

Process:

* Select image from GUI
* Model predicts vision type
* Apply transformation matrix
* Generate transformed image
* Display output

---

# Supported Transformations

### Protanopia

Red color deficiency simulation

### Deuteranopia

Green color deficiency simulation

### Tritanopia

Blue color deficiency simulation

---

# Example Workflow

1. Open image
2. Select target vision type
3. View transformed output

Example:

```bash id="fd52fa"
Enter target type:
protanopia
```

Output:

* Original image displayed
* Converted image displayed
* Image saved automatically

---

# Model Training Details

### Image Size

```text id="8sk8ak"
64 x 64 x 3
```

### Batch Size

```text id="vcfh4h"
64
```

### Epochs

```text id="w0l95s"
50
```

### Optimizer

```text id="9d4p5o"
Adam
```

### Learning Rate

```text id="b7e2rh"
0.001
```

---

# Performance Metrics

Evaluation includes:

* Accuracy Score
* Confusion Matrix
* Precision
* Recall
* F1 Score
* Latency per image

---

# Applications

This system can be used in:

* Healthcare tools
* Accessibility software
* Colorblind assistance apps
* UX/UI accessibility testing
* Educational tools

---

# Future Improvements

Potential upgrades:

* Real-time webcam detection
* Mobile application
* Web deployment using Flask
* Better CNN architectures (ResNet / EfficientNet)
* Larger datasets
* Grad-CAM visualization
* Multi-label classification

---

# Requirements.txt

```txt id="o8l3wu"
tensorflow
opencv-python
numpy
pandas
matplotlib
scikit-learn
```

---

# 👨‍💻 Author

Developed as a Deep Learning + Computer Vision project focused on:

* CNN Architecture
* Image Classification
* Accessibility Technology
* AI-based Healthcare Solutions
