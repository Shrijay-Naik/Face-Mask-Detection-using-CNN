# 😷 Face Mask Detection Using CNN

A deep learning project that uses a **Convolutional Neural Network (CNN)** to classify images based on whether a person is wearing a face mask.

This project demonstrates an end-to-end image classification workflow using TensorFlow and Keras. It includes dataset preparation, image preprocessing, CNN model construction, model training, evaluation, visualization, and prediction on new images.

> ⚠️ **Note:** This README does not include a fixed accuracy value because the actual evaluation result was not available from the notebook content. Add the accuracy only after running the notebook and recording the result.

---

## 📌 Overview

The system performs the following tasks:

- Downloads and extracts an image dataset.
- Organizes images into two classes.
- Preprocesses and resizes images.
- Converts images into numerical arrays.
- Assigns labels to images.
- Splits the dataset into training and testing sets.
- Normalizes pixel values.
- Builds and trains a Convolutional Neural Network.
- Evaluates the trained model.
- Visualizes training and validation performance.
- Predicts the class of a new input image.

---

## 🎯 Objective

The objective of this project is to develop a CNN-based image classification model capable of identifying whether a person is:

- **With Mask**
- **Without Mask**

This project serves as a beginner-friendly introduction to computer vision and deep learning using TensorFlow and Keras.

---

## 🧠 Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | TensorFlow, Keras |
| Data Processing | NumPy |
| Image Processing | OpenCV, Pillow |
| Visualization | Matplotlib |
| Machine Learning | Scikit-learn |
| Dataset Access | Kaggle Dataset API |
| Development Environment | Google Colab, Jupyter Notebook |

---

## 📂 Dataset

The project uses a publicly available face-mask image dataset containing images from two categories:

```text
With Mask
Without Mask
```

### Class Labels

| Label | Category |
|---:|---|
| `0` | With Mask |
| `1` | Without Mask |

> The exact label mapping may depend on the directory order or label-generation logic used in the notebook. Verify the mapping before using the model in another application.

---

## 🔄 Project Workflow

```text
Dataset
   │
   ▼
Data Collection
   │
   ▼
Image Preprocessing
   │
   ▼
Image Resizing
   │
   ▼
RGB Conversion
   │
   ▼
NumPy Conversion
   │
   ▼
Label Assignment
   │
   ▼
Train-Test Split
   │
   ▼
Pixel Normalization
   │
   ▼
CNN Model
   │
   ▼
Model Training
   │
   ▼
Model Evaluation
   │
   ▼
Prediction on New Images
```

---

## 🛠️ Data Preprocessing

The images go through the following preprocessing steps:

1. Images are loaded from their respective class directories.
2. Images are resized to a fixed dimension.
3. Images are converted to RGB format.
4. Images are converted into NumPy arrays.
5. Labels are assigned to the corresponding classes.
6. The dataset is divided into training and testing subsets.
7. Pixel values are normalized to improve model training.
8. Images are reshaped into the format expected by the CNN.

### Pixel Normalization

Pixel values are generally scaled from `0–255` to `0–1`:

```python
X_train = X_train / 255.0
X_test = X_test / 255.0
```

---

## 🏗️ CNN Architecture

The model is implemented using TensorFlow and Keras.

```text
Input Image
     │
     ▼
Convolutional Layer
     │
     ▼
Max Pooling Layer
     │
     ▼
Convolutional Layer
     │
     ▼
Max Pooling Layer
     │
     ▼
Flatten Layer
     │
     ▼
Dense Layer
     │
     ▼
Dropout Layer
     │
     ▼
Dense Layer
     │
     ▼
Dropout Layer
     │
     ▼
Output Layer
     │
     ▼
With Mask or Without Mask
```

### Main Components

- **Convolutional layers:** Extract visual features from the input images.
- **Max pooling layers:** Reduce spatial dimensions while preserving important features.
- **Flatten layer:** Converts feature maps into a one-dimensional vector.
- **Dense layers:** Learn higher-level patterns for classification.
- **Dropout layers:** Help reduce overfitting during training.
- **Output layer:** Produces predictions for the two classes.

---

## ⚙️ Model Training

The Neural Network is compiled using:

| Parameter | Configuration |
|---|---|
| Optimizer | Adam |
| Loss Function | Sparse Categorical Crossentropy |
| Evaluation Metric | Accuracy |
| Task Type | Binary Classification |

The model is trained using the training dataset with a validation split to monitor performance during training.

Example training configuration:

```python
model.fit(
    X_train,
    Y_train,
    validation_split=0.1,
    epochs=10
)
```

The number of epochs and validation split may be adjusted according to the notebook configuration and available computational resources.

---

## 📊 Model Evaluation

The trained model is evaluated on the test dataset.

The project evaluates the model using:

- Test loss.
- Test accuracy.
- Training loss.
- Validation loss.
- Training accuracy.
- Validation accuracy.

### Evaluation Example

```python
test_loss, test_accuracy = model.evaluate(
    X_test,
    Y_test
)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)
```

### Training Visualization

Training and validation curves can be plotted to observe the learning behavior of the model.

```python
import matplotlib.pyplot as plt

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()
plt.show()
```

```python
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.show()
```

> **Important:** Do not add a fixed accuracy value to this README unless the model has been run and the actual result has been recorded.

---

## 🔍 Prediction

After training, the model can classify a new image as either With Mask or Without Mask.

### Prediction Pipeline

```text
Input Image
     │
     ▼
Resize Image
     │
     ▼
Convert to RGB
     │
     ▼
Normalize Pixel Values
     │
     ▼
Reshape Image
     │
     ▼
CNN Prediction
     │
     ▼
Class Selection
     │
     ▼
Final Prediction
```

### Example Prediction Logic

```python
input_prediction = model.predict(image_reshaped)

input_pred_label = np.argmax(input_prediction)

if input_pred_label == 0:
    print("The person in the image is wearing a mask")
else:
    print("The person in the image is not wearing a mask")
```

### Example Outputs

```text
The person in the image is wearing a mask
```

or:

```text
The person in the image is not wearing a mask
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_REPOSITORY_NAME>
```

### 2. Install Dependencies

```bash
pip install numpy matplotlib opencv-python pillow scikit-learn tensorflow
```

If Kaggle API access is required:

```bash
pip install kaggle
```

### 3. Configure the Dataset

Download or configure the dataset according to the instructions provided in the notebook.

If using the Kaggle API, ensure that the required Kaggle authentication file is configured correctly.

> Do not commit your `kaggle.json` file to a public repository.

### 4. Run the Notebook

Open the notebook using:

```bash
jupyter notebook
```

You can also upload the notebook to Google Colab.

Run the cells sequentially.

---

## 🖼️ Making a Prediction

After training the model, provide the path of an image when prompted:

```text
Path of the image to be predicted:
```

The model will process the image and return the predicted class.

Example:

```text
Path of the image to be predicted: images/sample.jpg
```

---

## 📁 Suggested Repository Structure

```text
Face-Mask-Detection/
│
├── Face Mask Detection using CNN.ipynb
├── README.md
├── requirements.txt
│
├── data/
│   ├── with_mask/
│   └── without_mask/
│
└── images/
    └── sample images
```

The dataset does not need to be committed to GitHub if it is large. It is generally better to provide instructions for downloading it.

---

## 📦 Requirements

A `requirements.txt` file can contain:

```text
numpy
matplotlib
opencv-python
Pillow
scikit-learn
tensorflow
kaggle
```

Install the requirements using:

```bash
pip install -r requirements.txt
```

---

## ⚠️ Limitations

This project is intended primarily for educational and demonstration purposes.

Potential limitations include:

- Performance depends heavily on dataset quality and diversity.
- Real-world images may differ significantly from training images.
- Lighting conditions can affect predictions.
- Camera angle can affect predictions.
- Face occlusion may reduce accuracy.
- Low-resolution images may be difficult to classify.
- The model is designed for a binary classification task.
- The model may not detect multiple people in a single image.
- The model should not be treated as a production-grade safety or compliance system without further validation.
- The model's prediction may not be reliable for unusual masks, incorrectly worn masks, or partially visible faces.

---

## 🔮 Future Improvements

Possible improvements include:

- Adding data augmentation.
- Using larger and more diverse datasets.
- Applying Transfer Learning with pretrained CNN architectures.
- Performing hyperparameter tuning.
- Implementing early stopping.
- Adding learning-rate scheduling.
- Generating a confusion matrix.
- Adding a classification report.
- Evaluating precision, recall, and F1-score.
- Implementing real-time detection using a webcam.
- Detecting multiple people in a single frame.
- Developing an object detection system.
- Deploying the model as a web application.
- Deploying the model as a mobile application.
- Adding support for improperly worn masks.
- Integrating face detection before mask classification.
- Optimizing the model for edge devices.

---

## 📚 Learning Outcomes

Through this project, you can learn:

- Fundamentals of image classification.
- Convolutional Neural Network architecture.
- Image preprocessing.
- Image resizing and RGB conversion.
- Dataset labeling.
- Train-test splitting.
- Pixel normalization.
- Feature extraction using convolutional layers.
- Model training with TensorFlow and Keras.
- Model evaluation.
- Training and validation visualization.
- Making predictions on unseen images.
- Basic computer vision workflow.
- Preparing a deep learning project for GitHub.

---

## 👨‍💻 Author

```text
Your Name
```

- GitHub: [Your GitHub Profile](<YOUR_GITHUB_PROFILE>)
- LinkedIn: [Your LinkedIn Profile](<YOUR_LINKEDIN_PROFILE>)

---

## 📄 License

This project is intended for educational purposes.

If you plan to distribute or modify the project, add an appropriate open-source license such as the MIT License after verifying that the dataset's license permits your intended use.

---

## ⭐ Acknowledgements

- [TensorFlow](https://www.tensorflow.org/)
- [Keras](https://keras.io/)
- [Kaggle](https://www.kaggle.com/)
- [NumPy](https://numpy.org/)
- [OpenCV](https://opencv.org/)
- [Matplotlib](https://matplotlib.org/)
- [Scikit-learn](https://scikit-learn.org/)
- [Pillow](https://python-pillow.org/)

---

⭐ If you found this project useful, consider giving the repository a star!
