# BGMI Weapon Classifier

An AI-powered image classification project that identifies weapons from Battlegrounds Mobile India (BGMI) gameplay images using deep learning.

The project uses an EfficientNetB0-based convolutional neural network trained to recognize **66 different weapon classes**.

## Project Overview

The objective of this project is to build a computer vision model capable of identifying BGMI weapons from images.

The project explores image preprocessing, transfer learning, model experimentation, performance evaluation and Top-K predictions.

## Model Performance

The selected model is Experiment 10, an EfficientNetB0-based architecture.

| Evaluation Metric | Result |
|---|---:|
| Top-1 Accuracy | 54.17% |
| Top-3 Accuracy | 65.28% |
| Top-5 Accuracy | 76.39% |
| Macro Precision | 50.25% |
| Macro Recall | 56.82% |
| Macro F1-Score | 51.97% |

**Important:** These results are from the project's validation evaluation. The validation dataset is relatively small, so the reported performance should be treated as an experimental benchmark rather than a guarantee of real-world accuracy.

## Technology Stack

- Python
- TensorFlow / Keras
- EfficientNetB0
- NumPy
- Pandas
- OpenCV
- Pillow
- Scikit-learn
- Matplotlib
- Streamlit

## Project Structure

```text
BGMI-Weapon-Classifier/
│
├── screenshots/
│   └── i2.jpg
│
├── models/
│   └── bgmi_efficientnetb0_dense512_90split_augmented.keras
│
├── src/
│   ├── class_names.py
│   ├── category_names.py
│   ├── preprocessing.py
│   ├── predict.py
│   ├── train.py
│   ├── evaluate.py
│   └── evaluate_test_images.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/KrishPatel7777/BGMI-Weapon-Classifier.git
cd BGMI-Weapon-Classifier
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### Dataset

The original training dataset is not included in this repository.

The trained model is provided in the `models/` directory, so users can run the Streamlit application without downloading the training dataset.


## Running the Application

Launch the Streamlit application:

```bash
streamlit run app.py
```

Upload a BGMI weapon image to view the model's predictions.

## Supported Weapon Classes

The classifier supports 66 weapon classes, including:

- Assault Rifles
- Designated Marksman Rifles
- Sniper Rifles
- Light Machine Guns
- Submachine Guns
- Shotguns
- Pistols
- Melee Weapons
- Throwables and Special Weapons

The complete class names are maintained in `src/class_names.py`.


## Application Preview

![BGMI Weapon Classifier](screenshots/i2.jpg)


## Model Limitations

Although the model can identify several weapon classes, it has limitations:

- Limited training data for certain weapon classes.
- Visual similarities between different weapons.
- Class imbalance within the dataset.
- Performance may vary depending on image quality, lighting, orientation and background.
- Top-1 accuracy is not sufficient for reliable real-world automatic classification.

This project is an experimental machine learning application and is not intended for safety-critical use.

## Learning Outcomes

Through this project, I explored:

- Image classification using deep learning.
- Transfer learning with EfficientNetB0.
- Image preprocessing and augmentation.
- Training and comparing multiple model experiments.
- Evaluating models using precision, recall and F1-score.
- Top-K prediction analysis.
- Dataset quality and class imbalance challenges.
- Building an interactive machine learning application.

## Future Improvements

- Expand and improve the training dataset.
- Improve performance on visually similar weapon classes.
- Evaluate the model on a larger and more representative test dataset.
- Improve prediction reliability under different gameplay conditions.

## Author

**Krish Patel**

IMScIT Student | AI & Machine Learning Enthusiast

---

*This project was developed as a practical exploration of deep learning and computer vision using BGMI weapon images.*