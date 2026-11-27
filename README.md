# AI in Cybersecurity Capstone: Deepfake Face Detection & Explainability

An end-to-end machine learning and deep learning cybersecurity capstone project focused on **detecting synthetic (deepfake) faces** and interpreting model decisions using **Explainable AI (XAI)**.

---

## 📌 Project Overview

With the rapid emergence of generative adversarial networks (GANs) and diffusion models, hyper-realistic synthetic faces pose critical threats in identity theft, fraud, social engineering, and misinformation. This capstone project explores:

1. **Feature Engineering & Classical ML**: Extracting handcrafted spatial, texture, and facial landmark features (HOG, LBP, MediaPipe) with dimensionality reduction (PCA) and ensemble/margin classifiers.
2. **Deep Learning Vision Models**: Transfer learning with modern convolutional neural networks (**ResNet-50** and **EfficientNet-B3**) fine-tuned for high-accuracy binary classification (Real vs. Synthetic/Fake).
3. **Model Interpretability (XAI)**: Leveraging **SHAP** and **LIME** to analyze feature importance and visually understand facial regions driving predictions.

---

## 📂 Repository Structure

```
Ai-in-cyber-capstone/
├── deepfake_ml.ipynb        # Classical ML pipeline (HOG, LBP, MediaPipe, PCA, Classifiers)
├── dl.ipynb                 # Deep Learning training & evaluation (ResNet-50, EfficientNet-B3)
├── shap_ml.ipynb            # SHAP interpretability on classical ML models
├── shap-lime-dl.ipynb       # SHAP and LIME visual explanations on Deep Learning models
└── README.md                # Project documentation
```

---

## 🔬 Notebooks Overview

### 1. `deepfake_ml.ipynb` &mdash; Classical Machine Learning Pipeline
- **Preprocessing & Feature Extraction**:
  - **MediaPipe**: Facial landmark coordinate mapping and alignment.
  - **HOG (Histogram of Oriented Gradients)**: Captures facial contour and edge distribution.
  - **LBP (Local Binary Patterns)**: Captures subtle skin micro-textures and artifact patterns.
- **Dimensionality Reduction**: Principal Component Analysis (PCA) to retain dominant variance.
- **Classifiers**: Evaluates models including Random Forest, SVM, and Gradient Boosting.

### 2. `dl.ipynb` &mdash; Deep Learning Vision Models
- **Backbones**:
  - **ResNet-50**: Residual network architecture for baseline deep feature extraction.
  - **EfficientNet-B3**: Compound-scaled CNN yielding optimal performance-to-parameter ratio.
- **Image Preprocessing**: Aspect-ratio preserving resize with letterbox padding (`256×256`).
- **Optimization**: Binary cross-entropy loss, learning rate scheduling, and calibrated decision thresholds ($\tau = 0.59$).

### 3. `shap_ml.ipynb` &mdash; Explainability for Classical ML
- **SHAP (SHapley Additive exPlanations)**: Computes game-theoretic attribution scores for extracted features (HOG, LBP, landmarks) to identify which facial cues trigger fake classifications.

### 4. `shap-lime-dl.ipynb` &mdash; Explainability for Deep Learning
- **SHAP & LIME**: Generates superpixel segment masks and gradient attribution maps highlighting specific regions (eyes, hair borders, blending boundaries) that drive predictions on convolutional networks.

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+ (recommended 3.11 or 3.12)
- JupyterLab / Jupyter Notebook or Google Colab

### Running the Notebooks
You can launch Jupyter Notebook in the project directory:
```bash
jupyter notebook
```
or upload the `.ipynb` files directly to Google Colab / Kaggle.

---

## 🛠️ Tech Stack

- **Machine Learning & CV**: Scikit-Learn, OpenCV, Scikit-Image, MediaPipe, NumPy, Pandas
- **Deep Learning**: TensorFlow, Keras
- **Explainability (XAI)**: SHAP, LIME
- **Data Visualization**: Matplotlib, Seaborn
