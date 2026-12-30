# Brain Tumor MRI Classification

A deep learning project for brain tumor classification using MobileNetV2, transfer learning, and TensorFlow.

Developed as a Machine Learning (AIEN302) group project at Cyprus International University, Fall 2026.

## Overview

The model classifies brain MRI images into four categories:

- Glioma
- Meningioma
- No tumor
- Pituitary tumor

Our objective was to build an efficient image classifier, evaluate its performance across all four classes, and investigate its limitations.

The final reported model achieved **92.06% test accuracy** and a **macro F1-score of 91.9%**.

## Technologies Used

- Python
- TensorFlow and Keras
- MobileNetV2
- NumPy
- Scikit-learn
- Matplotlib
- KaggleHub
- Google Colab

## Dataset

We used version 2 of the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) from Kaggle.

The original dataset contains 7,200 MRI images. After splitting the training data and removing 171 exact duplicates from the training and validation sets, the final distribution was:

| Split | Images |
| --- | ---: |
| Training | 4,375 |
| Validation | 1,054 |
| Testing | 1,600 |

### Data Preprocessing

- Stratified training and validation split
- SHA-256 hashing to detect exact duplicate files and reduce data leakage
- RGB conversion and resizing to 224 × 224 pixels
- Pixel normalization and rescaling
- Training-only data augmentation through rotation, zoom, translation and contrast adjustments

## Model Architecture

The model uses MobileNetV2 pretrained on ImageNet as its feature extraction backbone.

```
Input (224 × 224 × 3)
        ↓
Rescaling
        ↓
MobileNetV2 (ImageNet)
        ↓
Global Average Pooling
        ↓
Batch Normalization
        ↓
Dropout (0.35)
        ↓
Dense (128, ReLU)
        ↓
Dropout (0.175)
        ↓
Dense (4, Softmax)
```

**Total parameters:** 2,427,588

## Training Strategy

Training was performed in two stages:

| Configuration | Stage 1: Classifier | Stage 2: Fine-tuning |
| --- | --- | --- |
| Learning rate | 0.001 | 0.00003 |
| Maximum epochs | 15 | 30 |
| Backbone | Frozen | Top 65 layers selected |
| Batch size | 32 | 32 |
| Optimizer | Adam | Adam |

Batch normalization layers in the backbone remained frozen during fine-tuning, leaving 43 selected backbone layers trainable.

We used sparse categorical cross-entropy, early stopping, model checkpointing and learning rate reduction to control overfitting. Model selection was based on validation loss.

## Results

The initial baseline achieved 88.00% test accuracy. After further experimentation, the final reported model classified 1,473 out of 1,600 test images correctly.

| Metric | Final reported result |
| --- | ---: |
| Test accuracy | 92.06% |
| Macro precision | 92.3% |
| Macro recall | 92.1% |
| Macro F1-score | 91.9% |
| Macro ROC-AUC | 98.1% |
| Best validation loss | 0.145 |

### Class-Level Performance

| Class | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: |
| Glioma | 96.6% | 78.5% | 86.6% |
| Meningioma | 86.3% | 91.0% | 88.6% |
| No tumor | 93.2% | 99.8% | 96.4% |
| Pituitary | 93.2% | 99.0% | 96.0% |

Glioma was the most challenging class, with 86 of 400 images misclassified.

## Getting Started

Clone the repository:

```bash
git clone https://github.com/Ebz30/Brain-Tumor-MRI-Classification.git
cd Brain-Tumor-MRI-Classification
```

Open the project notebook in Google Colab or Jupyter Notebook. Enable GPU acceleration if available.

Install the required Python packages if necessary:

```bash
pip install tensorflow numpy scikit-learn matplotlib kagglehub
```

Run the notebook cells in order to download the dataset, preprocess the images, train the model, and evaluate its performance.

## Limitations and Future Work

- The duplicate detection method identifies exact file matches, not all visually similar images.
- Patient-level separation between data splits could not be verified.
- The same test dataset was used for multiple experiments, and performance varied between runs.
- The test set contains 16 repeated files.
- Future work includes improving glioma recall, testing multiple random seeds, applying Grad-CAM, and evaluating the model on independent datasets.

This project is intended for educational and research purposes only. It has not been clinically validated and must not be used for medical diagnosis.

## Contributors

- Ali Saleh
- Fadhl Alsharif
- [Frans Ebanza Ntikala](https://github.com/Ebz30)
- Moataz Elmalik

Developed collaboratively as part of our Machine Learning course at Cyprus International University.

## References

- [Brain Tumor MRI Dataset — Masoud Nickparvar](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
- [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381)
- [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)
- [Batch Normalization](https://arxiv.org/abs/1502.03167)

The dataset is credited to its original authors and is available under the CC BY 4.0 license.
