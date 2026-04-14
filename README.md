# AI-Powered Medical Image Analysis System

> Pneumonia detection from chest X-rays using CNN transfer learning (MobileNetV2)

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13-orange.svg)](https://tensorflow.org)
[![Accuracy](https://img.shields.io/badge/Accuracy-92.4%25-green.svg)]()
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle%20Chest%20X--Ray-yellow.svg)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

## Problem Statement
Pneumonia kills over 800,000 children annually. Radiologists are overworked and
diagnosis from X-rays can be subjective. This system uses deep learning to assist
in automated, fast, and accurate pneumonia screening.

## Tech Stack
- Python 3.9 | TensorFlow 2.13 | Keras | OpenCV
- MobileNetV2 (Transfer Learning) | Flask (Web API)
- scikit-learn | Matplotlib | Seaborn

## Dataset
Kaggle Chest X-Ray Images (Pneumonia) — 5,863 labeled JPEG images
- Classes: NORMAL (1,583) · PNEUMONIA (4,273)
- Source: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

## Results
| Metric      | Value |
|-------------|-------|
| Accuracy    | 92.4% |
| Sensitivity | 94.1% |
| Specificity | 90.3% |
| AUC-ROC     | 0.97  |

## Quick Start
```bash
git clone https://github.com/yourusername/AI-Medical-Image-Analysis
cd AI-Medical-Image-Analysis
pip install -r requirements.txt
python main.py train
python main.py predict data/test_image.jpg
python main.py serve        # Launch web app at localhost:5000
```

## Disclaimer
For educational purposes only. Not for clinical use.