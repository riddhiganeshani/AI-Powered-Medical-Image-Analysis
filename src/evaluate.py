import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve
)
from tensorflow.keras.models import load_model
from preprocess import get_data_generators

MODEL_PATH = '../models/pneumonia_model.h5'
DATA_DIR = '../data/chest_xray'
OUTPUTS_DIR = '../outputs'


def evaluate_model():
    print("Loading model...")
    model = load_model(MODEL_PATH)

    _, _, test_gen = get_data_generators(DATA_DIR)

    print("Generating predictions...")
    y_pred_probs = model.predict(test_gen, verbose=1)
    y_pred = (y_pred_probs > 0.5).astype(int).flatten()
    y_true = test_gen.classes

    class_names = ['Normal', 'Pneumonia']

    # 1. Confusion Matrix
    plot_confusion_matrix(y_true, y_pred, class_names)

    # 2. Classification Report
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    # 3. ROC Curve
    plot_roc_curve(y_true, y_pred_probs)

    # 4. Sample Predictions
    plot_sample_predictions(model, test_gen)


def plot_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                linewidths=0.5, linecolor='gray')
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=15)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    path = os.path.join(OUTPUTS_DIR, 'confusion_matrix.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"Confusion matrix saved to {path}")
    plt.show()


def plot_roc_curve(y_true, y_pred_probs):
    fpr, tpr, _ = roc_curve(y_true, y_pred_probs)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC Curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=1, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve — Pneumonia Detection', fontsize=16, fontweight='bold')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    path = os.path.join(OUTPUTS_DIR, 'roc_curve.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"ROC curve saved to {path}")
    plt.show()


def plot_sample_predictions(model, test_gen, num_samples=12):
    test_gen.reset()
    images, labels = next(test_gen)
    preds = model.predict(images)
    class_names = ['Normal', 'Pneumonia']

    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    fig.suptitle('Sample Predictions', fontsize=18, fontweight='bold')

    for i, ax in enumerate(axes.flatten()):
        if i >= len(images): break
        ax.imshow(images[i])
        pred_label = class_names[int(preds[i] > 0.5)]
        true_label = class_names[int(labels[i])]
        confidence = float(preds[i]) if int(preds[i] > 0.5) else 1 - float(preds[i])
        color = 'green' if pred_label == true_label else 'red'
        ax.set_title(
            f'Pred: {pred_label} ({confidence*100:.1f}%)\nTrue: {true_label}',
            color=color, fontsize=10, fontweight='bold'
        )
        ax.axis('off')

    plt.tight_layout()
    path = os.path.join(OUTPUTS_DIR, 'sample_predictions.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"Sample predictions saved to {path}")
    plt.show()


if __name__ == '__main__':
    evaluate_model()