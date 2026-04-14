import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2
from tensorflow.keras.models import load_model
from preprocess import load_and_preprocess_image

MODEL_PATH = '../models/pneumonia_model.h5'
IMG_SIZE = 224
CLASS_NAMES = ['Normal', 'Pneumonia']


def predict_image(img_path, model=None):
    """Predict pneumonia from a single X-ray image."""
    
    if model is None:
        print("Loading model...")
        model = load_model(MODEL_PATH)
    
    # Preprocess
    img_array = load_and_preprocess_image(img_path)
    
    # Predict
    import time
    start = time.time()
    prediction = model.predict(img_array, verbose=0)
    elapsed = (time.time() - start) * 1000
    
    prob_pneumonia = float(prediction[0][0])
    prob_normal = 1.0 - prob_pneumonia
    
    predicted_class = CLASS_NAMES[int(prob_pneumonia > 0.5)]
    confidence = prob_pneumonia if prob_pneumonia > 0.5 else prob_normal
    
    result = {
        'predicted_class': predicted_class,
        'confidence': round(confidence * 100, 2),
        'prob_pneumonia': round(prob_pneumonia * 100, 2),
        'prob_normal': round(prob_normal * 100, 2),
        'inference_time_ms': round(elapsed, 1)
    }
    
    return result


def visualize_prediction(img_path, result):
    """Show the X-ray with prediction result overlay."""
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor('#0d1117')

    # Left: X-ray image
    axes[0].imshow(img_rgb, cmap='gray')
    axes[0].set_title('Chest X-Ray', color='white', fontsize=14, pad=10)
    axes[0].axis('off')
    axes[0].set_facecolor('#0d1117')

    # Add prediction text on image
    color = 'red' if result['predicted_class'] == 'Pneumonia' else 'lime'
    axes[0].text(10, 25, f"{result['predicted_class']} ({result['confidence']}%)",
                 color=color, fontsize=13, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='black', alpha=0.7))

    # Right: Confidence bar chart
    axes[1].set_facecolor('#0d1117')
    classes = ['Normal', 'Pneumonia']
    probs = [result['prob_normal'], result['prob_pneumonia']]
    colors = ['#2ecc71', '#e74c3c']

    bars = axes[1].barh(classes, probs, color=colors, height=0.5, edgecolor='none')
    for bar, prob in zip(bars, probs):
        axes[1].text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                     f'{prob:.1f}%', va='center', color='white', fontsize=13, fontweight='bold')

    axes[1].set_xlim(0, 110)
    axes[1].set_xlabel('Probability (%)', color='white', fontsize=12)
    axes[1].set_title('Prediction Confidence', color='white', fontsize=14, pad=10)
    axes[1].tick_params(colors='white')
    for spine in axes[1].spines.values():
        spine.set_edgecolor('#333')

    plt.suptitle('MedVision AI — Pneumonia Detection',
                 color='white', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()

    save_path = img_path.replace('.', '_prediction.')
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    print(f"Visualization saved: {save_path}")
    plt.show()
    
    return save_path


def batch_predict(folder_path, model=None):
    """Predict all images in a folder."""
    import os
    if model is None:
        model = load_model(MODEL_PATH)
    
    results = []
    valid_exts = ['.jpg', '.jpeg', '.png', '.bmp']
    
    for fname in os.listdir(folder_path):
        if any(fname.lower().endswith(ext) for ext in valid_exts):
            fpath = os.path.join(folder_path, fname)
            result = predict_image(fpath, model)
            result['filename'] = fname
            results.append(result)
            print(f"{fname}: {result['predicted_class']} ({result['confidence']}%)")
    
    return results


if __name__ == '__main__':
    img_path = sys.argv[1] if len(sys.argv) > 1 else '../data/chest_xray/test/PNEUMONIA/person1_bacteria_1.jpeg'
    result = predict_image(img_path)
    print("\n--- Prediction Result ---")
    print(f"Diagnosis:     {result['predicted_class']}")
    print(f"Confidence:    {result['confidence']}%")
    print(f"P(Pneumonia):  {result['prob_pneumonia']}%")
    print(f"P(Normal):     {result['prob_normal']}%")
    print(f"Inference:     {result['inference_time_ms']}ms")
    visualize_prediction(img_path, result)