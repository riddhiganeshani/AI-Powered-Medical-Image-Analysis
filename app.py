import os
import io
import base64
import numpy as np
import cv2
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from PIL import Image

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10MB limit

MODEL_PATH = 'models/pneumonia_model.h5'
IMG_SIZE = 224
model = None

def load_model_once():
    global model
    if model is None:
        if os.path.exists(MODEL_PATH):
            model = load_model(MODEL_PATH)
            print("Model loaded successfully.")
        else:
            print("WARNING: Model not found. Run src/train.py first.")
    return model


def preprocess_for_prediction(img_bytes):
    img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(img_array, axis=0)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    model = load_model_once()
    if model is None:
        return jsonify({'error': 'Model not loaded. Train the model first.'}), 500
    
    img_bytes = file.read()
    img_array = preprocess_for_prediction(img_bytes)
    
    import time
    start = time.time()
    prediction = model.predict(img_array, verbose=0)
    elapsed_ms = round((time.time() - start) * 1000, 1)
    
    prob_pneumonia = float(prediction[0][0])
    prob_normal = 1.0 - prob_pneumonia
    predicted_class = 'Pneumonia' if prob_pneumonia > 0.5 else 'Normal'
    confidence = max(prob_pneumonia, prob_normal)
    
    return jsonify({
        'predicted_class': predicted_class,
        'confidence': round(confidence * 100, 2),
        'prob_pneumonia': round(prob_pneumonia * 100, 2),
        'prob_normal': round(prob_normal * 100, 2),
        'inference_time_ms': elapsed_ms,
        'is_pneumonia': predicted_class == 'Pneumonia'
    })


@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'model_loaded': model is not None})


if __name__ == '__main__':
    load_model_once()
    app.run(debug=True, host='0.0.0.0', port=5000)