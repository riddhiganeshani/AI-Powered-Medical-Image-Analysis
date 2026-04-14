import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam

IMG_SIZE = 224

def build_model():
    """
    Build pneumonia detection model using MobileNetV2 transfer learning.
    MobileNetV2 is pre-trained on ImageNet — we freeze its weights and
    add our own classifier on top.
    """
    
    # Load MobileNetV2 without top classification layer
    base_model = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,          # Remove ImageNet classifier
        weights='imagenet'          # Use pre-trained weights
    )
    
    # Freeze base model layers (don't train them)
    base_model.trainable = False
    
    # Build complete model
    model = models.Sequential([
        base_model,
        
        # Pool spatial features to single vector
        layers.GlobalAveragePooling2D(),
        
        # Dense layer with batch normalization
        layers.BatchNormalization(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),         # Prevent overfitting
        
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        
        # Binary output: 0 = Normal, 1 = Pneumonia
        layers.Dense(1, activation='sigmoid')
    ])
    
    # Compile with binary cross-entropy (binary classification)
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy', 
                 tf.keras.metrics.AUC(name='auc'),
                 tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall')]
    )
    
    model.summary()
    return model


def fine_tune_model(model, fine_tune_at=100):
    """
    Fine-tune: unfreeze top layers of base model for better accuracy.
    Call this after initial training converges.
    """
    base_model = model.layers[0]
    base_model.trainable = True
    
    # Freeze all layers before fine_tune_at
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
    
    # Recompile with lower learning rate
    model.compile(
        optimizer=Adam(learning_rate=1e-5),
        loss='binary_crossentropy',
        metrics=['accuracy', 'auc', 'precision', 'recall']
    )
    return model