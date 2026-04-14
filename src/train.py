import os
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
)

# FIXED IMPORTS (IMPORTANT)
from src.preprocess import get_data_generators
from src.model import build_model, fine_tune_model


# FIXED PATHS (robust way)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data", "chest_xray")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "models", "pneumonia_model.h5")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

EPOCHS = 20
FINE_TUNE_EPOCHS = 10

os.makedirs(OUTPUTS_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)


def train():
    print("Loading data generators...")
    train_gen, val_gen, test_gen = get_data_generators(DATA_DIR)

    print(f"Training samples: {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")
    print(f"Test samples: {test_gen.samples}")
    print(f"Classes: {train_gen.class_indices}")

    print("\nBuilding model...")
    model = build_model()

    # Callbacks
    callbacks = [
        ModelCheckpoint(
            MODEL_SAVE_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        ),
        TensorBoard(log_dir=os.path.join(OUTPUTS_DIR, "logs"))
    ]

    print("\nPhase 1: Training classifier head...")
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks,
        class_weight={0: 1.0, 1: 1.5}
    )

    print("\nPhase 2: Fine-tuning top layers...")
    model = fine_tune_model(model)
    history_fine = model.fit(
        train_gen,
        epochs=FINE_TUNE_EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks
    )

    print("\nSaving final model...")
    model.save(MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")

    plot_training_history(history, history_fine)

    print("\nEvaluating on test set...")
    results = model.evaluate(test_gen)

    metrics = ['loss', 'accuracy']
    for name, val in zip(metrics, results[:2]):
        print(f"{name}: {val:.4f}")

    return model


def plot_training_history(history, history_fine=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Model Training History')

    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']

    if history_fine:
        acc += history_fine.history['accuracy']
        val_acc += history_fine.history['val_accuracy']
        loss += history_fine.history['loss']
        val_loss += history_fine.history['val_loss']

    epochs_range = range(len(acc))

    axes[0].plot(epochs_range, acc, label='Train Accuracy')
    axes[0].plot(epochs_range, val_acc, label='Val Accuracy')
    axes[0].legend()
    axes[0].set_title('Accuracy')

    axes[1].plot(epochs_range, loss, label='Train Loss')
    axes[1].plot(epochs_range, val_loss, label='Val Loss')
    axes[1].legend()
    axes[1].set_title('Loss')

    plt.tight_layout()

    save_path = os.path.join(OUTPUTS_DIR, 'training_history.png')
    plt.savefig(save_path)
    print(f"Saved plot to {save_path}")
    plt.show()


if __name__ == "__main__":
    train()