import os
import tensorflow as tf
import matplotlib.pyplot as plt
from src.config import *
from src.data_loader import get_data_loaders, calculate_class_weights
from src.model import build_cnn_model


os.makedirs(PLOT_PATH, exist_ok=True)
os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)

def train():
    # 1. Load Data
    train_ds, val_ds, test_ds = get_data_loaders(TRAIN_DIR, TEST_DIR, VAL_DIR)
    
    # 2. Calculate Class Weights
    class_weights = calculate_class_weights(TRAIN_DIR)
    
    # 3. Building Model
    model = build_cnn_model(input_shape=IMG_SIZE + (3,))
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall')]
    )

    # 4. Callbacks
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(MODEL_SAVE_PATH, save_best_only=True, monitor='val_loss'),
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6)
    ]

    # 5. Training
    print("Training Started...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        class_weight=class_weights
    )

    # 6. Saving and Visualization
    print("Saving Graphs...")
    plt.figure(figsize=(10, 5))
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Training Process')
    plt.legend()
    plt.savefig(os.path.join(PLOT_PATH, 'training_history.png'))
    print(f"✅ Model saved: {MODEL_SAVE_PATH}")

    # 7. Testing
    print("Testing...")
    model.evaluate(test_ds)

if __name__ == "__main__":
    train()