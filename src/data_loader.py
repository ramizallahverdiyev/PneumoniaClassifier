# src/data_loader.py
import tensorflow as tf
import os
import numpy as np
from src.config import IMG_SIZE, BATCH_SIZE

def get_data_loaders(train_dir, test_dir, val_dir):
    VALIDATION_SPLIT = 0.2
    
    
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='binary',
        shuffle=True,
        validation_split=VALIDATION_SPLIT,
        subset='training'
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='binary',
        shuffle=True,
        validation_split=VALIDATION_SPLIT,
        subset='validation'
    )
    
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='binary',
        shuffle=False
    )
    
    
    print(f"New Training Set Size: {tf.data.experimental.cardinality(train_ds).numpy()}")
    print(f"New Validation Set Size: {tf.data.experimental.cardinality(val_ds).numpy()}")


    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, test_ds

def calculate_class_weights(train_dir):
    normal_path = os.path.join(train_dir, 'NORMAL')
    pneumonia_path = os.path.join(train_dir, 'PNEUMONIA')
    
    if not os.path.exists(normal_path): return {0: 1.0, 1: 1.0}

    normal_count = len(os.listdir(normal_path))
    pneumonia_count = len(os.listdir(pneumonia_path))
    total = normal_count + pneumonia_count

    weight_0 = (1 / normal_count) * (total / 2.0)
    weight_1 = (1 / pneumonia_count) * (total / 2.0)
    
    print(f"Class Weights: Normal: {weight_0:.2f}, Pneumonia: {weight_1:.2f}")
    return {0: weight_0, 1: weight_1}