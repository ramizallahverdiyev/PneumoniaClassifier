import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from src.config import MODEL_SAVE_PATH, IMG_SIZE

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

def predict_single_image(image_path):
    if not os.path.exists(MODEL_SAVE_PATH):
        print("Model file not found! Please run train.py first.")
        return

    print(f"Loading and Analyzing Image: {image_path}")
    model = tf.keras.models.load_model(MODEL_SAVE_PATH)
    
    img = image.load_img(image_path, target_size=IMG_SIZE)
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)

    prediction = model.predict(x, verbose=0)
    score = prediction[0][0]

    if score > 0.5:
        print(f"RESULT: PNEUMONIA - Confidence: %{score*100:.2f}")
    else:
        print(f"RESULT: NORMAL - Confidence: %{(1-score)*100:.2f}")

if __name__ == "__main__":
    # Usage: python predict.py image_path.jpg
    if len(sys.argv) > 1:
        predict_single_image(sys.argv[1])
    else:
        print("Please provide an image path. E.g., python predict.py test.jpg")