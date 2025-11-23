import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os
import random
from src.config import MODEL_SAVE_PATH, IMG_SIZE

TEST_DATA_ROOT = "data/test/"
CLASS_NAMES = ['NORMAL', 'PNEUMONIA']

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

if 'next_class_index' not in st.session_state:
    st.session_state.next_class_index = 0

@st.cache_resource
def load_pneumonia_model():
    try:
        model = tf.keras.models.load_model(MODEL_SAVE_PATH)
        return model
    except Exception as e:
        st.error(f"Error while loading model. Make sure the file '{MODEL_SAVE_PATH}' exists. Error: {e}")
        st.stop()

model = load_pneumonia_model()


def get_sequential_test_image():
    """Selects a test image from the test dataset in a sequential manner."""
    
    random_class_name = CLASS_NAMES[st.session_state.next_class_index]
    st.session_state.next_class_index = (st.session_state.next_class_index + 1) % len(CLASS_NAMES)
    
    class_path = os.path.join(TEST_DATA_ROOT, random_class_name)
    
    if not os.path.exists(class_path):
        st.error(f"Error: Class path not found: {class_path}")
        return None, None
        
    all_files = os.listdir(class_path)
    
    jpeg_files = [f for f in all_files if f.endswith('.jpeg') or f.endswith('.jpg')]
    
    if not jpeg_files:
        st.error(f"Error: No images found in the {random_class_name} folder. Please check your data paths.")
        return None, None
    
    random_file_name = random.choice(jpeg_files)
    image_path = os.path.join(class_path, random_file_name)
    
    return image_path, random_class_name

# 3. Prediction Function
def predict_image(img_path):
    """Sends the loaded image to the model and calculates the result."""
    img = image.load_img(img_path, target_size=IMG_SIZE)
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    
    prediction = model.predict(x, verbose=0) 
    score = prediction[0][0]

    # Interpret results (Convert sigmoid output to class label)
    if score > 0.8:
        result = CLASS_NAMES[1]  # PNEUMONIA (1)
        confidence = score
    else:
        result = CLASS_NAMES[0]  # NORMAL (0)
        confidence = 1 - score

    return result, confidence

# 4. Streamlit Interface
st.set_page_config(
    page_title="Pneumonia Detection Demo",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.title("Pneumonia Detection Project with Your Own CNN Model")
st.markdown("This demo shows the real-time performance of our model trained with **+94%** accuracy on test data.")

# --- SECTION ONE: TEST METRICS ---
st.header("1️. Model Performance Summary (Test Metrics)")
st.markdown("Independent test set results at the end of training.")

# Fixed metrics from last training output
col_acc, col_loss, col_recall = st.columns(3)

with col_acc:
    st.metric("Test Accuracy", "94.62%")
    st.markdown("Shows how accurate the model's classifications are across all classes.")

with col_loss:
    st.metric("Test Recall", "99.23%")
    st.markdown("**Most Critical Metric:** Indicates how well the model detects positive cases (Pneumonia) with low false negatives.")
with col_recall:
    st.metric("Val Loss", "0.2520")
    st.markdown("Validation loss recorded during training.")

st.markdown("---")

# --- SECOND SECTION: INTERACTIVE DEMO ---
st.header("2️️. Interactive Pneumonia Detection Demo")

st.markdown("Sequentially selects an X-Ray image from the **NORMAL** and **PNEUMONIA** test datasets and displays the model's prediction in real-time.")

# Define the prediction button
if st.button("Load Image and Predict", key="predict_button_final"):
    # Call the new function
    image_path, true_label = get_sequential_test_image() 
    
    # Save the selected image and true label to Streamlit state
    if image_path:
        st.session_state.image_path = image_path
        st.session_state.true_label = true_label
        st.session_state.show_prediction = True
    else:
        st.session_state.show_prediction = False # Do not show prediction if there is an error

# Show prediction results only if the button was clicked
if 'show_prediction' in st.session_state and st.session_state.show_prediction:
    
    # Image and Prediction section
    st.subheader("Real-Time Prediction Results")
    col_img, col_info = st.columns([1, 1])

    # Image Display
    with col_img:
        st.markdown(f"**Image and True Label:**")
        st.image(st.session_state.image_path, 
                      caption=f"True Label: {st.session_state.true_label}", 
                      width='stretch')
        



    # Prediction Results
    with col_info:
        st.markdown(f"**Model Prediction:**")
        
        # Make prediction
        predicted_label, confidence = predict_image(st.session_state.image_path)
        
        is_correct = predicted_label == st.session_state.true_label

        if is_correct:
            result_status = "CORRECT PREDICTION"
            color_func = st.success
        else:
            result_status = "INCORRECT PREDICTION"
            color_func = st.error

        color_func(f"Prediction: **{predicted_label}**")
        st.markdown(f"**Confidence Level:** %{confidence*100:.2f}")
        
        # Accuracy Status
        st.markdown("---")
        if is_correct:
            st.info(f"The model made the same prediction as the True Label (**{st.session_state.true_label}**).")
        else:
            st.warning(f"The model made a different prediction than the True Label (**{st.session_state.true_label}**).")