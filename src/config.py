import os

# Folder paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")
VAL_DIR = os.path.join(DATA_DIR, "val")

MODEL_SAVE_PATH = os.path.join(BASE_DIR, "saved_models", "pneumonia_model_v2.keras")
PLOT_PATH = os.path.join(BASE_DIR, "logs")

# Hyperparameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-3
RANDOM_SEED = 42