import os
import zipfile
import shutil


DATASET_NAME = "paultimothymooney/chest-xray-pneumonia"
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
KAGGLE_CONFIG_DIR = PROJECT_DIR

def setup_environment():
    json_path = os.path.join(PROJECT_DIR, "kaggle.json")
    
    if not os.path.exists(json_path):
        print("Error: 'kaggle.json' file not found!")
        print(f"Please place your file at '{json_path}' and try again.")
        return False
    
    # Dummy environment variables for Kaggle API
    os.environ['KAGGLE_USERNAME'] = "dummy"
    os.environ['KAGGLE_KEY'] = "dummy"
    os.environ['KAGGLE_CONFIG_DIR'] = KAGGLE_CONFIG_DIR
    
    return True

def download_and_extract():
    if not setup_environment():
        return

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print("Kaggle library is not installed. Please run 'pip install kaggle' to install it.")
        return

    print("Authenticating with Kaggle API...")
    api = KaggleApi()
    api.authenticate()

    # Prepare data directory
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"'{DATA_DIR}' folder created.")

    print(f"Downloading '{DATASET_NAME}' (This may take some time depending on your internet speed)...")
    
    # Downloading the dataset
    api.dataset_download_files(DATASET_NAME, path=DATA_DIR, unzip=False)
    
    zip_path = os.path.join(DATA_DIR, "chest-xray-pneumonia.zip")
    
    if os.path.exists(zip_path):
        print("Extracting zip file...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(DATA_DIR)
        
        # Cleanup: Remove the zip file
        os.remove(zip_path)
        print("Zip file removed.")
        
        # Kaggle sometimes creates nested folder structures (chest_xray/chest_xray). Let's fix that.
        inner_folder = os.path.join(DATA_DIR, "chest_xray")
        if os.path.exists(inner_folder):
             print("Dataset is ready.")
        else:
            print("Folder structure may be different than expected, please check the 'data' folder.")
            
    else:
        print("Download failed or zip file not found.")

if __name__ == "__main__":
    download_and_extract()