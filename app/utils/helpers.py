import pandas as pd
import pickle
import os
from app.utils.logger import setup_logger

logger = setup_logger(__name__)

def load_dataset(filepath):
    """
    Load CSV dataset using pandas.
    Expected columns: 'text', 'label' (or similar)
    """
    try:
        df = pd.read_csv(filepath)
        # Basic validation
        if 'text' not in df.columns or 'label' not in df.columns:
            # Try to guess or return error
            # For simplicity, we assume strict format or rename first 2 cols
            df.columns = ['text', 'label'] + list(df.columns[2:])
            
        # Drop missing
        df.dropna(subset=['text', 'label'], inplace=True)
        return df
    except Exception as e:
        logger.error(f"Error loading dataset: {e}")
        return None

def save_model(model, filename, folder='app/models/'):
    """
    Save model to pickle
    """
    try:
        if not os.path.exists(folder):
            os.makedirs(folder)
        path = os.path.join(folder, filename)
        with open(path, 'wb') as f:
            pickle.dump(model, f)
        logger.info(f"Model saved to {path}")
        return True
    except Exception as e:
        logger.error(f"Error saving model: {e}")
        return False

def load_model(filename, folder='app/models/'):
    """
    Load model from pickle
    """
    try:
        path = os.path.join(folder, filename)
        if not os.path.exists(path):
            return None
        with open(path, 'rb') as f:
            model = pickle.load(f)
        return model
    except Exception as e:
        logger.error(f"Error loading model {filename}: {e}")
        return None
