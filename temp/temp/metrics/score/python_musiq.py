import tensorflow as tf
import tensorflow_hub as hub
import numpy as np
import cv2

# Function to load and preprocess the image
def load_image_bytes(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image at {image_path}")
    # Convert BGR (OpenCV default) to RGB and encode to JPEG bytes
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Simple image bytes simulation for model input (the actual process may vary slightly)
    # A common requirement is the raw image file contents (bytes)
    return tf.io.read_file(image_path) 

def calculate_musiq_score(image_path):
    # Load the MUSIQ model (AVA trained version is common)
    # The URL points to a specific model version on Kaggle/TensorFlow Hub
    try:
        model_url = 'https://www.kaggle.com/models/google/musiq/frameworks/TensorFlow2/variations/ava/versions/1'
        model = hub.load(model_url)
        predict_fn = model.signatures['serving_default']
    except Exception as e:
        print(f"Error loading MUSIQ model: {e}")
        return None

    # Load the image and convert it to the required format (bytes)
    image_bytes = load_image_bytes(image_path)
    
    # Run the prediction
    result = predict_fn(tf.constant(image_bytes))
    
    # The output key is typically 'aesthetic_score' or 'score'
    score = result['aesthetic_score'].numpy()[0]
    return score

# Example usage:
score = calculate_musiq_score('/home/ven073/anju/temp/DiffUIR/result/test')
print(f"The MUSIQ Score is: {score:.4f}")