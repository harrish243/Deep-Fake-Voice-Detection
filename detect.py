import os
import sys
import librosa
import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras
from tensorflow.keras.preprocessing import image

# Configuration
MODEL_PATH = 'deepfake_model.h5'
IMAGE_HEIGHT = 640
IMAGE_WIDTH = 480

def convert_audio(audio_path):
    """Converts wav to a temporary png for the model."""
    temp_img = 'temp_inference.png'
    try:
        y, sr = librosa.load(audio_path)
        plt.figure(figsize=(6.4, 4.8), dpi=100)
        librosa.display.waveshow(y, sr=sr)
        plt.axis('off')
        plt.savefig(temp_img, bbox_inches='tight', pad_inches=0)
        plt.close()
        return temp_img
    except Exception as e:
        print(f"Error processing audio: {e}")
        return None

def predict(img_path):
    """Runs the trained model on the image."""
    model = keras.models.load_model(MODEL_PATH)
    img = image.load_img(img_path, target_size=(IMAGE_HEIGHT, IMAGE_WIDTH))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    predictions = model.predict(img_array, verbose=0)
    class_names = ['FAKE', 'REAL']
    result = class_names[np.argmax(predictions)]
    confidence = predictions[0][np.argmax(predictions)] * 100
    return result, confidence

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python detect.py your_voice_file.wav")
    else:
        file_path = sys.argv[1]
        print(f"--- Analyzing: {file_path} ---")
        
        # 1. Convert
        img_path = convert_audio(file_path)
        
        if img_path:
            # 2. Predict
            result, score = predict(img_path)
            
            print(f"\nRESULT: {result}")
            print(f"CONFIDENCE: {score:.2f}%")
            
            # Cleanup
            if os.path.exists(img_path):
                os.remove(img_path)
