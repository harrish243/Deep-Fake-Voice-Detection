"""
Deepfake Voice Detection - Prediction Script
Usage:
  1. Place your spectrogram image (.png) in the project folder.
  2. Edit the `image_path` variable below to point to your image.
  3. Run:  python predict.py
"""

from tensorflow.keras.preprocessing import image
import numpy as np
from tensorflow import keras

# ── Configuration ─────────────────────────────────────────────────────────────
IMAGE_HEIGHT = 640
IMAGE_WIDTH  = 480
MODEL_PATH   = 'deepfake_model.h5'

# Change this path to the spectrogram image you want to classify
image_path = 'real/biden-original_segment_1_waveform.png'
# ──────────────────────────────────────────────────────────────────────────────

# Load model
model = keras.models.load_model(MODEL_PATH)

# Load and preprocess image
img = image.load_img(image_path, target_size=(IMAGE_HEIGHT, IMAGE_WIDTH))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# Predict
predictions = model.predict(img_array)
class_names = ['fake', 'real']
predicted_class = class_names[np.argmax(predictions)]
confidence = predictions[0][np.argmax(predictions)] * 100

print(f"\nImage : {image_path}")
print(f"Result: {predicted_class.upper()}  ({confidence:.1f}% confidence)")
