import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Configuration
IMAGE_HEIGHT = 640
IMAGE_WIDTH = 480
BATCH_SIZE = 16
EPOCHS = 10
DATA_DIR = '.' # Root dir containing 'real' and 'fake' folders

def build_model():
    """Defines the CNN architecture for voice classification."""
    model = keras.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMAGE_HEIGHT, IMAGE_WIDTH, 3)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(2, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def train():
    # 1. Prepare Data Generators (including scaling and split)
    datagen = ImageDataGenerator(
        rescale=1.0/255,
        validation_split=0.2 # Use 20% for validation
    )
    
    print("Loading data from 'real' and 'fake' folders...")
    train_generator = datagen.flow_from_directory(
        DATA_DIR,
        target_size=(IMAGE_HEIGHT, IMAGE_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        classes=['fake', 'real']
    )
    
    val_generator = datagen.flow_from_directory(
        DATA_DIR,
        target_size=(IMAGE_HEIGHT, IMAGE_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        classes=['fake', 'real']
    )
    
    if train_generator.samples == 0:
        print("ERROR: No images found in 'real' or 'fake' folders. Add images first!")
        return

    # 2. Build Model
    model = build_model()
    model.summary()
    
    # 3. Train
    print(f"\nStarting training for {EPOCHS} epochs...")
    model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS
    )
    
    # 4. Save the trained model
    model.save('deepfake_model.h5')
    print("\n✅ Training complete! Saved as 'deepfake_model.h5'")

if __name__ == "__main__":
    train()
