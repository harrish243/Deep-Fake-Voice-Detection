import os
import librosa
import matplotlib.pyplot as plt
import numpy as np

def create_waveform_spectrogram(audio_path, output_path):
    """
    Converts an audio file to a waveform image (PNG).
    Standardizes the size to match the model input (640x480).
    """
    try:
        # Load audio
        y, sr = librosa.load(audio_path)
        
        # Create plot
        plt.figure(figsize=(6.4, 4.8), dpi=100) # Results in 640x480
        librosa.display.waveshow(y, sr=sr)
        plt.axis('off') # Remove axes for the model
        
        # Save without borders
        plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
        plt.close()
        return True
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return False

def process_folder(input_dir, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    files = [f for f in os.listdir(input_dir) if f.endswith('.wav')]
    print(f"Found {len(files)} audio files in {input_dir}")
    
    for f in files:
        input_path = os.path.join(input_dir, f)
        output_filename = f.replace('.wav', '_waveform.png')
        output_path = os.path.join(output_dir, output_filename)
        
        print(f"Converting: {f}...", end='\r')
        create_waveform_spectrogram(input_path, output_path)
    print(f"\nFinished processing {input_dir}")

if __name__ == "__main__":
    # USER: Place your .wav files in 'audio_real' and 'audio_fake' folders
    process_folder('audio_real', 'real')
    process_folder('audio_fake', 'fake')
