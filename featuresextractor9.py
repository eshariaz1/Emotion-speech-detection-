import os
import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

# Only keep these 5 emotions for now
emotions = ['happy', 'sad', 'neutral', 'angry', 'fear', 'calm', 'disgust', 'boredom', 'ps']

# Root directory
root_dir = "E:/AI_PROJECT/emotion-speech-project/data"

# Dataset structure
folders = {
    'train': ['training', 'train-custom', 'emodb'],
    'test': ['validation', 'test-custom']
}

def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=16000, mono=True)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    mel = librosa.feature.melspectrogram(y=y, sr=sr)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr)
    return np.hstack([
        np.mean(mfcc, axis=1),
        np.mean(chroma, axis=1),
        np.mean(mel, axis=1),
        np.mean(contrast, axis=1),
        np.mean(tonnetz, axis=1)
    ])

def process_data(folder_list, label_type):
    all_data = []
    for folder in folder_list:
        full_path = os.path.join(root_dir, folder)
        for root, _, files in os.walk(full_path):
            for file in tqdm(files, desc=f"Processing {folder}"):
                if not file.lower().endswith(".wav"):
                    continue
                emotion = file.split('_')[-1].replace(".wav", "").lower()
                if emotion not in emotions:
                    continue
                file_path = os.path.join(root, file)
                try:
                    features = extract_features(file_path)
                    all_data.append([*features, emotion, label_type])
                except Exception as e:
                    print(f"❌ Skipped {file} due to: {e}")
    return all_data

# Run it
train_data = process_data(folders['train'], 'train')
test_data = process_data(folders['test'], 'test')

# Combine
all_data = train_data + test_data

if not all_data:
    print("🚫 No data extracted! Check your WAV files and folders.")
else:
    columns = [f"f_{i}" for i in range(len(all_data[0]) - 2)] + ['emotion', 'set']
    df = pd.DataFrame(all_data, columns=columns)
    df.to_csv("features_9emotions.csv", index=False)
    print("✅ Features saved to features_9emotions.csv")
