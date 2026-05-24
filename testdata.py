import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import soundfile as sf
import os

# Load your dataset (adjust path to your data)
data_path = "features_5emotions.csv"  # Change this if using 9 emotions dataset

# Load CSV
df = pd.read_csv(data_path)

# 1. Check Class Distribution
print("Class Distribution:")
print(df['emotion'].value_counts())

# 2. Feature Extraction (e.g., MFCC visualization)
def visualize_features(file_path):
    # Load audio file
    y, sr = librosa.load(file_path, sr=16000)

    # Extract MFCC features
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)

    # Visualize the MFCC features
    plt.figure(figsize=(10, 6))
    librosa.display.specshow(mfcc, x_axis='time')
    plt.title(f'MFCC Features for {file_path}')
    plt.colorbar(format='%+2.0f dB')
    plt.show()

# Test visualization on a random sample from the dataset
sample_audio = df.iloc[0]['path']  # Adjust to your feature column name
visualize_features(sample_audio)

# 3. Train a Model and Evaluate
X = df.iloc[:, :-2].values  # All columns except last two (emotion, set)
y = df['emotion'].values    # Last column is emotion

# Encoding labels (emotions)
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
model.fit(X_train, y_train)

# Predict and Evaluate Accuracy
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

print("Train Accuracy: ", accuracy_score(y_train, y_train_pred))
print("Test Accuracy: ", accuracy_score(y_test, y_test_pred))

# 4. Check Model Prediction for Real-Time Input (testing with audio sample)
def predict_audio(file_path):
    # Load audio data
    y, sr = librosa.load(file_path, sr=16000)

    # Extract features (same features as training)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    features = np.mean(mfcc, axis=1).reshape(1, -1)

    # Predict emotion
    emotion_index = model.predict(features)[0]
    emotion = label_encoder.inverse_transform([emotion_index])[0]

    print(f"Predicted Emotion for {file_path}: {emotion}")
    return emotion

# Test prediction on a random sample (adjust path as needed)
test_audio_path = df.iloc[0]['path']  # Example of real-time input, change as per your data
predict_audio(test_audio_path)

