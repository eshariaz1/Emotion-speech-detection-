import numpy as np
import librosa
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
#from emotion_recognition import EmotionRecognizer  # Import the EmotionRecognizer class
from emotioncheck_recognition9 import EmotionRecognizer 

# Function to extract features from the audio file
def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=16000)  # Load the audio file

    # Extract features: MFCC, chroma, mel spectrogram, tonnetz
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=47)  # 40 MFCC coefficients
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)  # Chroma feature (12 features)
    mel = librosa.feature.melspectrogram(y=y, sr=sr)  # Mel spectrogram (128 features)
    tonnetz = librosa.feature.tonnetz(y=y, sr=sr)  # Tonnetz (6 features)

    # Stack the features into a single feature vector
    features = np.hstack([ 
        np.mean(mfcc, axis=1),  # 40 MFCC features
        np.mean(chroma, axis=1),  # 12 Chroma features
        np.mean(mel, axis=1),  # 128 Mel features
        np.mean(tonnetz, axis=1)  # 6 Tonnetz features
    ])

    print(f"Number of features extracted: {features.shape[0]}")  # This should print 186 features
    return features

# Function to load the model and make predictions on the given audio file
def test_audio_file(model_filename, audio_filename):
    # Load the pre-trained model
    with open(model_filename, 'rb') as f:
        model = pickle.load(f)

    # Initialize the EmotionRecognizer class with your loaded model
    emotion_recognizer = EmotionRecognizer(model=model)

    # Extract features from the given audio file
    features = extract_features(audio_filename)

    # Make prediction using the extracted features
    predicted_emotion = emotion_recognizer.predict(features)
    print(f"Predicted Emotion: {predicted_emotion}")
    return predicted_emotion

# Function to evaluate the predictions and plot confusion matrix
def evaluate_model(model_filename, audio_file_path):
    # Predict the emotion for the test audio file
    predicted_emotion = test_audio_file(model_filename, audio_file_path)

    # Set up the list of possible emotions (9 emotions)
    emotions = ["happy", "sad", "neutral", "angry", "fear", "calm", "disgust", "boredom", "ps"]

    # Generate confusion matrix (for evaluation, you would need actual true labels)
    # Since we're only testing one file at a time, we can't generate a true confusion matrix here.
    # Instead, just display the predicted emotion.

    print(f"Confusion Matrix cannot be generated with a single prediction. Test multiple samples.")

# Example of how to use the function
if __name__ == "__main__":
    model_filename = "rf_9emotion_model.pkl"  # Your trained model filename for 9 emotions
    audio_file_path = "happy.wav"  # Path to your test audio file (same directory)

    # Evaluate the model
    evaluate_model(model_filename, audio_file_path)
