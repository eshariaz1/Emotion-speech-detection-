import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle
from emotioncheck_recognition9 import EmotionRecognizer  # Import the EmotionRecognizer class

# Define the file path for the dataset
file_path = "features_9emotions.csv"  # Ensure this is your correct file path for the dataset

def train_model():
    # Initialize the EmotionRecognizer with RandomForest model and the emotions list
    emotion_recognizer = EmotionRecognizer(
        model=RandomForestClassifier(),  # You can change this model if needed
        emotions=['happy', 'sad', 'neutral', 'angry', 'fear', 'calm', 'disgust', 'boredom', 'ps']
    )

    # Train the model using the dataset
    emotion_recognizer.train(file_path)
    
    # Test the model's accuracy
    test_accuracy = emotion_recognizer.test_score()
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

    # Save the trained model to a file
    emotion_recognizer.save_model("rfcheck_9emotion_model.pkl")

if __name__ == "__main__":
    train_model()
