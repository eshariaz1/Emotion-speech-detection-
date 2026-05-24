from emotion_recognition9 import EmotionRecognizer
from sklearn.ensemble import RandomForestClassifier
import os

# Define file path for the dataset
file_path = "features_9emotions.csv"  # Use the 9-emotion CSV

# Initialize the EmotionRecognizer with RandomForest model and 9 emotions
emotion_recognizer = EmotionRecognizer(model=RandomForestClassifier(),
                                       emotions=['happy', 'sad', 'neutral', 'angry', 'fear', 'calm', 'disgust', 'boredom', 'ps'])

# Train the model
emotion_recognizer.train(file_path)

# Evaluate the model
test_accuracy = emotion_recognizer.test_score()
print(f"Test Accuracy: {test_accuracy*100:.2f}%")

# Save the trained model
emotion_recognizer.save_model("rf_9emotion_model.pkl")

# Optionally: Load the model and test again
# emotion_recognizer.load_model("rf_9emotion_model.pkl")
# new_test_accuracy = emotion_recognizer.test_score()
# print(f"New Test Accuracy: {new_test_accuracy*100:.2f}%")
