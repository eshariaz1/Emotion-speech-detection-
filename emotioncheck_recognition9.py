import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
import pickle

class EmotionRecognizer:
    """A class for training, testing, and predicting emotions from speech features."""
    def __init__(self, model=None, emotions=None, **kwargs):
        """
        Initialize the Emotion Recognizer.
        
        :param model: The model to be used (default: RandomForest).
        :param emotions: List of emotions (default: all 9 emotions).
        :param balance: Whether to balance the dataset (default: True).
        :param classification: Whether to perform classification (default: True).
        """
        # Get emotions from kwargs (set default if not provided)
        if emotions is None:
            self.emotions = ['happy', 'sad', 'neutral', 'angry', 'fear', 'calm', 'disgust', 'boredom', 'ps']
        else:
            self.emotions = emotions
        self.classification = kwargs.get('classification', True)
        self.balance = kwargs.get('balance', True)

        # Set up the model
        if model is None:
            self.model = RandomForestClassifier()
        else:
            self.model = model
        
        # Initialize data flags
        self.data_loaded = False
        self.model_trained = False

    def load_data(self, file_path):
        """
        Loads the CSV data into X (features) and y (labels).
        """
        df = pd.read_csv(file_path)
        X = df.iloc[:, :-2].values  # All columns except last two (emotion, set)
        y = df['emotion'].values    # Last column is emotion (label)
        return X, y

    def train(self, file_path):
        """
        Train the model on the data loaded from CSV file.
        """
        if not self.data_loaded:
            X, y = self.load_data(file_path)
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            self.data_loaded = True
        
        self.model.fit(self.X_train, self.y_train)
        self.model_trained = True
        print("Model trained successfully.")

    def test_score(self):
        """
        Test the model on the testing data and return the accuracy score.
        """
        if not self.model_trained:
            raise RuntimeError("Model not trained yet.")
        
        y_pred = self.model.predict(self.X_test)
        return accuracy_score(self.y_test, y_pred)

    def save_model(self, filename="emotioncheck_model.pkl"):
        """
        Save the trained model to a file.
        """
        with open(filename, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"Model saved to {filename}.")

    def load_model(self, filename="emotioncheck_model.pkl"):
        """
        Load a pre-trained model from a file.
        """
        with open(filename, 'rb') as f:
            self.model = pickle.load(f)
        print(f"Model loaded from {filename}.")
        
    def predict(self, features):
        """
        Predict the emotion of a given feature vector.
        """
        # Ensure that the feature is in the right shape
        features = features.reshape(1, -1)
        return self.model.predict(features)[0]
    
    def predict_proba(self, features):
        """
        Predict the probabilities of each emotion for a given feature vector.
        """
        features = features.reshape(1, -1)
        proba = self.model.predict_proba(features)[0]
        result = {emotion: prob for emotion, prob in zip(self.model.classes_, proba)}
        return result
