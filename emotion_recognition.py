import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import joblib

class EmotionRecognizer:
    def __init__(self, csv_file, model=None):
        self.csv_file = csv_file
        self.model = model if model else RandomForestClassifier()
        self._load_data()

    def _load_data(self):
        df = pd.read_csv(self.csv_file)
        features = df.drop(columns=["emotion", "set"])
        labels = df["emotion"]
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            features, labels, test_size=0.2, stratify=labels, random_state=42)

    def train(self):
        self.model.fit(self.X_train, self.y_train)
        print("✅ Model trained")

    def evaluate(self):
        preds = self.model.predict(self.X_test)
        acc = accuracy_score(self.y_test, preds)
        cm = confusion_matrix(self.y_test, preds, labels=np.unique(self.y_test))
        print("🎯 Accuracy:", acc)
        print("📊 Confusion Matrix:\n", cm)

    def save(self, path="model.pkl"):
        joblib.dump(self.model, path)
        print(f"💾 Model saved to {path}")

    def predict(self, features):
        return self.model.predict([features])[0]
