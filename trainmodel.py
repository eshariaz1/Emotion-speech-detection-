from emotion_recognition import EmotionRecognizer

# Create and train recognizer using the CSV file
rec = EmotionRecognizer("features_5emotions.csv")
rec.train()

# Evaluate
rec.evaluate()

# Save
rec.save("rf_5emotion_model.pkl")
