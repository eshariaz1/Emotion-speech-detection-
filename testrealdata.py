import pyaudio
import wave
import numpy as np
import librosa
import pickle
from array import array  # Import array module
from struct import pack  # Import pack method from struct
from emotioncheck_recognition9 import EmotionRecognizer  # Import your EmotionRecognizer class

# Constants for audio recording
THRESHOLD = 500
CHUNK_SIZE = 1024
FORMAT = pyaudio.paInt16
RATE = 16000
SILENCE = 30

# Function to check if the audio is silent
def is_silent(snd_data):
    "Returns 'True' if below the 'silent' threshold"
    return max(snd_data) < THRESHOLD

# Function to normalize the audio data
def normalize(snd_data):
    "Average the volume out"
    MAXIMUM = 16384
    times = float(MAXIMUM) / max(abs(i) for i in snd_data)
    r = array('h')
    for i in snd_data:
        r.append(int(i * times))
    return r

# Function to trim the silent parts from the audio data
def trim(snd_data):
    "Trim the blank spots at the start and end"
    def _trim(snd_data):
        snd_started = False
        r = array('h')

        for i in snd_data:
            if not snd_started and abs(i) > THRESHOLD:
                snd_started = True
                r.append(i)
            elif snd_started:
                r.append(i)
        return r

    # Trim to the left
    snd_data = _trim(snd_data)

    # Trim to the right
    snd_data.reverse()
    snd_data = _trim(snd_data)
    snd_data.reverse()
    return snd_data

# Function to add silence to the start and end of the audio data
def add_silence(snd_data, seconds):
    "Add silence to the start and end of 'snd_data' of length 'seconds' (float)"
    r = array('h', [0 for i in range(int(seconds * RATE))])
    r.extend(snd_data)
    r.extend([0 for i in range(int(seconds * RATE))])
    return r

# Function to record audio from the user
def record():
    p = pyaudio.PyAudio()
    stream = p.open(format=FORMAT, channels=1, rate=RATE,
                    input=True, output=True, frames_per_buffer=CHUNK_SIZE)

    num_silent = 0
    snd_started = False
    r = array('h')

    while True:
        snd_data = array('h', stream.read(CHUNK_SIZE))
        r.extend(snd_data)

        silent = is_silent(snd_data)

        if silent and snd_started:
            num_silent += 1
        elif not silent and not snd_started:
            snd_started = True

        if snd_started and num_silent > SILENCE:
            break

    sample_width = p.get_sample_size(FORMAT)
    stream.stop_stream()
    stream.close()
    p.terminate()

    r = normalize(r)
    r = trim(r)
    r = add_silence(r, 0.5)
    return sample_width, r

# Function to record the audio to a file
def record_to_file(path):
    sample_width, data = record()
    data = pack('<' + ('h' * len(data)), *data)

    wf = wave.open(path, 'wb')
    wf.setnchannels(1)
    wf.setsampwidth(sample_width)
    wf.setframerate(RATE)
    wf.writeframes(data)
    wf.close()

# Function to extract features from the recorded audio
def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=16000)  # Load the audio file

    # Extract features: MFCC, chroma, mel spectrogram, tonnetz
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=47)  # Increase MFCC coefficients to 47 to get 47 features
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)  # Chroma feature (12 features)
    mel = librosa.feature.melspectrogram(y=y, sr=sr)  # Mel spectrogram (128 features)
    tonnetz = librosa.feature.tonnetz(y=y, sr=sr)  # Tonnetz (6 features)

    # Stack the features into a single feature vector
    features = np.hstack([
        np.mean(mfcc, axis=1),  # 47 MFCC features
        np.mean(chroma, axis=1),  # 12 Chroma features
        np.mean(mel, axis=1),  # 128 Mel features
        np.mean(tonnetz, axis=1)  # 6 Tonnetz features
    ])

    print(f"Number of features extracted: {features.shape[0]}")  # This should print 193 now
    return features


# Function for real-time emotion prediction
def real_time_prediction():
    print("Please talk...")

    # Record audio from the user
    filename = "test.wav"
    record_to_file(filename)

    # Extract features from the recorded audio
    features = extract_features(filename)

    # Load the pre-trained model
    model_filename = "rfcheck_9emotion_model.pkl"
    with open(model_filename, 'rb') as f:
        model = pickle.load(f)

    # Initialize the EmotionRecognizer class with your loaded model
    emotion_recognizer = EmotionRecognizer(model=model)

    # Make prediction using the extracted features
    prediction = emotion_recognizer.predict(features)  # Use the extracted features
    print(f"Predicted Emotion: {prediction}")

# Run the real-time prediction
if __name__ == "__main__":
    real_time_prediction()
