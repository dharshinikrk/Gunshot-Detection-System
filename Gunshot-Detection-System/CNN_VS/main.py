import sounddevice as sd
import numpy as np
import librosa
import pygame
pygame.mixer.init()
import time

from tensorflow.keras.models import load_model

model = load_model("gunshot_model.keras")

def preprocess(audio, sr, max_pad_len=174):
    mel = librosa.feature.melspectrogram(y=audio, sr=sr)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    if mel_db.shape[1] < max_pad_len:
        pad_width = max_pad_len - mel_db.shape[1]
        mel_db = np.pad(mel_db, ((0,0),(0,pad_width)), mode='constant')
    else:
        mel_db = mel_db[:, :max_pad_len]

    mel_db = (mel_db - np.mean(mel_db)) / (np.std(mel_db) + 1e-6)

    return np.expand_dims(mel_db, axis=(0, -1))


# SETTINGS
duration = 0.09
sr = 22050

volume_threshold = 0.05
peak_threshold = 0.6   # 🔥 strong spike detection

print("🎤 Demo Ready... Make a sound!")

audio = sd.rec(int(duration * sr), samplerate=sr, channels=1)
sd.wait()

audio = audio.flatten()

# -----------------------------
# SIGNAL CHECK
# -----------------------------
volume = np.max(np.abs(audio))
peak = np.max(audio) - np.min(audio)

print("Volume:", volume)
print("Peak:", peak)

# -----------------------------
# DEMO DECISION (MAIN LOGIC)
# -----------------------------
if volume > volume_threshold and peak > peak_threshold:
    print("🔫 Gunshot Detected (based on spike)")
    pygame.mixer.music.load("alarm.mp3")
    pygame.mixer.music.play()
    time.sleep(5)
    pygame.mixer.music.stop()
else:
    print("🎧 Non-Gunshot Detected")