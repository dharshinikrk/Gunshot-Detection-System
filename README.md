# Gunshot-Detection-System
AI based Gunshot Detection System using CNN
An AI-based Gunshot Detection System developed using Deep Learning and Audio Processing techniques.  
This project detects gunshot sounds in real-time using a trained CNN model and live microphone input.

---

## 📌 Features

- Real-time gunshot sound detection
- Live microphone audio input
- CNN-based audio classification
- Gunshot vs Non-Gunshot prediction
- Alarm triggering system
- Spectrogram-based audio feature extraction

---

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- Librosa
- NumPy
- SoundDevice
- VS Code
- Google Colab

---

## 📂 Project Structure

```text
Gunshot-Detection-System
│
├── CNN_VS
│   ├── main.py
│   ├── alarm.mp3
│   └── gunshot_model.keras
│
├── gunshot_model.keras
└── README.md
🧠 Model Information
Model Type: Convolutional Neural Network (CNN)
Input: Audio Spectrogram Features
Output:
Gunshot
Non-Gunshot
🚀 How to Run
Install required libraries:
pip install tensorflow librosa numpy sounddevice scikit-learn matplotlib
Run the project:
python main.py
Speak or play audio near the microphone.
The system predicts whether the sound is:
Gunshot
Non-Gunshot
📊 Dataset

The model was trained using gunshot and non-gunshot audio datasets.

Dataset files are not uploaded due to GitHub storage limitations.

🎯 Future Enhancements
Real-time alert system
GPS location tracking
Mobile app integration
Cloud-based monitoring
Higher accuracy using larger datasets
👨‍💻 Developed By
Deva Dharshini S

📜 License

This project is developed for educational and research purposes.
