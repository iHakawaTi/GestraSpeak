# 👓 GestraSpeak: Real-Time Sign Language to Speech Translator

GestraSpeak is an innovative computer vision application that translates sign language gestures into audible speech in real-time. Designed with future integration into wearable devices like smart glasses, this project aims to bridge communication gaps for the hearing-impaired community by enabling seamless interaction with the world around them.

---

## 🔍 Overview

GestraSpeak captures hand and body gestures through a webcam, interprets them using advanced machine learning techniques, and converts the recognized signs into spoken words. This real-time translation facilitates effective communication between sign language users and those unfamiliar with sign language.

---

## ⚙️ Features

- **Real-Time Gesture Recognition**: Utilizes webcam input to detect and interpret sign language gestures instantaneously.
- **Speech Output**: Converts recognized gestures into audible speech using text-to-speech synthesis.
- **Lightweight Design**: Optimized for performance, making it suitable for deployment on resource-constrained devices like smart glasses.
- **Modular Architecture**: Structured for easy integration and scalability, allowing for future enhancements and feature additions.

---

## 🛠 Technologies Used

- **Python 3.8+** – Core programming language for development
- **OpenCV** – Handles image and video capture, as well as processing tasks
- **MediaPipe** – Provides efficient and accurate hand and pose landmark detection
- **pyttsx3** – Facilitates offline text-to-speech conversion
- **NumPy** – Supports numerical operations and data manipulation

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8 to 3.10 (the GUI uses PySide2)
- A functional webcam for capturing gestures

### Installation

**Clone the Repository**:
   ```bash
   git clone https://github.com/iHakawaTi/GestraSpeak.git
   cd GestraSpeak
   ```

**Install the dependencies** (a virtual environment is recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

**Run it**:
   ```bash
   python GUI.py      # desktop app: live camera, recognised sign and spoken output
   python ASL.py      # the same recognition in a plain OpenCV window
   ```

---

## 🧠 How it works

1. `cvzone`'s hand detector (MediaPipe under the hood) finds the hand and crops it onto a square white canvas.
2. A Keras image classifier (`Model/keras_model.h5`) predicts one of 4 signs: **YES, NO, OKAY, THANK_YOU** (`Model/labels.txt`).
3. The recognised word is spoken aloud offline with `pyttsx3`.

## 📁 Project structure

| Path | What it is |
|---|---|
| `GUI.py` | PySide2 desktop app |
| `ASL.py` | Recognition loop in an OpenCV window |
| `ImageCollector.py` | Captures training images from the webcam into `Data/<SIGN>/` |
| `Data/` | Training images, one folder per sign |
| `Model/` | Trained classifier and its labels |

## ➕ Adding a new sign

1. Set `folder` in `ImageCollector.py` to `Data/<NEW_SIGN>`, run it and press **S** to save frames.
2. Retrain the classifier on the `Data/` folders (for example with Google Teachable Machine, exporting a Keras model) and replace the files in `Model/`.
