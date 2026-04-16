# 🌿 Plant Pulse
### AI-Powered Leaf Disease Recognizer

![Streamlit](https://img.shields.io/badge/Streamlit-1.32.0-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15.0-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)

Plant Pulse is an intelligent plant disease classifier that helps farmers and gardeners identify leaf diseases instantly using deep learning. Powered by a MobileNetV2 architecture, the application can recognize diseases across 38 different plant classes with high accuracy.

![Demo](https://via.placeholder.com/800x400.png?text=Plant+Pulse+Demo+GIF)

## Features
- **Instant Recognition:** Upload a leaf image (JPG/PNG) to instantly identify its health condition.
- **Support for 38 Classes:** Covers a wide range of crops including Tomato, Apple, Corn, Potato, Grape, Cherry, and more.
- **Confidence & Severity Meter:** Get real-time confidence scores and estimated severity of the detected disease.
- **Treatment Tips:** Actionable, practical care instructions generated instantly upon disease detection.
- **Session History:** Keeps track of your recently analyzed leaves during your session.

## How to Run Locally

1. Clone the repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/plant-pulse.git
   cd plant-pulse
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

## Dataset Credit
The model was trained on 87,000+ leaf images across 38 disease classes from the [New Plant Diseases Dataset](https://www.kaggle.com/datasets/emmarex/plantdisease).
