<div align="center">

# 🌿 Plant Pulse: AI Leaf Disease Recognizer

*Empowering farmers and gardeners to instantly diagnose crop diseases using Deep Learning.*

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15.0-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32.0-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

**[👉 OPEN LIVE STREAMLIT APP 👈](https://share.streamlit.io/)**

</div>

<hr>

## 📸 Demo

> **Pro Tip:** *Use Mac QuickTime (Cmd+Shift+5) to record a 10s Screen Recording of the app in action, upload the GIF to a site like Giphy or rename it in your repo, and place the link here!*

![Plant Pulse App Demo](https://via.placeholder.com/800x400.png?text=Plant+Pulse+Demo+GIF)

#### App Snapshots
| 📤 Upload Screen | 🟢 Healthy Result | 🔴 Disease Result |
|:---:|:---:|:---:|
| ![Upload](https://via.placeholder.com/250x400.png?text=Upload+Screen) | ![Healthy](https://via.placeholder.com/250x400.png?text=Healthy+Prediction) | ![Diseased](https://via.placeholder.com/250x400.png?text=Disease+Prediction) |

## ✨ Features
- **38 Crop Disease Classes:** Identifies diseases across Tomatoes, Apples, Grapes, Potatoes, Corn, Cherries, and more!
- **87,000+ Training Library:** Trained on a massive high-quality dataset utilizing image augmentation.
- **MobileNetV2 Architecture:** Utilizes advanced Transfer Learning for lightning-fast and accurate edge deployment.
- **Real-Time Confidence Scoring:** Provides statistical confidence percentages paired with dynamic disease severity trackers.
- **Instant Treatment Recommendations:** Maps diseases to specific, actionable agricultural mitigation techniques.
- **Beautiful Streamlit UI:** Fully responsive dashboard built for use in the field on laptops or mobile devices.

## 🛠 Tech Stack

| Component | Technology |
|-----------|-----------|
| **Core Model** | MobileNetV2 + TensorFlow Keras |
| **Edge Optimization** | TensorFlow Lite (`.tflite`) |
| **User Interface** | Streamlit |
| **Dataset** | PlantVillage (87k images) |
| **Deployment** | Streamlit Cloud |

## 🗂 Project Structure
```text
plant-pulse/
├── .streamlit/
│   └── config.toml         # Streamlit UI Theme configuration
├── model/
│   └── plant_pulse.tflite  # Optimized MobileNetV2 inference model
├── app.py                  # Main Streamlit execution script
├── requirements.txt        # Deployment dependencies 
└── README.md               # Project documentation
```

## 🚀 How to Run Locally

You can run this project on your own machine in just three steps!

1. **Clone the Repository**
   ```bash
   git clone https://github.com/ojasjain9606-byte/plant-pulse.git
   cd plant-pulse
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Boot the Streamlit Server**
   ```bash
   streamlit run app.py
   ```
   *Your app will now be running on `http://localhost:8501/`*

## 📊 Model Performance

The Convolutional Neural Network underwent heavy fine-tuning and evaluation, resulting in phenomenal statistical accuracy on completely unseen data!

- **Final Validation Accuracy:** `97.29%`
- **Training Images:** 70,295
- **Validation Images:** 17,572
- **Supported Classes:** 38 

## 🧠 What I Learned
Building this full-stack ML application exposed me to heavily sought-after industry skills:
- **Transfer Learning Concepts:** Architecting customized classification heads onto frozen MobileNetV2 base layers using TensorFlow.
- **Data Augmentation:** Mitigating model overfitting by randomly applying flips, zooms, and rotations via `ImageDataGenerator`.
- **Model Edge-Deployment:** Compressing a massive `.h5` model array into an efficient `.tflite` model format to overcome strict host size limits.
- **Building ML Pipelines:** Seamlessly linking robust Python backend code logic with a responsive Streamlit frontend UI.

## 🤝 Dataset Credit
The model was heavily trained on the incredible open-source [New Plant Diseases Dataset](https://www.kaggle.com/datasets/emmarex/plantdisease), which is formulated from the original PlantVillage research library.

## 📬 Let's Connect

[LinkedIn](https://www.linkedin.com/in/YOUR_LINKEDIN_USERNAME) | [GitHub](https://github.com/ojasjain9606-byte) | [Portfolio Site](https://your-portfolio-site.com)

---
<div align="center">
<i>Built with ☕️ by Ojas Jain</i>
</div>
