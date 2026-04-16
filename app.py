import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# PAGE CONFIG
st.set_page_config(
    page_title="Plant Pulse 🌿",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# INIT SESSION STATE FOR HISTORY
if 'history' not in st.session_state:
    st.session_state.history = []

def get_plant_emoji(plant_name):
    plant_name_lower = plant_name.lower().strip()
    emojis = {
        'apple': '🍎',
        'blueberry': '🫐',
        'cherry': '🍒',
        'cherry (including sour)': '🍒',
        'corn (maize)': '🌽',
        'corn': '🌽',
        'grape': '🍇',
        'orange': '🍊',
        'peach': '🍑',
        'pepper, bell': '🫑',
        'potato': '🥔',
        'raspberry': '🍇',
        'soybean': '🌱',
        'squash': '🎃',
        'strawberry': '🍓',
        'tomato': '🍅'
    }
    return emojis.get(plant_name_lower, '🌿')

# CUSTOM CSS
st.markdown("""
<style>
    :root {
        --primary-green: #2E7D32;
        --light-green: #E8F5E9;
    }
    .green-divider {
        border-top: 2px solid var(--primary-green);
        margin: 20px 0;
    }
    .result-card {
        background-color: white;
        padding: 25px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-bottom: 20px;
        border: 1px solid #e0e0e0;
    }
    h1, h2, h3 {
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
    }
    .stImage > img {
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# Define classes
class_names = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew',
    'Cherry_(including_sour)___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
    'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy',
    'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot',
    'Peach___healthy', 'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy',
    'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy',
    'Soybean___healthy', 'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch',
    'Strawberry___healthy', 'Tomato___Bacterial_spot', 'Tomato___Early_blight',
    'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy'
]

# Tips dictionary
treatment_tips = {
    "Tomato___Late_blight": "Apply copper-based fungicide. Remove infected leaves immediately. Avoid overhead watering.",
    "Tomato___Early_blight": "Use chlorothalonil fungicide. Rotate crops yearly. Remove plant debris.",
    "Apple___Apple_scab": "Apply fungicide at bud break. Rake fallen leaves. Plant resistant varieties.",
    "Apple___Black_rot": "Prune infected branches 8 inches below infection. Apply captan fungicide.",
    "Potato___Late_blight": "Apply mancozeb fungicide. Destroy infected plants. Use certified seed potatoes.",
    "Potato___Early_blight": "Apply fungicide every 7-10 days. Avoid wet foliage. Maintain plant nutrition.",
    "Grape___Black_rot": "Apply myclobutanil fungicide. Remove mummified berries. Improve air circulation.",
    "Corn_(maize)___Common_rust_": "Plant resistant hybrids. Apply fungicide at first sign. Scout fields regularly.",
    "Tomato___Bacterial_spot": "Use copper bactericide. Avoid working with wet plants. Use disease-free seeds.",
    "Peach___Bacterial_spot": "Apply copper sprays in fall. Plant resistant varieties. Avoid overhead irrigation.",
}

healthy_message = "Your plant looks healthy! Maintain regular watering, adequate sunlight, and periodic fertilization."
for cls in class_names:
    if "healthy" in cls.lower():
        treatment_tips[cls] = healthy_message

# MODEL CACHING - USING TFLITE
@st.cache_resource
def load_tflite_model():
    # Load the TFLite model and allocate tensors.
    # Note: Use the relative path for cloud deployment
    interpreter = tf.lite.Interpreter(model_path="model/plant_pulse_model.tflite")
    interpreter.allocate_tensors()
    return interpreter

def predict_tflite(interpreter, img_array):
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Needs float32 and batch dimension
    img_array = img_array.astype(np.float32)
    
    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()
    
    output_data = interpreter.get_tensor(output_details[0]['index'])
    return output_data[0]

# HEADER SECTION
st.markdown("<h1 style='text-align: center; color: var(--primary-green);'>🌿 Plant Pulse</h1>", unsafe_allow_html=True)
st.markdown("<h3 style='text-align: center; color: #666;'>AI-Powered Leaf Disease Recognizer</h3>", unsafe_allow_html=True)
st.markdown("<div class='green-divider'></div>", unsafe_allow_html=True)

# SIDEBAR
with st.sidebar:
    st.markdown("<h2 style='color: var(--primary-green);'>🌿 Plant Pulse</h2>", unsafe_allow_html=True)
    st.markdown("### About")
    st.write("Plant Pulse is an intelligent plant disease classifier that helps farmers and gardeners identify leaf diseases instantly using deep learning.")
    
    # 5. Add IMAGE QUALITY TIPS in sidebar
    st.markdown("### 📸 For best results:")
    st.markdown("- Single leaf, good lighting\n- Close-up shot\n- Plain background preferred\n- JPG or PNG format")
    
    # 7. Add HISTORY section using st.session_state
    st.markdown("### 🕒 Recent Scans")
    if len(st.session_state.history) == 0:
        st.write("No scans yet.")
    else:
        for item in reversed(st.session_state.history[-5:]):
            st.write(item)

    with st.expander("Supported Plants"):
        for cls in class_names:
            parts = cls.split('___')
            plant_name = parts[0].replace('_', ' ')
            disease_name = parts[1].replace('_', ' ') if len(parts) > 1 else "Unknown"
            if "healthy" in disease_name.lower():
                st.write(f"🟢 **{plant_name}** - {disease_name}")
            else:
                st.write(f"🔴 **{plant_name}** - {disease_name}")

    st.markdown("### Model Info")
    st.markdown("""
    - **Architecture:** MobileNetV2 (TFLite)
    - **Classes:** 38
    - **Training Images:** 70,295
    - **Framework:** TensorFlow
    """)

# MAIN AREA — Two columns
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("### Upload Leaf Image")
    uploaded_file = st.file_uploader("Choose a JPG/PNG/JPEG image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, use_container_width=True)
        analyze_button = st.button("Analyze Leaf 🔍", use_container_width=True, type="primary")
    else:
        analyze_button = False

with col2:
    if uploaded_file is not None and analyze_button:
        # 1. Add a loading spinner while model predicts
        with st.spinner("Analyzing your leaf... 🔍"):
            try:
                # 8. Use mapped TFLite interpreter instead of Keras model
                interpreter = load_tflite_model()
                
                # Preprocess image
                img_array = np.array(image.resize((224, 224)))
                img_array = img_array / 255.0
                img_array = np.expand_dims(img_array, axis=0)
                
                # Predict
                predictions = predict_tflite(interpreter, img_array)
                top_3_idx = predictions.argsort()[-3:][::-1]
                
                top_class_idx = top_3_idx[0]
                top_class = class_names[top_class_idx]
                top_confidence = float(predictions[top_class_idx])
                conf_pct = top_confidence * 100
                
                if top_confidence < 0.40:
                    st.error("🤔 Couldn't confidently identify a plant leaf.")
                    st.info("Please upload a clear, close-up photo of a single leaf.")
                    st.stop()
                
                parts = top_class.split('___')
                plant_name = parts[0].replace('_', ' ')
                disease_name = parts[1].replace('_', ' ') if len(parts) > 1 else ""
                
                is_healthy = "healthy" in top_class.lower()
                condition_label = "Healthy" if is_healthy else disease_name
                
                # Update Session History
                emoji = get_plant_emoji(plant_name)
                st.session_state.history.append(f"{emoji} {plant_name} {condition_label} — {conf_pct:.0f}%")
                
                # Results Card
                st.markdown("<div class='result-card'>", unsafe_allow_html=True)
                
                # 3. Add a success/warning banner
                # 2. Add st.balloons() when a HEALTHY plant is detected
                if is_healthy:
                    st.success("✅ Great news! Your plant is healthy!")
                    st.balloons()
                else:
                    st.warning("⚠️ Disease detected. Check treatment tips below.")
                    
                st.markdown("### Analysis Result")
                st.markdown(f"**Plant:** {plant_name}")
                st.markdown(f"**Condition:** {condition_label}")
                
                # 4. Add a CONFIDENCE METER section
                if conf_pct > 90:
                    conf_text = "🎯 Very High Confidence"
                elif conf_pct >= 75:
                    conf_text = "✅ High Confidence"
                elif conf_pct >= 50:
                    conf_text = "⚠️ Moderate Confidence — try a clearer photo"
                else:
                    conf_text = "❌ Low Confidence — please retake photo"
                    
                st.markdown(f"**Confidence:** {conf_pct:.2f}%")
                st.markdown(f"*{conf_text}*")
                st.progress(float(top_confidence))
                
                # 6. Add a DISEASE SEVERITY indicator for diseased plants
                if not is_healthy:
                    st.markdown("<br><b>Disease Severity</b>", unsafe_allow_html=True)
                    if conf_pct >= 85:
                        sev_text = "Severe"
                    elif conf_pct >= 70:
                        sev_text = "Moderate"
                    elif conf_pct >= 50:
                        sev_text = "Mild"
                    else:
                        sev_text = "Indeterminate"
                    
                    st.write(f"Estimated Severity: **{sev_text}**")
                    # Map severity roughly to a dedicated progress bar for visual feedback
                    sev_value = max(0.1, min(1.0, (conf_pct - 50) / 40)) if conf_pct >= 50 else 0.1
                    st.progress(sev_value)

                # Top 3 predictions
                st.markdown("<br><b>Top 3 Predictions</b>", unsafe_allow_html=True)
                for i, idx in enumerate(top_3_idx):
                    cls_name = class_names[idx].replace('___', ' - ').replace('_', ' ')
                    conf = float(predictions[idx])
                    st.write(f"{i+1}. {cls_name} ({conf*100:.1f}%)")
                    st.progress(conf)
                
                # Treatment Tips
                st.markdown("<hr>", unsafe_allow_html=True)
                st.markdown("#### 💡 Suggested Treatment / Care")
                tip = treatment_tips.get(top_class, "No specific treatment tips available for this class. Consult a local agricultural extension.")
                st.info(tip)
                
                st.markdown("</div>", unsafe_allow_html=True)
                
            except Exception as e:
                st.error(f"Error during analysis: {e}")
                
    elif uploaded_file is None:
         st.markdown("""
         <div style="display: flex; justify-content: center; align-items: center; height: 300px; border: 2px dashed #ccc; border-radius: 10px; color: #888;">
            Please upload an image to see the analysis results.
         </div>
         """, unsafe_allow_html=True)

# FOOTER
st.markdown("<br><br><br>", unsafe_allow_html=True)
st.markdown("<div class='green-divider'></div>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #888; font-size: 0.9em;'>Built with TensorFlow + Streamlit | Plant Pulse v1.0<br>Model trained on 87,000+ leaf images across 38 disease classes</p>", unsafe_allow_html=True)
