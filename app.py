
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import pandas as pd
from PIL import Image

st.set_page_config(
    page_title="SatVision AI | Satellite Intelligence",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "satellite_cnn_model.keras")
CLASS_PATH = os.path.join(BASE_DIR, "class_names.json")
# ---------- CUSTOM DESIGN ----------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #071426, #0B1D35, #102744);
    color: #EAF2FF;
}
header[data-testid="stHeader"] {
    background: transparent;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1250px;
}
section[data-testid="stSidebar"] {
    background: #09172A;
    border-right: 1px solid #203B5C;
}
.hero {
    background: linear-gradient(120deg, #12345A, #126E83);
    padding: 30px;
    border-radius: 18px;
    border: 1px solid #326B91;
    margin-bottom: 25px;
}
.hero h1 {
    color: white;
    font-size: 38px;
    margin-bottom: 8px;
}
.hero p {
    color: #D0E9F5;
    font-size: 16px;
}
.metric-card {
    background: #132B46;
    border: 1px solid #285174;
    border-radius: 15px;
    padding: 22px;
    min-height: 125px;
}
.metric-label {
    color: #A8C3DF;
    font-size: 14px;
}
.metric-value {
    color: #55D6BE;
    font-size: 25px;
    font-weight: 700;
    margin-top: 10px;
}
.result-card {
    background: linear-gradient(135deg, #103D49, #124B55);
    border: 1px solid #36BFA8;
    padding: 24px;
    border-radius: 16px;
}
.section-title {
    color: #67DCCB;
    font-size: 23px;
    font-weight: 700;
    margin: 18px 0;
}
div.stButton > button {
    background: linear-gradient(90deg, #087F8C, #16A6A0);
    color: white;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-size: 17px;
    font-weight: 700;
    width: 100%;
}
div.stButton > button:hover {
    background: #20BFAE;
    color: white;
    border: none;
}
[data-testid="stFileUploader"] {
    background: #112944;
    border: 1px dashed #36BFA8;
    border-radius: 14px;
    padding: 15px;
}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ---------- LOAD MODEL ----------
@st.cache_resource
def load_my_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_classes():
    with open(CLASS_PATH, "r") as f:
        return json.load(f)

model = load_my_model()
class_names = load_classes()


# ---------- SIDEBAR ----------
with st.sidebar:
    st.markdown("## 🛰️ SATVISION AI")
    st.caption("SATELLITE INTELLIGENCE SYSTEM")
    st.divider()

    st.markdown("### Navigation")
    st.markdown("🏠  Dashboard")
    st.markdown("🔍  Image Classification")
    st.markdown("📊  Prediction Analytics")

    st.divider()
    st.markdown("### Model Information")
    st.write("**Architecture:** CNN")
    st.write("**Dataset:** EuroSAT")
    st.write("**Input Size:** 64 × 64")
    st.write("**Classes:** 10")

    st.divider()
    st.caption("Developed with Deep Learning")


# ---------- MAIN HEADER ----------
st.markdown("""
<div class="hero">
    <h1>🛰️ SatVision AI</h1>
    <p>Intelligent Satellite Image Classification Platform</p>
    <p>Analyze land-use patterns with Deep Learning and CNN technology.</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="section-title">Image Analysis Workspace</div>',
            unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Upload your satellite image",
    type=["jpg", "jpeg", "png"],
    help="Upload a satellite image to classify its land-use category."
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1.1, 1])

    with col1:
        st.markdown("### 🖼️ Uploaded Image")
        st.image(image, use_container_width=True)

    with col2:
        st.markdown("### 🔬 AI Analysis")
        st.write("Image is ready for CNN classification.")
        st.write(f"Image dimensions: {image.width} × {image.height}")

        if st.button("🚀 ANALYZE SATELLITE IMAGE"):

            with st.spinner("AI model is analyzing your image..."):

                resized = image.resize((64, 64))
                img_array = np.array(resized) / 255.0
                img_array = np.expand_dims(img_array, axis=0)

                predictions = model.predict(img_array, verbose=0)[0]

                predicted_index = int(np.argmax(predictions))
                confidence = float(predictions[predicted_index]) * 100

                predicted_class = class_names[str(predicted_index)]

            st.success("Analysis completed successfully!")

            st.markdown("### 🎯 Classification Result")

            st.markdown(f"""
            <div class="result-card">
                <div style="color:#B9EDE5;font-size:15px;">
                    DETECTED LAND CATEGORY
                </div>
                <div style="color:white;font-size:29px;font-weight:700;
                            margin-top:12px;">
                    {predicted_class}
                </div>
                <div style="color:#70E3CD;font-size:17px;margin-top:12px;">
                    Confidence: {confidence:.2f}%
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("### 📊 Class Probability Analysis")

            results = pd.DataFrame({
                "Class": [class_names[str(i)] for i in range(len(predictions))],
                "Probability (%)": predictions * 100
            }).sort_values("Probability (%)", ascending=False)

            st.bar_chart(
                results.set_index("Class"),
                horizontal=True
            )

            with st.expander("View all numerical probabilities"):
                st.dataframe(
                    results,
                    use_container_width=True,
                    hide_index=True
                )

else:
    st.info("👆 Upload a satellite image above to begin analysis.")

    st.markdown("### 🌍 Supported Land Categories")

    categories = [
        "Annual Crop", "Forest", "Herbaceous Vegetation",
        "Highway", "Industrial", "Pasture",
        "Permanent Crop", "Residential", "River", "Sea Lake"
    ]

    cols = st.columns(5)
    for i, category in enumerate(categories):
        with cols[i % 5]:
            st.markdown(f"""
            <div class="metric-card" style="margin-bottom:12px;">
                <div class="metric-label">LAND CATEGORY</div>
                <div style="color:white;font-weight:600;margin-top:12px;">
                    {category}
                </div>
            </div>
            """, unsafe_allow_html=True)

st.divider()
st.markdown(
    "<center style='color:#91AFC8;'>"
    "SATVISION AI | CNN Based Satellite Image Classification | EuroSAT Dataset"
    "</center>",
    unsafe_allow_html=True
)
