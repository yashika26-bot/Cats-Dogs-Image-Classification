import streamlit as st
from PIL import Image
import joblib
import numpy as np
import cv2

# --------------------------------------------------
# Page Config
# --------------------------------------------------
st.set_page_config(
    page_title="Cats vs Dogs AI Classifier",
    page_icon="🐱",
    layout="wide"
)

# --------------------------------------------------
# Load Model
# --------------------------------------------------
model = joblib.load("svm_cats_dogs_model.joblib")

# --------------------------------------------------
# Feature Extraction
# --------------------------------------------------
IMAGE_SIZE = (64, 64)

def extract_features_streamlit(image):
    img = np.array(image)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, IMAGE_SIZE)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    pixel_features = gray.flatten()

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    hist_h = cv2.calcHist([hsv], [0], None, [32], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [32], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], None, [32], [0, 256]).flatten()

    color_features = np.concatenate([hist_h, hist_s, hist_v])
    color_features /= (color_features.sum() + 1e-7)

    return np.concatenate([pixel_features, color_features]).astype(np.float32)

# --------------------------------------------------
# Custom CSS
# --------------------------------------------------
st.markdown("""
<style>

.hero {
    text-align:center;
    padding:25px;
    border-radius:15px;
    background:linear-gradient(90deg,#1f4e79,#4f46e5);
    color:white;
    margin-bottom:20px;
}

.stButton > button {
    width:100%;
    height:55px;
    border-radius:12px;
    font-size:18px;
    font-weight:bold;
}

.metric-card {
    padding:15px;
    border-radius:10px;
    background-color:#262730;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Header
# --------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>🐱🐶 Cats vs Dogs Image Classifier</h1>
    <h4>Machine Learning Project using PCA + SVM</h4>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Metrics
# --------------------------------------------------
m1, m2, m3 = st.columns(3)

with m1:
    st.metric("Model", "SVM")

with m2:
    st.metric("Classes", "2")

with m3:
    st.metric("Features", "PCA")

st.divider()

# --------------------------------------------------
# Main Layout
# --------------------------------------------------
left, right = st.columns([1.3, 1])

with left:

    st.subheader("📤 Upload Image")

    uploaded_file = st.file_uploader(
        "Choose a Cat or Dog Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

with right:

    st.subheader("📊 Project Information")

    st.info("""
    *Dataset:* Dogs vs Cats
    
    *Algorithm:* Support Vector Machine (SVM)
    
    *Feature Extraction:* PCA
    
    *Goal:* Classify images into Cat or Dog.
    """)

    if uploaded_file:

        if st.button("🚀 Predict"):

            features = extract_features_streamlit(image)

            pred = model.predict([features])[0]
            proba = model.predict_proba([features])[0]

            cat_prob = proba[0] * 100
            dog_prob = proba[1] * 100

            if pred == 0:
                label = "🐱 Cat"
                confidence = cat_prob
            else:
                label = "🐶 Dog"
                confidence = dog_prob

            st.success(f"Prediction: {label}")

            st.progress(int(confidence))

            st.write(
                f"### Confidence Score: {confidence:.2f}%"
            )

            st.write("#### Prediction Probabilities")

            st.write(f"🐱 Cat : {cat_prob:.2f}%")
            st.write(f"🐶 Dog : {dog_prob:.2f}%")

st.divider()

# --------------------------------------------------
# Footer Cards
# --------------------------------------------------
c1, c2, c3 = st.columns(3)

with c1:
    st.success("✔️ Binary Classification")

with c2:
    st.warning("⚡ Fast Prediction")

with c3:
    st.info("🤖 Machine Learning Powered")

st.markdown("---")

st.markdown(
    """
    <center>
    Developed using Streamlit • PCA • SVM • Machine Learning
    </center>
    """,
    unsafe_allow_html=True
)