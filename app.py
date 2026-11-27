
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from datetime import datetime

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AI Image Detector",
    page_icon="🔍",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0b1020, #17132e);
    color: white;
}
h1, h2, h3, p, label {
    color: white !important;
}
[data-testid="stSidebar"] {
    background-color: #11172b;
}
.result-box {
    background: #1b2340;
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #48517d;
}
div.stButton > button {
    background: linear-gradient(90deg, #7c3aed, #2563eb);
    color: white;
    border: none;
    border-radius: 10px;
    height: 45px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "model/ai_detector.keras"
    )

model = load_model()

# ---------------- SESSION HISTORY ----------------

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.title("🔍 AI Detector")
    st.caption("Intelligent Image Analysis")

    st.divider()

    st.subheader("Model Information")
    st.write("🧠 Architecture: CNN")
    st.write("📁 Dataset: CIFAKE")
    st.write("📊 Test Accuracy: 91.17%")

    st.divider()
    st.success("Model Loaded")

# ---------------- HEADER ----------------

st.title("🔍 AI Generated Image Detector")

st.write(
    "Analyze images using a Convolutional Neural Network "
    "to estimate whether they are REAL or AI GENERATED."
)

st.divider()

# ---------------- DASHBOARD METRICS ----------------

col1, col2, col3 = st.columns(3)

col1.metric("Model", "CNN")
col2.metric("Test Accuracy", "91.17%")
col3.metric(
    "Images Analyzed",
    len(st.session_state.history)
)

st.divider()

# ---------------- IMAGE UPLOAD ----------------

left, right = st.columns(2)

with left:

    st.subheader("📤 Upload Image")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        try:
            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded Image",
                use_container_width=True
            )

            analyze = st.button(
                "🔍 Analyze Image",
                type="primary"
            )

        except Exception:
            st.error("Unable to read this image.")
            analyze = False

    else:
        st.info("Upload an image to start detection.")
        analyze = False

# ---------------- PREDICTION ----------------

with right:

    st.subheader("📊 Detection Results")

    if uploaded_file is not None and analyze:

        with st.spinner("Analyzing image..."):

            # Match the training image size
            img = image.resize((32, 32))

            # Convert image to float32
            img_array = np.array(
                img,
                dtype=np.float32
            )

            # Add batch dimension
            img_array = np.expand_dims(
                img_array,
                axis=0
            )

            # Model prediction
            prediction = model.predict(
                img_array,
                verbose=0
            )[0][0]

            # Training class order:
            # FAKE = 0
            # REAL = 1
            real_probability = float(prediction)
            fake_probability = 1.0 - real_probability

            if real_probability >= 0.5:

                result = "REAL IMAGE"
                confidence = real_probability * 100

                st.success("✅ REAL IMAGE")

            else:

                result = "AI GENERATED IMAGE"
                confidence = fake_probability * 100

                st.error("⚠️ AI GENERATED IMAGE")

            st.markdown(
                f"""
                <div class="result-box">
                    <h2>{result}</h2>
                    <h1 style="color:#a78bfa;">
                        {confidence:.2f}%
                    </h1>
                    <p>Prediction Score</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.write("REAL Probability")
            st.progress(real_probability)

            st.write(
                f"{real_probability * 100:.2f}%"
            )

            st.write("AI Probability")
            st.progress(fake_probability)

            st.write(
                f"{fake_probability * 100:.2f}%"
            )

            st.session_state.history.insert(
                0,
                {
                    "Image": uploaded_file.name,
                    "Prediction": result,
                    "Confidence": f"{confidence:.2f}%",
                    "Time": datetime.now().strftime("%H:%M:%S")
                }
            )

            st.caption(
                "Predictions are estimates based on the CIFAKE "
                "training dataset. They are not guarantees of "
                "image authenticity."
            )

    else:

        st.info(
            "Upload an image and click Analyze Image "
            "to see the prediction."
        )

# ---------------- HISTORY ----------------

st.divider()

st.subheader("📜 Recent Analysis")

if st.session_state.history:

    st.dataframe(
        st.session_state.history,
        use_container_width=True,
        hide_index=True
    )

else:

    st.caption("No images analyzed yet.")

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "AI Image Detector | Python | TensorFlow | CNN | Streamlit"
)
