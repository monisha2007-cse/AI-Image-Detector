
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="AI Image Detector",
    page_icon="🔍",
    layout="centered"
)

# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model/ai_detector.keras")

model = load_model()

# Website title
st.title("🔍 AI Generated Image Detector")
st.write("Upload an image to check whether it is REAL or AI GENERATED.")

st.divider()

# Image upload
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    if st.button("Analyze Image", type="primary"):

        # Preprocess image
        img = image.resize((32, 32))
        img_array = np.array(img, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=0)

        # Model prediction
        prediction = model.predict(img_array, verbose=0)[0][0]

        # Display raw model output for debugging
        st.write("Raw Model Output:", float(prediction))

        # Sigmoid output represents REAL probability
        real_probability = float(prediction)
        fake_probability = 1.0 - real_probability

        st.divider()
        st.subheader("Analysis Result")

        if real_probability >= 0.5:
            st.success("✅ REAL IMAGE")
            confidence = real_probability * 100
        else:
            st.error("⚠️ AI GENERATED IMAGE")
            confidence = fake_probability * 100

        st.metric(
            "Prediction Score",
            f"{confidence:.2f}%"
        )

        st.caption(
            "This score is the model's predicted probability "
            "for the selected class, not a guarantee of authenticity."
        )
