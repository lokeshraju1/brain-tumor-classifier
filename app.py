
import streamlit as st
import numpy as np
import os
import matplotlib.pyplot as plt

from PIL import Image
from tensorflow.keras.models import load_model

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Brain Tumor MRI Classifier",
    page_icon="🧠",
    layout="centered"
)

# ---------------- HEADER ----------------
st.markdown("""
<h1 style='text-align:center;color:#003366;font-size:2.5em;'>
🧠 Brain Tumor MRI Classifier
</h1>
<hr style='border:2px solid #003366;'>
<p style='font-size:1.2em;color:#444;text-align:center;'>
Upload a brain MRI image and get a deep learning-powered
classification result.
</p>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
MODEL_PATH = "/content/best_tl_model.h5"

@st.cache_resource
def load_brain_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return load_model(MODEL_PATH, compile=False)

try:
    model = load_brain_model()
    st.success("Deep Learning Model Loaded Successfully!")
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

# ---------------- CLASS LABELS ----------------
class_names = [
    'glioma',
    'meningioma',
    'no_tumor',
    'pituitary'
]

# ---------------- FILE UPLOADER ----------------
uploaded_file = st.file_uploader(
    "Choose a Brain MRI Image",
    type=["jpg", "jpeg", "png"],
    key="mri_uploader"
)

if uploaded_file is not None:

    try:
        # Load image
        img = Image.open(uploaded_file).convert("RGB")

        # Display image
        st.image(
            img,
            caption="Uploaded MRI Image",
            width=300
        )

        with st.spinner("Analyzing MRI image..."):

            # Preprocessing
            img = img.resize((224, 224))

            img_array = np.array(img, dtype=np.float32)
            img_array = img_array / 255.0

            img_expanded = np.expand_dims(
                img_array, axis=0
            )

            # Prediction
            pred_probs = model.predict(
                img_expanded,
                verbose=0
            )[0]

            if len(pred_probs) != len(class_names):
                st.error("Model output does not match 4 classes.")
                st.stop()

            pred_index = int(np.argmax(pred_probs))
            pred_class = class_names[pred_index]
            confidence = float(pred_probs[pred_index])

        # ---------------- RESULTS ----------------
        st.markdown("---")
        st.subheader("Prediction Results")

        st.success(
            f"Prediction: {pred_class.upper()}"
        )

        st.metric(
            "Model Confidence",
            f" {confidence:.2%}"
        )

        st.progress(confidence)

        # ---------------- PROBABILITY CHART ----------------
        st.subheader("Class Probability Distribution")

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.barh(
            class_names,
            pred_probs,
            color="#3CB371"
        )

        ax.set_xlabel("Probability")
        ax.set_title("Class Probabilities")
        ax.set_xlim(0, 1)

        for i, value in enumerate(pred_probs):
            ax.text(
                min(float(value) + 0.01, 0.90),
                i,
                f"{value:.2%}",
                va="center",
                fontweight="bold"
            )

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        # ---------------- CLASS INFORMATION ----------------
        tumor_info = {
            'glioma':
                "Gliomas originate from glial cells in the brain.",

            'meningioma':
                "Meningiomas arise from the membranes surrounding the brain.",

            'no_tumor':
                "The model classified this image as the no-tumor category.",

            'pituitary':
                "Pituitary tumors occur in the pituitary gland."
        }

        st.subheader("About Prediction")
        st.write(tumor_info[pred_class])

        st.warning(
            "This is an educational AI classification result, "
            "not a medical diagnosis. Consult a qualified "
            "medical professional for MRI interpretation."
        )

    except Exception as e:
        st.error(f"Image processing error: {e}")

else:
    st.info("Please upload an MRI image to get prediction results.")

# ---------------- FOOTER ----------------
st.markdown("""
<hr>
<center>
Made with ❤️ by LAKSHMAN |
Powered by MobileNetV2 Deep Learning
</center>
""", unsafe_allow_html=True)
