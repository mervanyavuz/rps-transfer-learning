"""
Rock-Paper-Scissors classifier — Streamlit app
Transfer-learning model selected in RPS_Transfer_Learning.ipynb (see model_info.json).
Lab Assignment 3 · Mervan Yavuz (55961)

Run locally:  pip install -r requirements.txt  &&  streamlit run app.py
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

HERE = Path(__file__).parent
INFO = json.loads((HERE / "model_info.json").read_text())
ARCH, CLASSES, IMG = INFO["arch"], INFO["classes"], INFO["img_size"]

st.set_page_config(page_title="Rock-Paper-Scissors Classifier", page_icon="✊", layout="wide")


@st.cache_resource
def load():
    import keras
    A = keras.applications
    prep = {"VGG16": A.vgg16.preprocess_input, "ResNet50": A.resnet50.preprocess_input,
            "MobileNetV2": A.mobilenet_v2.preprocess_input,
            "EfficientNetB0": A.efficientnet.preprocess_input}[ARCH]
    return keras.models.load_model(HERE / "model.keras", compile=False), prep


st.title("✊✋✌️ Rock-Paper-Scissors Classifier")
st.markdown(
    f"Transfer learning comparison of **VGG16, ResNet50, MobileNetV2 and EfficientNetB0** on the TensorFlow "
    f"Rock-Paper-Scissors dataset. This app runs the deployed model: **{ARCH}** (ImageNet-pretrained, transfer learning). "
    "Upload a photo of a hand showing rock, paper or scissors."
)

with st.sidebar:
    st.header("About")
    st.caption(f"Deployed model: {ARCH}  \nInput: {IMG}×{IMG} RGB  \nClasses: {', '.join(CLASSES)}  \n"
               "Dataset: TFDS rock_paper_scissors (L. Moroney, CC BY 2.0)  \nFramework: TensorFlow / Keras")

try:
    model, prep = load()
except Exception as e:  # noqa: BLE001
    st.error(f"Could not load the model: {e}")
    st.stop()

files = st.file_uploader("Upload one or more images (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"],
                         accept_multiple_files=True)
if not files:
    st.info("⬆️ Upload an image to start.")
    st.stop()

for f in files:
    img = Image.open(f).convert("RGB")
    x = np.asarray(img.resize((IMG, IMG), Image.BILINEAR), dtype=np.float32)[None]
    t0 = time.perf_counter()
    prob = model.predict(prep(x), verbose=0)[0]
    ms = (time.perf_counter() - t0) * 1000
    k = int(prob.argmax())

    c1, c2 = st.columns([1, 1.3])
    with c1:
        st.image(img, caption=f.name, width="stretch")
    with c2:
        st.subheader(f"Prediction: **{CLASSES[k]}**")
        st.metric("Confidence", f"{prob[k]:.1%}")
        st.bar_chart(pd.DataFrame({"probability": prob}, index=CLASSES))
        st.caption(f"Inference time: {ms:.0f} ms (CPU)")
    st.divider()
