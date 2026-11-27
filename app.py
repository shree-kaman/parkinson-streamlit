import numpy as np
import streamlit as st
from PIL import Image
from huggingface_hub import hf_hub_download
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input

HF_REPO = "ShreeKaman/parkinson-resnet50"
WEIGHTS_FILE = "model.weights.h5"

st.set_page_config(page_title="Parkinson's Detection", page_icon="🖐️")

@st.cache_resource(show_spinner="Loading model...")
def load_model():
    base = ResNet50(weights=None, include_top=False, input_shape=(224, 224, 3))
    inp = keras.Input((224, 224, 3))
    x = layers.Lambda(preprocess_input)(inp)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inp, out)
    model.load_weights(hf_hub_download(repo_id=HF_REPO, filename=WEIGHTS_FILE))
    return model

model = load_model()

st.title("Parkinson's Disease Detection from Drawings")
st.caption("ResNet50 transfer learning model. Educational demo only, not a medical diagnosis.")

file = st.file_uploader("Upload a spiral drawing", type=["png", "jpg", "jpeg"])
if file:
    img = Image.open(file).convert("RGB")
    st.image(img, caption="Uploaded drawing", use_container_width=True)
    x = np.array(img.resize((224, 224), Image.BILINEAR), dtype=np.float32)[None]
    p = float(model.predict(x, verbose=0)[0][0])
    label = "Parkinson" if p >= 0.5 else "Healthy"
    st.subheader(f"Prediction: {label}")
    st.progress(p, text=f"Parkinson probability: {p:.1%}")
    st.progress(1 - p, text=f"Healthy probability: {1 - p:.1%}")
