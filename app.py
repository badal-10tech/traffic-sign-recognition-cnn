
import json, glob, os
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from tensorflow import keras

CFG_FILE = sorted(glob.glob("v3_*px_final_config.json"))[-1]
CFG = json.load(open(CFG_FILE))
IMG_SIZE = CFG["img_size"]
CLASS_NAMES = {int(k): v for k, v in json.load(open("class_names.json")).items()}

@st.cache_resource
def load_models():
    return [keras.models.load_model(p) for p in CFG["models"]]

def preprocess(img):
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    if CFG["use_equalize"]:
        y, cb, cr = img.convert("YCbCr").split()
        img = Image.merge("YCbCr", (ImageOps.equalize(y), cb, cr)).convert("RGB")
    return np.asarray(img, dtype=np.uint8)

st.title("Traffic Sign Recognition")
st.caption("Predictor: " + CFG["final_predictor"] + " | input " + str(IMG_SIZE) + "x" + str(IMG_SIZE))
up = st.file_uploader("Upload a (cropped) traffic sign image", type=["png", "jpg", "jpeg"])
if up is not None:
    img = Image.open(up)
    st.image(img, caption="Uploaded image", width=220)
    arr = preprocess(img)
    models = load_models()
    probs = np.mean([m.predict(arr[None, ...], verbose=0)[0] for m in models], axis=0)
    st.subheader("Top predictions")
    for c in probs.argsort()[::-1][:3]:
        st.write(f"**{CLASS_NAMES[int(c)]}** - {probs[c]:.1%}")
        st.progress(float(probs[c]))
