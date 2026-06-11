import streamlit as st
import torch
import numpy as np
import cv2
from PIL import Image

from models.unet import UNet

# -----------------------
# DEVICE
# -----------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------
# LOAD MODEL
# -----------------------
@st.cache_resource
def load_model():
    model = UNet().to(device)

    checkpoint = torch.load("models/unet_brain_tumor.pth", map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    return model

model = load_model()

# -----------------------
# UI
# -----------------------
st.title("🧠 Brain Tumor Segmentation AI")
st.write("Upload MRI scan to detect tumor region")

uploaded_file = st.file_uploader("Upload MRI Image", type=["png", "jpg", "jpeg"])


# -----------------------
# PREPROCESS (MATCH TRAINING)
# -----------------------
def preprocess(image: Image.Image):

    image = np.array(image)

    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    image = cv2.resize(image, (224, 224))

    image = image.astype(np.float32)

    # normalization (stable for MRI)
    image = (image - image.mean()) / (image.std() + 1e-8)

    # 4 channels (your model requirement)
    image = np.stack([image]*4, axis=0)

    return torch.tensor(image).unsqueeze(0)


# -----------------------
# POST PROCESS
# -----------------------
def create_overlay(image, mask):

    image = cv2.resize(image, (224, 224))

    # normalize image for display
    image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
    image = image.astype(np.uint8)

    # color mask (red tumor)
    mask_color = np.zeros((224, 224, 3), dtype=np.uint8)
    mask_color[:, :, 0] = (mask * 255).astype(np.uint8)  # RED channel

    # blend
    overlay = cv2.addWeighted(
        cv2.cvtColor(image, cv2.COLOR_GRAY2BGR),
        0.7,
        mask_color,
        0.3,
        0
    )

    return overlay


# -----------------------
# PREDICTION
# -----------------------
if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)

    st.image(image, caption="Uploaded MRI", use_container_width=True)

    input_tensor = preprocess(image).to(device)

    with torch.no_grad():
        pred = model(input_tensor)
        pred = torch.sigmoid(pred)[0, 0].cpu().numpy()

    # normalize prediction
    pred = (pred - pred.min()) / (pred.max() + 1e-8)

    # binary mask
    mask = (pred > 0.5).astype(np.float32)

    # tumor percentage
    tumor_percent = np.mean(mask) * 100

    # overlay image
    overlay_img = create_overlay(cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY), mask)

    # -----------------------
    # OUTPUT UI
    # -----------------------
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Prediction Probability Map")
        st.image(pred, clamp=True)

        st.metric("Tumor Confidence Area", f"{tumor_percent:.2f}%")

    with col2:
        st.subheader("Tumor Mask")
        st.image(mask, clamp=True)

    st.subheader("🔥 Tumor Highlight Overlay")
    st.image(overlay_img, channels="BGR")

    st.success("Prediction Completed Successfully!")