import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from preprocessing.dataset_loader import BrainTumorDataset
from preprocessing.config import DATASET_PATH
from models.unet import UNet


# -----------------------
# DEVICE
# -----------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# -----------------------
# MODEL PATH
# -----------------------
MODEL_PATH = "models/unet_brain_tumor.pth"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}\n"
        "Train the model first or check the file path."
    )


# -----------------------
# LOAD MODEL
# -----------------------
model = UNet().to(device)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

# Handle checkpoint dictionary
if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
    print("Checkpoint loaded successfully!")
else:
    model.load_state_dict(checkpoint)
    print("Legacy model loaded successfully!")

model.eval()

print("Model ready for inference.")


# -----------------------
# LOAD DATASET
# -----------------------
dataset = BrainTumorDataset(DATASET_PATH)

sample_index = 0

image, mask = dataset[sample_index]

image_input = image.unsqueeze(0).to(device)


# -----------------------
# PREDICTION
# -----------------------
with torch.no_grad():
    prediction = model(image_input)
    prediction = torch.sigmoid(prediction)

prediction = prediction.cpu().numpy()[0, 0]

# Convert probability map to binary mask
binary_prediction = (prediction > 0.5).astype(np.float32)


# -----------------------
# PREPARE VISUALIZATION
# -----------------------
image_np = image.numpy()[0]
mask_np = mask.numpy()[0]


# -----------------------
# VISUALIZE RESULTS
# -----------------------
plt.figure(figsize=(15, 5))

plt.subplot(1, 4, 1)
plt.title("MRI Image")
plt.imshow(image_np, cmap="gray")
plt.axis("off")

plt.subplot(1, 4, 2)
plt.title("Ground Truth")
plt.imshow(mask_np, cmap="gray")
plt.axis("off")

plt.subplot(1, 4, 3)
plt.title("Prediction Prob.")
plt.imshow(prediction, cmap="gray")
plt.axis("off")

plt.subplot(1, 4, 4)
plt.title("Binary Mask")
plt.imshow(binary_prediction, cmap="gray")
plt.axis("off")

plt.tight_layout()
plt.show()

print("Prediction completed successfully!")