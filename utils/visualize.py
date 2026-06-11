import matplotlib.pyplot as plt
import numpy as np
import torch


def show_sample(image, mask, pred=None):

    # convert tensor → numpy
    image = image.detach().cpu().numpy()
    mask = mask.detach().cpu().numpy()

    image = np.transpose(image, (1, 2, 0))  # C,H,W → H,W,C
    mask = np.squeeze(mask)

    plt.figure(figsize=(12, 4))

    # ---------------- IMAGE ----------------
    plt.subplot(1, 3, 1)
    plt.title("MRI Image")
    plt.imshow(image[:, :, 0], cmap="gray")
    plt.axis("off")

    # ---------------- MASK ----------------
    plt.subplot(1, 3, 2)
    plt.title("Ground Truth")
    plt.imshow(mask, cmap="gray")
    plt.axis("off")

    # ---------------- PRED ----------------
    if pred is not None:
        pred = pred.detach().cpu().numpy()
        pred = np.squeeze(pred)

        plt.subplot(1, 3, 3)
        plt.title("Prediction")
        plt.imshow(pred, cmap="gray")
        plt.axis("off")

    plt.tight_layout()
    plt.show()