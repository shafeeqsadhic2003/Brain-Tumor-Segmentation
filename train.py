import os
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from preprocessing.dataset_loader import BrainTumorDataset
from preprocessing.config import DATASET_PATH
from models.unet import UNet
from training.losses import DiceLoss, bce_loss


# -----------------------
# DIRECTORIES
# -----------------------
LOG_DIR = "runs/brain_tumor_experiment"
MODEL_DIR = "models"

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

print("Runs folder ready:", LOG_DIR)
print("Models folder ready:", MODEL_DIR)


# -----------------------
# DEVICE
# -----------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# -----------------------
# DATASET
# -----------------------
dataset = BrainTumorDataset(DATASET_PATH)

# Fast retraining
dataset.files = dataset.files[:1000]

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True,
    num_workers=0,
    pin_memory=False
)

print("Loader size:", len(loader))


# -----------------------
# MODEL
# -----------------------
model = UNet().to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-4
)

dice_loss_fn = DiceLoss()


# -----------------------
# TENSORBOARD
# -----------------------
writer = SummaryWriter(log_dir=LOG_DIR)

writer.add_scalar("test/init", 1, 0)
writer.flush()

print("TensorBoard writer initialized")


# -----------------------
# TRAINING
# -----------------------
global_step = 0
num_epochs = 2

print("Training started...")


for epoch in range(num_epochs):

    model.train()

    total_loss = 0

    for i, (images, masks) in enumerate(loader):

        images = images.to(device)
        masks = masks.to(device)

        # Forward
        preds = model(images)

        # Losses
        loss_bce = bce_loss(preds, masks)
        loss_dice = dice_loss_fn(preds, masks)

        loss = loss_bce + loss_dice

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        # TensorBoard
        writer.add_scalar(
            "Loss/batch",
            loss.item(),
            global_step
        )

        writer.add_scalar(
            "Loss/BCE",
            loss_bce.item(),
            global_step
        )

        writer.add_scalar(
            "Loss/Dice",
            loss_dice.item(),
            global_step
        )

        global_step += 1

        if i % 10 == 0:
            print(
                f"Epoch {epoch+1} | "
                f"Batch {i}/{len(loader)} | "
                f"Loss: {loss.item():.4f}"
            )

    avg_loss = total_loss / len(loader)

    writer.add_scalar(
        "Loss/epoch",
        avg_loss,
        epoch
    )

    writer.flush()

    print(
        f"\nEpoch {epoch+1} Completed | "
        f"Avg Loss: {avg_loss:.6f}\n"
    )


# -----------------------
# SAVE MODEL
# -----------------------
MODEL_PATH = os.path.join(
    MODEL_DIR,
    "unet_brain_tumor.pth"
)

print("Saving model...")

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    },
    MODEL_PATH
)

print("Model saved successfully!")
print("Saved at:", MODEL_PATH)


# -----------------------
# CLOSE TENSORBOARD
# -----------------------
writer.close()

print("Training finished successfully!")