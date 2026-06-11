import torch

checkpoint = torch.load(
    "models/unet_brain_tumor.pth",
    map_location="cpu"
)

print(checkpoint.keys())