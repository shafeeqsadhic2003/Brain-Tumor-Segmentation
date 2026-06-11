import torch
from preprocessing.dataset_loader import BrainTumorDataset
from models.swin_unet import SwinUNet
from utils.visualize import show_sample

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = BrainTumorDataset("YOUR_PATH")
image, mask = dataset[0]

model = SwinUNet().to(device)
model.load_state_dict(torch.load("checkpoints/best_swin_unet.pth", map_location=device))
model.eval()

with torch.no_grad():
    pred = model(image.unsqueeze(0).to(device))
    pred = torch.sigmoid(pred)

show_sample(image, mask, pred[0])