from preprocessing.dataset_loader import BrainTumorDataset
from preprocessing.config import DATASET_PATH
import matplotlib.pyplot as plt

dataset = BrainTumorDataset(DATASET_PATH)

image, mask = dataset[0]

print("Image shape:", image.shape)
print("Mask shape:", mask.shape)

plt.subplot(1, 2, 1)
plt.imshow(image.squeeze(), cmap="gray")
plt.title("MRI")

plt.subplot(1, 2, 2)
plt.imshow(mask.squeeze(), cmap="gray")
plt.title("Mask")

plt.show()