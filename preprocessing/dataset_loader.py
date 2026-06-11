import os
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
import cv2


class BrainTumorDataset(Dataset):

    def __init__(self, data_dir):

        self.data_dir = data_dir

        self.files = sorted([
            f for f in os.listdir(data_dir)
            if f.endswith(".h5")
        ])[:2000]   # 🔥 LIMIT DATASET

        if len(self.files) == 0:
            raise RuntimeError("No .h5 files found!")

        # 🔥 cache file paths (IMPORTANT FIX)
        self.file_paths = [
            os.path.join(data_dir, f) for f in self.files
        ]

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):

        file_path = self.file_paths[idx]

        # 🔥 OPEN FILE ONLY ONCE PER CALL (safe + simple)
        with h5py.File(file_path, "r") as f:
            image = f["image"][:]
            mask = f["mask"][:]

        # -------------------------
        # IMAGE NORMALIZATION
        # -------------------------
        image = image.astype(np.float32)
        image = image / (np.max(image) + 1e-8)

        # -------------------------
        # IMAGE FORMAT FIX
        # -------------------------
        if image.ndim == 3:
            image = np.transpose(image, (2, 0, 1))
        else:
            image = np.expand_dims(image, axis=0)

        # -------------------------
        # MASK FIX
        # -------------------------
        mask = mask.astype(np.float32)

        if mask.ndim == 3:
            mask = mask[:, :, mask.shape[2] // 2]

        # -------------------------
        # FAST RESIZE (NO LOOP)
        # -------------------------
        image = np.array([
            cv2.resize(img, (224, 224))
            for img in image
        ])

        mask = cv2.resize(mask, (224, 224))

        # -------------------------
        # BINARY MASK
        # -------------------------
        mask = (mask > 0).astype(np.float32)
        mask = np.expand_dims(mask, axis=0)

        # -------------------------
        # TO TENSOR
        # -------------------------
        image = torch.tensor(image, dtype=torch.float32)
        mask = torch.tensor(mask, dtype=torch.float32)

        return image, mask