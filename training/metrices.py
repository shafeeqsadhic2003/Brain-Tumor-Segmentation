import torch

def dice_score(pred, target, smooth=1e-6):
    pred = (pred > 0.5).float()

    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()

    return ((2.0 * intersection + smooth) /
            (union + smooth)).item()