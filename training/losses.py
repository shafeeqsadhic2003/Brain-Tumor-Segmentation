import torch
import torch.nn as nn


class DiceLoss(nn.Module):

    def forward(self, preds, targets):

        preds = torch.sigmoid(preds)

        smooth = 1e-6

        preds = preds.view(-1)
        targets = targets.view(-1)

        intersection = (preds * targets).sum()
        dice = (2. * intersection + smooth) / (preds.sum() + targets.sum() + smooth)

        return 1 - dice


bce_loss = nn.BCEWithLogitsLoss()