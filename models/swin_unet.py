import torch
import torch.nn as nn
import timm


class SwinUNet(nn.Module):

    def __init__(self, in_channels=4, num_classes=1):
        super().__init__()

        self.encoder = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=True,
            features_only=True,
            in_chans=in_channels
        )

        ch = self.encoder.feature_info.channels()

        # Decoder
        self.up4 = nn.ConvTranspose2d(ch[3], ch[2], 2, 2)
        self.up3 = nn.ConvTranspose2d(ch[2], ch[1], 2, 2)
        self.up2 = nn.ConvTranspose2d(ch[1], ch[0], 2, 2)

        self.conv3 = nn.Conv2d(ch[2] + ch[2], ch[2], 3, padding=1)
        self.conv2 = nn.Conv2d(ch[1] + ch[1], ch[1], 3, padding=1)
        self.conv1 = nn.Conv2d(ch[0] + ch[0], ch[0], 3, padding=1)

        self.final = nn.Conv2d(ch[0], num_classes, 1)

        self.relu = nn.ReLU()

    def forward(self, x):

        f = self.encoder(x)

        x0, x1, x2, x3 = f

        d3 = self.relu(self.up4(x3))
        d3 = torch.cat([d3, x2], dim=1)
        d3 = self.relu(self.conv3(d3))

        d2 = self.relu(self.up3(d3))
        d2 = torch.cat([d2, x1], dim=1)
        d2 = self.relu(self.conv2(d2))

        d1 = self.relu(self.up2(d2))
        d1 = torch.cat([d1, x0], dim=1)
        d1 = self.relu(self.conv1(d1))

        return self.final(d1)