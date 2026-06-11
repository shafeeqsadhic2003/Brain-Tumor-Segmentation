import torch
import torch.nn as nn


class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):

    def __init__(self):

        super().__init__()

        # Encoder
        self.down1 = DoubleConv(4, 64)
        self.pool1 = nn.MaxPool2d(2)

        self.down2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)

        self.down3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)

        # Bottleneck (IMPORTANT UPGRADE)
        self.bottleneck = DoubleConv(256, 512)

        # Decoder
        self.up2 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.conv2 = DoubleConv(512, 256)

        self.up1 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.conv1 = DoubleConv(256, 128)

        self.up0 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv0 = DoubleConv(128, 64)

        # Output
        self.out = nn.Conv2d(64, 1, 1)

    def forward(self, x):

        x1 = self.down1(x)
        x2 = self.pool1(x1)

        x3 = self.down2(x2)
        x4 = self.pool2(x3)

        x5 = self.down3(x4)
        x6 = self.pool3(x5)

        xb = self.bottleneck(x6)

        # Decoder
        x = self.up2(xb)
        x = torch.cat([x, x5], dim=1)
        x = self.conv2(x)

        x = self.up1(x)
        x = torch.cat([x, x3], dim=1)
        x = self.conv1(x)

        x = self.up0(x)
        x = torch.cat([x, x1], dim=1)
        x = self.conv0(x)

        return self.out(x)