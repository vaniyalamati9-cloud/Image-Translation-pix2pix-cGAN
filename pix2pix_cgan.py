
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
import urllib.request
import tarfile

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class FacadesDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.images = os.listdir(root_dir)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, self.images[idx])
        image = Image.open(img_path).convert("RGB")
        width = image.width // 2
        input_img = image.crop((0, 0, width, image.height))
        target_img = image.crop((width, 0, image.width, image.height))
        if self.transform:
            input_img = self.transform(input_img)
            target_img = self.transform(target_img)
        return input_img, target_img

class GeneratorBlock(nn.Module):
    def __init__(self, in_channels, out_channels,
                 downsample=True, use_dropout=False):
        super().__init__()
        if downsample:
            conv = nn.Conv2d(in_channels, out_channels,
                           4, 2, 1, bias=False)
            norm = nn.BatchNorm2d(out_channels)
            act = nn.LeakyReLU(0.2)
        else:
            conv = nn.ConvTranspose2d(in_channels, out_channels,
                                     4, 2, 1, bias=False)
            norm = nn.BatchNorm2d(out_channels)
            act = nn.ReLU()
        layers = [conv, norm, act]
        if use_dropout:
            layers.append(nn.Dropout(0.5))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1), nn.LeakyReLU(0.2))
        self.enc2 = GeneratorBlock(64, 128)
        self.enc3 = GeneratorBlock(128, 256)
        self.enc4 = GeneratorBlock(256, 512)
        self.enc5 = GeneratorBlock(512, 512)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(512, 512, 4, 2, 1), nn.ReLU())
        self.dec1 = GeneratorBlock(512, 512,
                                   downsample=False,
                                   use_dropout=True)
        self.dec2 = GeneratorBlock(1024, 512,
                                   downsample=False,
                                   use_dropout=True)
        self.dec3 = GeneratorBlock(1024, 256, downsample=False)
        self.dec4 = GeneratorBlock(512, 128, downsample=False)
        self.dec5 = GeneratorBlock(256, 64, downsample=False)
        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, 3, 4, 2, 1), nn.Tanh())

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)
        bn = self.bottleneck(e5)
        d1 = self.dec1(bn)
        d2 = self.dec2(torch.cat([d1, e5], dim=1))
        d3 = self.dec3(torch.cat([d2, e4], dim=1))
        d4 = self.dec4(torch.cat([d3, e3], dim=1))
        d5 = self.dec5(torch.cat([d4, e2], dim=1))
        return self.final(torch.cat([d5, e1], dim=1))

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(6, 64, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            nn.Conv2d(256, 512, 4, 1, 1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2),
            nn.Conv2d(512, 1, 4, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, input_img, target_img):
        x = torch.cat([input_img, target_img], dim=1)
        return self.model(x)
