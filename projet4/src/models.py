"""CNN compact : `depth` blocs Conv3x3 - (BatchNorm) - ReLU - MaxPool, puis classifieur."""
import torch, torch.nn as nn


class SmallCNN(nn.Module):
    def __init__(self, width=16, depth=3, dropout=0.3, batchnorm=True, n_classes=10):
        super().__init__()
        layers, c_in, size = [], 1, 28
        self.last_conv_idx = None
        for d in range(depth):
            c_out = width * (2 ** d)
            layers.append(nn.Conv2d(c_in, c_out, 3, padding=1, bias=not batchnorm))
            if batchnorm:
                layers.append(nn.BatchNorm2d(c_out))
            layers.append(nn.ReLU())
            self.last_conv_idx = len(layers) - 1      # sortie ReLU du dernier bloc (pour Grad-CAM)
            layers.append(nn.MaxPool2d(2))
            c_in, size = c_out, size // 2
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in * size * size, 64),
            nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def count_params(model):
    return sum(p.numel() for p in model.parameters())
