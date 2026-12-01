"""CNN architectures operating on (1, freq, time) log-spectrograms.

All models output a single logit: positive = bonafide, negative = spoof.

  cnn      - plain 4-block CNN (the main model in the proposal)
  lcnn     - light CNN with Max-Feature-Map activations, the classic ASVspoof
             anti-spoofing baseline architecture (good comparison point)
  resnet18 - ImageNet-pretrained ResNet-18 (transfer learning), spectrogram
             repeated to 3 channels
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(cin, cout, pool=(2, 2), dropout=0.0):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(pool),
        nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
    )


class SpecCNN(nn.Module):
    def __init__(self, channels=(32, 64, 128, 256), dropout=0.1):
        super().__init__()
        layers, cin = [], 1
        for c in channels:
            layers.append(conv_block(cin, c, dropout=dropout))
            cin = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(cin * 2, 1))

    def forward(self, x):
        h = self.features(x)
        # mean + max pooling over (freq, time) keeps both average and peak artifact evidence
        h = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
        return self.head(h).squeeze(1)


class MFM(nn.Module):
    """Max-Feature-Map: split channels in half and take the element-wise max."""
    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return torch.max(a, b)


def mfm_conv(cin, cout, k, s=1, p=0):
    return nn.Sequential(nn.Conv2d(cin, 2 * cout, k, s, p), MFM())


class LCNN(nn.Module):
    def __init__(self, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            mfm_conv(1, 32, 5, 1, 2), nn.MaxPool2d(2),
            mfm_conv(32, 32, 1), nn.BatchNorm2d(32),
            mfm_conv(32, 48, 3, 1, 1), nn.MaxPool2d(2), nn.BatchNorm2d(48),
            mfm_conv(48, 48, 1), nn.BatchNorm2d(48),
            mfm_conv(48, 64, 3, 1, 1), nn.MaxPool2d(2),
            mfm_conv(64, 64, 1), nn.BatchNorm2d(64),
            mfm_conv(64, 32, 3, 1, 1), nn.BatchNorm2d(32),
            mfm_conv(32, 32, 1), nn.BatchNorm2d(32),
            mfm_conv(32, 32, 3, 1, 1), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(64, 80), MFM1d(), nn.Linear(40, 1))

    def forward(self, x):
        h = self.features(x)
        h = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
        return self.head(h).squeeze(1)


class MFM1d(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return torch.max(a, b)


class ResNet18Spec(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.net = resnet18(weights=weights)
        self.net.fc = nn.Linear(self.net.fc.in_features, 1)

    def forward(self, x):
        return self.net(x.repeat(1, 3, 1, 1)).squeeze(1)


def build_model(name, pretrained=True):
    if name == "cnn":
        return SpecCNN()
    if name == "lcnn":
        return LCNN()
    if name == "resnet18":
        return ResNet18Spec(pretrained=pretrained)
    raise ValueError(f"unknown model '{name}'")


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
