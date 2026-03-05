"""
models.py — Modellarkitekturer för kinesisk handskriftsigenkänning (OCR)

Dataset: CASIA Offline Handwritten Chinese Character Database
- 7 330 klasser (6 763 kinesiska tecken + 171 alfanumeriska/symboler)
- 1 020 skribenter
- PNG-bilder

Tre modeller med ökande komplexitet:
1. SoftmaxBaseline — Softmax regression (linjär baseline)
2. FullyConnectedNN — Fullt kopplat neuralt nätverk med ReLU
3. HandwritingCNN — Convolutional Neural Network

Användning:
    from models import SoftmaxBaseline, FullyConnectedNN, HandwritingCNN

    model = HandwritingCNN(num_classes=7330, input_size=64)
    model = model.to(device)
"""

import torch
import torch.nn as nn


# =============================================================================
# 1. Softmax Regression (Baseline)
# =============================================================================

class SoftmaxBaseline(nn.Module):
    """
    Linjär softmax-klassificerare.
    Plattar ut bilden och kör direkt genom ett linjärt lager → softmax.
    Bra som baseline men ignorerar spatial struktur.

    Parametrar:
        num_classes: antal teckenklasser (default 7330)
        input_size:  bildstorlek i pixlar, antar kvadratisk (default 64)
    """

    def __init__(self, num_classes=7330, input_size=64):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(input_size * input_size, num_classes)

    def forward(self, x):
        x = self.flatten(x)
        return self.linear(x)


# =============================================================================
# 2. Fullt kopplat neuralt nätverk
# =============================================================================

class FullyConnectedNN(nn.Module):
    """
    Två dolda lager med ReLU-aktivering och dropout.
    Steg upp från softmax men utnyttjar fortfarande inte spatial info.

    Arkitektur:
        Input → 512 → ReLU → Dropout → 256 → ReLU → Dropout → num_classes

    Parametrar:
        num_classes: antal teckenklasser (default 7330)
        input_size:  bildstorlek i pixlar (default 64)
        dropout:     dropout-sannolikhet (default 0.3)
    """

    def __init__(self, num_classes=7330, input_size=64, dropout=0.3):
        super().__init__()
        flat_dim = input_size * input_size

        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# =============================================================================
# 3. CNN — Convolutional Neural Network
# =============================================================================

class HandwritingCNN(nn.Module):
    """
    CNN designad för handskrivna kinesiska tecken.

    Tre konvolutionsblock (conv → batch norm → ReLU → max pool)
    följt av fullt kopplade lager med dropout.

    Kinesiska tecken har hierarkisk struktur (streck → radikaler → tecken)
    som CNN:s konvolutionslager kan fånga på olika abstraktionsnivåer.

    Arkitektur:
        Conv2d(1, 32)  → BN → ReLU → MaxPool  (fångar grundläggande streck)
        Conv2d(32, 64) → BN → ReLU → MaxPool  (fångar stroke-kombinationer)
        Conv2d(64, 128) → BN → ReLU → MaxPool (fångar radikaler/delstrukturer)
        Flatten → 256 → ReLU → Dropout → num_classes

    Parametrar:
        num_classes: antal teckenklasser (default 7330)
        input_size:  bildstorlek i pixlar (default 64)
        dropout:     dropout-sannolikhet (default 0.5)
    """

    def __init__(self, num_classes=7330, input_size=64, dropout=0.5):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1: grundläggande streckigenkänning
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 2: stroke-kombinationer
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 3: radikaler och delstrukturer
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        # Beräkna feature map-storlek efter pooling (3 gånger halvering)
        feat_size = input_size // (2 ** 3)  # 64 → 8, 128 → 16

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * feat_size * feat_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# =============================================================================
# Hjälpfunktioner
# =============================================================================

def get_device():
    """Returnerar bästa tillgängliga device: CUDA > MPS (Apple Silicon) > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model):
    """Räknar antal träningsbara parametrar i modellen."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(model_name="cnn", num_classes=7330, input_size=64):
    """
    Factory-funktion för att bygga modell efter namn.

    Args:
        model_name: 'softmax', 'fc', eller 'cnn'
        num_classes: antal output-klasser
        input_size: bildstorlek (pixlar, kvadratisk)

    Returns:
        Initierad modell på bästa device
    """
    device = get_device()

    models = {
        "softmax": SoftmaxBaseline,
        "fc": FullyConnectedNN,
        "cnn": HandwritingCNN,
    }

    if model_name not in models:
        raise ValueError(f"Okänd modell: {model_name}. Välj mellan: {list(models.keys())}")

    model = models[model_name](num_classes=num_classes, input_size=input_size)
    model = model.to(device)

    print(f"Modell:      {model_name}")
    print(f"Device:      {device}")
    print(f"Parametrar:  {count_parameters(model):,}")
    print(f"Klasser:     {num_classes}")
    print(f"Input:       {input_size}x{input_size} gråskala")

    return model


# =============================================================================
# Snabbtest
# =============================================================================

if __name__ == "__main__":
    device = get_device()
    print(f"Device: {device}\n")

    # Simulera en batch: 8 gråskalebilder, 64x64
    dummy = torch.randn(8, 1, 64, 64).to(device)

    for name in ["softmax", "fc", "cnn"]:
        print(f"{'='*50}")
        model = build_model(name)
        output = model(dummy)
        print(f"Output shape: {output.shape}")  # Bör vara [8, 7330]
        print()
