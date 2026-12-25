
import torch
import torch.nn as nn
import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


# ==============================
# CNN Architecture
# ==============================

class TunableCNN(nn.Module):

    def __init__(self, dropout=0.3, conv_layers=3):
        super().__init__()

        layers = [
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        ]

        if conv_layers == 3:
            layers.extend([
                nn.Conv2d(64, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU()
            ])
            channels = 128
        else:
            channels = 64

        self.features = nn.Sequential(*layers)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# ==============================
# RNN Architecture
# ==============================

class TunableRNN(nn.Module):

    def __init__(
        self,
        hidden_size=256,
        num_layers=2,
        dropout=0.3
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=28,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        x = x.squeeze(1)

        out, _ = self.lstm(x)

        x = out[:, -1, :]

        return self.classifier(x)


# ==============================
# Load Trained Models
# ==============================

def load_models():

    device = torch.device("cpu")

    models_dir = BASE_DIR / "models"

    with open(models_dir / "model_config.json") as f:
        config = json.load(f)

    cnn = TunableCNN(
        dropout=config["CNN"]["dropout"],
        conv_layers=config["CNN"]["conv_layers"]
    )

    rnn = TunableRNN(
        hidden_size=config["RNN"]["hidden_size"],
        num_layers=config["RNN"]["num_layers"],
        dropout=config["RNN"]["dropout"]
    )

    cnn.load_state_dict(
        torch.load(
            models_dir / "final_cnn.pth",
            map_location=device,
            weights_only=True
        )
    )

    rnn.load_state_dict(
        torch.load(
            models_dir / "final_rnn.pth",
            map_location=device,
            weights_only=True
        )
    )

    cnn = cnn.to(device)
    rnn = rnn.to(device)

    cnn.eval()
    rnn.eval()

    return cnn, rnn, config
