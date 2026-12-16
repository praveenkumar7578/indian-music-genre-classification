import json
import time
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn as nn


class PredictionError(Exception):
    """An audio file could not be used for prediction."""


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        return self.net(x)


class GenreCNN(nn.Module):
    def __init__(self, n_classes, dropout=0.3):
        super().__init__()
        widths = (32, 64, 128, 256)
        channels = (1,) + widths
        self.features = nn.Sequential(
            *[ConvBlock(channels[i], channels[i + 1])
              for i in range(len(widths))]
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(widths[-1], n_classes))

    def forward(self, x):
        x = self.features(x)
        x = x.mean(dim=(2, 3))
        return self.head(x)


def build_model(cfg, n_classes):
    arch = cfg["arch"]
    dropout = float(cfg.get("dropout", 0.3))

    if arch == "cnn":
        return GenreCNN(n_classes=n_classes, dropout=dropout)

    if arch == "resnet18":
        # Training replaced the first conv and final fc after constructing ResNet-18.
        # No pretrained download is needed at inference; checkpoint weights overwrite it.
        from torchvision.models import resnet18
        model = resnet18(weights=None)
        old = model.conv1
        model.conv1 = nn.Conv2d(
            1, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False
        )
        model.fc = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(model.fc.in_features, n_classes)
        )
        return model

    raise ValueError(f"Unsupported model architecture in checkpoint: {arch}")


class GenrePredictor:
    def __init__(self, checkpoint_path, config_path):
        self.checkpoint_path = Path(checkpoint_path)
        self.config_path = Path(config_path)

        if not self.checkpoint_path.is_file() or not self.config_path.is_file():
            raise RuntimeError(
                "Model export is missing. Copy best_model.pt and config.json "
                "from the Colab export/ folder into this project's export/ folder."
            )

        with self.config_path.open("r", encoding="utf-8") as f:
            self.config = json.load(f)

        self.device = torch.device("cpu")
        # Checkpoints produced by the supplied notebook contain model, cfg,
        # classes, band_mean and band_std.
        checkpoint = torch.load(
            self.checkpoint_path, map_location=self.device, weights_only=False
        )
        self.classes = checkpoint["classes"]
        self.cfg = checkpoint["cfg"]
        self.sr = int(self.config["sr"])
        self.n_fft = int(self.config["n_fft"])
        self.hop = int(self.config["hop"])
        self.n_mels = int(self.config["n_mels"])
        self.crop_frames = int(self.config["crop_frames"])
        self.n_frames = 1290
        self.n_crops = self.n_frames // self.crop_frames
        self.mean = torch.tensor(
            checkpoint["band_mean"], dtype=torch.float32
        ).view(1, 1, self.n_mels, 1)
        self.std = torch.tensor(
            checkpoint["band_std"], dtype=torch.float32
        ).view(1, 1, self.n_mels, 1)

        self.model = build_model(self.cfg, len(self.classes)).to(self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()

    def _features(self, audio_path):
        try:
            waveform, _ = librosa.load(
                str(audio_path), sr=self.sr, mono=True, duration=30
            )
        except Exception as exc:
            raise PredictionError(
                "Could not decode this audio file. Try a valid WAV or MP3 file."
            ) from exc

        if waveform.size == 0:
            raise PredictionError("The audio file is empty.")
        if float(np.max(np.abs(waveform))) < 1e-3:
            raise PredictionError("The audio is silent or too quiet to classify.")
        if len(waveform) < self.sr * 10:
            raise PredictionError("Audio must be at least 10 seconds long.")

        waveform = librosa.util.fix_length(waveform, size=self.sr * 30)
        mel = librosa.feature.melspectrogram(
            y=waveform,
            sr=self.sr,
            n_fft=self.n_fft,
            hop_length=self.hop,
            n_mels=self.n_mels,
        )
        logmel = librosa.power_to_db(mel, ref=1.0, top_db=80.0)
        logmel = logmel[:, :self.n_frames]

        if logmel.shape != (self.n_mels, self.n_frames):
            raise PredictionError(
                f"Unexpected audio feature shape {logmel.shape}; expected "
                f"({self.n_mels}, {self.n_frames})."
            )
        return torch.from_numpy(logmel.astype(np.float32))

    @torch.inference_mode()
    def predict(self, audio_path):
        start = time.perf_counter()
        features = self._features(audio_path)

        # Same evaluation recipe as the notebook:
        # 10 consecutive non-overlapping 128-frame crops; average crop logits.
        crops = features[:, :self.n_crops * self.crop_frames]
        crops = crops.reshape(
            self.n_mels, self.n_crops, self.crop_frames
        ).permute(1, 0, 2).unsqueeze(1)

        batch = (crops - self.mean) / self.std
        logits = self.model(batch.to(self.device))
        clip_logits = logits.mean(dim=0, keepdim=True)
        probabilities = torch.softmax(clip_logits, dim=1)[0].cpu().numpy()

        order = np.argsort(probabilities)[::-1]
        best_index = int(order[0])
        elapsed_ms = (time.perf_counter() - start) * 1000

        return {
            "genre": self.classes[best_index],
            "confidence": float(probabilities[best_index]),
            "probabilities": [
                {"genre": self.classes[int(i)], "probability": float(probabilities[i])}
                for i in order
            ],
            "elapsed_ms": elapsed_ms,
        }
