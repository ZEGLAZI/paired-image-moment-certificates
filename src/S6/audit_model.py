"""Inference with the released three-stage CifarNet classifier."""
import hashlib
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn

MODEL_URL = ("https://raw.githubusercontent.com/kaifbaig/CifarNet/"
             "5a4bb1f773603649bf2456b9a052db7aa66ee271/model/cifar10_cnn_model.pt")
MODEL_SHA = "a76b45e5320176b73aa2942adee05165e8bacd37a9482d9d5b573bb3128d5ec5"


def model_file(folder):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "cifar10_cnn_model.pt"
    if not path.exists():
        temporary = path.with_suffix(".part")
        with urllib.request.urlopen(MODEL_URL, timeout=120) as conn, temporary.open("wb") as target:
            shutil.copyfileobj(conn, target)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != MODEL_SHA:
            raise ValueError("Unexpected checkpoint digest")
        temporary.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_SHA:
        raise ValueError("Unexpected checkpoint digest")
    return path


class CifarNet(nn.Module):
    def __init__(self, path, dtype):
        super().__init__()
        archive = torch.load(path, weights_only=True, map_location="cpu")
        params = archive["best_params"]
        conv = []
        for channels_in, channels_out in ((3, 32), (32, 64), (64, 128)):
            conv.extend((nn.Conv2d(channels_in, channels_out, 3, padding=1),
                         nn.BatchNorm2d(channels_out), nn.ReLU(), nn.MaxPool2d(2)))
        self.features = nn.Sequential(*conv)
        width = params["fc_size"]
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(2048, width),
                                        nn.BatchNorm1d(width), nn.ReLU(),
                                        nn.Dropout(params["dropout_rate"]), nn.Linear(width, 10))
        self.load_state_dict(archive["model_state_dict"], strict=True)
        self.to(dtype=dtype, memory_format=torch.channels_last)
        self.eval()
        self.dtype = dtype

    def forward(self, x):
        return self.classifier(self.features(x))

    @torch.inference_mode()
    def scores(self, images):
        result = []
        for start in range(0, len(images), 64):
            batch = np.ascontiguousarray(images[start:start+64])
            x = torch.from_numpy(batch).permute(0, 3, 1, 2).to(dtype=self.dtype)
            x = (x / 255.0 - 0.5) / 0.5
            result.append(self(x).cpu().numpy())
        return np.concatenate(result)
