import os
from pathlib import Path
import numpy as np

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# 1. Settings (can be overridden later in Docker)
MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/best_finetuned.pth"))
THRESHOLD = float(os.getenv("THRESHOLD", "0.5"))

# 2. Exact preprocessing from Colab training/validation
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def load_model():
    """Build an empty ResNet18 (2 classes) and load our trained weights onto CPU."""
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(in_features=512, out_features=2)

    if os.getenv("ALLOW_RANDOM_WEIGHTS") != "1":
        state_dict = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
    model.eval()
    return model

# Load ONCE when the server starts
model = load_model()

def looks_like_xray(image: Image.Image, max_gap: float = 8.0) -> bool:
    """Return True if the image is nearly grayscale (low RGB channel gap)."""
    small = image.convert("RGB").resize((64, 64))
    arr = np.asarray(small, dtype=float)
    gap = np.abs(arr[..., 0] - arr[..., 1]).mean() + np.abs(arr[..., 1] - arr[..., 2]).mean()
    return bool(gap < max_gap)

def predict_image(image: Image.Image) -> dict:
    """Convert a PIL image to a tensor and return NORMAL/PNEUMONIA + probabilities."""
    rgb_image = image.convert("RGB")
    tensor = preprocess(rgb_image).unsqueeze(0)  # [1, 3, 224, 224]

    with torch.no_grad():
        scores = model(tensor)
        probs = torch.softmax(scores, dim=1)

    p_normal = float(probs[0][0])
    p_pneumonia = float(probs[0][1])

    if p_pneumonia >= THRESHOLD:
        label = "PNEUMONIA"
        confidence = p_pneumonia
    else:
        label = "NORMAL"
        confidence = p_normal

    return {
        "label": label,
        "confidence": round(confidence, 4),
        "p_pneumonia": round(p_pneumonia, 4),
    }