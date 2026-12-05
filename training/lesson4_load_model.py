import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# 1. Build the same empty skeleton (2 classes)
model = models.resnet18(weights=None)
model.fc = nn.Linear(in_features=512, out_features=2)

# 2. Load the saved weights onto CPU and switch to prediction mode
saved_weights = torch.load("training/fake_model.pth", map_location="cpu", weights_only=True)
model.load_state_dict(saved_weights)
model.eval()

# 3. Prepare 1 new dark image ("fake normal") and 1 new bright image ("fake pneumonia")
to_tensor = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])
test_dark = to_tensor(Image.new("RGB", (500, 400), color=(30, 30, 30))).unsqueeze(0)
test_bright = to_tensor(Image.new("RGB", (500, 400), color=(220, 220, 220))).unsqueeze(0)

# 4. Predict instantly with NO training!
with torch.no_grad():
    dark_probs = torch.softmax(model(test_dark), dim=1)
    bright_probs = torch.softmax(model(test_bright), dim=1)

print("Dark image   [Normal, Pneumonia]:", dark_probs)
print("Bright image [Normal, Pneumonia]:", bright_probs)