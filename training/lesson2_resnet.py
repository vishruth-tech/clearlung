import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# 1. Load pretrained ResNet18 (first run downloads ~45 MB once)
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
print("Original final layer:", model.fc)

# 2. Swap the 1000-class head for a 2-class head (Normal vs Pneumonia)
model.fc = nn.Linear(in_features=512, out_features=2)
print("New final layer:", model.fc)

# 3. Switch model to testing/prediction mode
model.eval()

# 4. Create and prepare a fake image (just like Lesson 1)
fake_xray = Image.new("RGB", (500, 400), color=(120, 120, 120))
prepare_image = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])
image_tensor = prepare_image(fake_xray)

# 5. Add the batch dimension: [3, 224, 224] -> [1, 3, 224, 224]
batch = image_tensor.unsqueeze(0)

# 6. Run the image through ResNet18
with torch.no_grad():
    scores = model(batch)

print("Batch shape:", batch.shape)
print("Raw output scores:", scores)
probs = torch.softmax(scores, dim=1)
print("Probabilities:", probs)