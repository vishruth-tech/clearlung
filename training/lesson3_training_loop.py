import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# 1. Load pretrained ResNet18 and FREEZE its existing brain
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
for param in model.parameters():
    param.requires_grad = False

# 2. Replace the final layer (new layers are automatically unfrozen & trainable)
model.fc = nn.Linear(in_features=512, out_features=2)

# 3. Create 2 fake images: dark (label 0) and bright (label 1)
to_tensor = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])
img_normal = to_tensor(Image.new("RGB", (224, 224), color=(30, 30, 30)))
img_pneumonia = to_tensor(Image.new("RGB", (224, 224), color=(220, 220, 220)))

batch = torch.stack([img_normal, img_pneumonia])  # shape: [2, 3, 224, 224]
labels = torch.tensor([0, 1])                     # answer key: 0 and 1

# 4. Set up the grader (loss) and weight adjuster (optimizer)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.01)

# 5. Train for 15 rounds (epochs)
model.train()
for epoch in range(1, 16):
    optimizer.zero_grad()            # Step 1: reset old math
    scores = model(batch)            # Step 2: make a guess
    loss = loss_fn(scores, labels)   # Step 3: measure error
    loss.backward()                  # Step 4: compute how to fix weights
    optimizer.step()                 # Step 5: update weights

    probs = torch.softmax(scores, dim=1)
    print(f"Epoch {epoch:2d} | Loss: {loss.item():.4f} | Normal guess: {probs[0][0]:.2f} | Pneumonia guess: {probs[1][1]:.2f}")
    torch.save(model.state_dict(), "training/fake_model.pth")
    print("Saved weights to training/fake_model.pth")