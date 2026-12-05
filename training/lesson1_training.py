from PIL import Image
from torchvision import transforms

# 1. Make a fake grey 500x400 image (pixel brightness = 120 out of 255)
fake_xray = Image.new("RGB", (500, 400), color=(120, 120, 120))

# 2. Define the 2 steps to prepare any image for ResNet18
prepare_image = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# 3. Run those steps on our fake image
image_tensor = prepare_image(fake_xray)

# 4. Print what PyTorch actually sees
print("Shape:", image_tensor.shape)
print("Min value:", image_tensor.min())
print("Max value:", image_tensor.max())