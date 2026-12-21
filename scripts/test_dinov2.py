
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {DEVICE}")

if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# Load the pretrained DINOv2 ViT-S/14 model.
print("\nLoading DINOv2 model...")

model = torch.hub.load(
    "facebookresearch/dinov2",
    "dinov2_vits14"
)

model.eval()
model.to(DEVICE)

print("Model loaded successfully!")


# Use the same preprocessing for catalog and query images.
preprocess = transforms.Compose([
    transforms.Resize(
        256,
        interpolation=InterpolationMode.BICUBIC
    ),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])


# Load the first product from our catalog.
with open("data/catalog.json", encoding="utf-8") as file:
    products = json.load(file)

product = products[0]

image_path = Path("data") / product["images"][0]

print("\nTesting product:")
print("Article:", product["article"])
print("Title:", product["title"])
print("Image:", image_path)


# Prepare image tensor.
with Image.open(image_path) as image:
    image = image.convert("RGB")
    input_tensor = preprocess(image).unsqueeze(0)

input_tensor = input_tensor.to(DEVICE)


# Extract image embedding.
print("\nExtracting embedding...")

with torch.inference_mode():
    embedding = model(input_tensor)

    embedding = F.normalize(
        embedding.float(),
        p=2,
        dim=1
    )

print("\n========== RESULT ==========")
print("Embedding shape:", embedding.shape)
print("Embedding device:", embedding.device)
print("Embedding norm:", embedding.norm(dim=1).item())
print("First 10 values:", embedding[0, :10].cpu().tolist())
print("============================")

if DEVICE.type == "cuda":
    print(
        "GPU memory allocated:",
        round(
            torch.cuda.memory_allocated() / 1024**2,
            2
        ),
        "MB"
    )

print("\nDINOv2 test completed successfully!")
