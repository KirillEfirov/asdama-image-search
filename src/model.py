
import torch

import config


MODEL_NAME = "dinov2_vits14"
EMBEDDING_DIM = 384
PATCH_SIZE = 14


def get_device(preference=None):
    """Select CUDA when available, otherwise CPU."""
    preference = preference or config.DEVICE

    if preference == "auto":
        preference = "cuda" if torch.cuda.is_available() else "cpu"
    elif preference.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA is not available, falling back to CPU.")
        preference = "cpu"

    return torch.device(preference)


def load_model(device=None):
    """Load pretrained DINOv2 ViT-S/14."""

    if device is None:
        device = get_device()

    print(f"Loading {MODEL_NAME}...")
    print(f"Device: {device}")

    model = torch.hub.load(
        "facebookresearch/dinov2",
        MODEL_NAME
    )

    model.eval()
    model.to(device)

    print("Model loaded.")

    return model
