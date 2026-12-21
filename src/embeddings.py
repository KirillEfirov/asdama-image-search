"""Image validation and DINOv2 patch features."""

import math
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision.transforms.functional import normalize, to_tensor

import config
from src.model import PATCH_SIZE

ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")
MIN_SIDE = 32
MAX_ASPECT_RATIO = 5


class InvalidImageError(ValueError):
    """The file is not an image this application can process."""


class Features(NamedTuple):
    patches: torch.Tensor  # (N, 384), L2-normalized patch embeddings
    weights: torch.Tensor  # (N,), attention to each patch, sums to 1
    colors: torch.Tensor   # (N, 3), mean CIELAB colour of each patch


def open_image(source):
    """Open a path or file object as an upright RGB image."""

    if isinstance(source, (str, Path)) and not Path(source).is_file():
        raise FileNotFoundError(f"Image not found: {source}")

    try:
        with Image.open(source, formats=ALLOWED_FORMATS) as image:
            # Phones store rotation in EXIF instead of rotating the pixels.
            image = ImageOps.exif_transpose(image).convert("RGB")
    except UnidentifiedImageError as error:
        raise InvalidImageError("Not a JPG, PNG or WebP image") from error
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
        raise InvalidImageError(f"Damaged or unsupported image: {error}") from error

    if min(image.size) < MIN_SIDE:
        raise InvalidImageError(f"Image is too small: {image.size}")
    if max(image.size) > MAX_ASPECT_RATIO * min(image.size):
        raise InvalidImageError(f"Image is too elongated: {image.size}")

    return image


def resize_to_patches(image, area=config.IMAGE_AREA):
    """Resize the whole image (no crop) to about `area` pixels, as (3, H, W)."""

    scale = math.sqrt(area / (image.width * image.height))
    width, height = (
        max(1, round(side * scale / PATCH_SIZE)) * PATCH_SIZE
        for side in image.size
    )
    return to_tensor(image.resize((width, height), Image.Resampling.BICUBIC))


def patch_colors(pixels):
    """Mean CIELAB colour of every patch; `pixels` is (3, H, W) sRGB in 0..1."""

    rgb = F.avg_pool2d(pixels[None], PATCH_SIZE)[0].flatten(1).T
    linear = torch.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    to_xyz = linear.new_tensor([
        [0.4124, 0.3576, 0.1805],
        [0.2126, 0.7152, 0.0722],
        [0.0193, 0.1192, 0.9505],
    ]) / linear.new_tensor([[0.9505], [1.0], [1.089]])
    x, y, z = (
        torch.where(v > 0.008856, v.clamp(min=1e-6) ** (1 / 3), 7.787 * v + 16 / 116)
        for v in (linear @ to_xyz.T).T
    )

    return torch.stack([116 * y - 16, 500 * (x - y), 200 * (y - z)], dim=1)


@torch.inference_mode()
def extract_patch_features(model, image, device):
    """
    Return Features for one RGB image.

    The weights show how much the CLS token attends to each patch: high on the
    main object, low on the background.
    """

    attention = model.blocks[-1].attn
    captured = {}
    hook = attention.qkv.register_forward_hook(
        lambda module, args, output: captured.update(qkv=output)
    )
    try:
        pixels = resize_to_patches(image).to(device)
        tensor = normalize(
            pixels, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
        ).unsqueeze(0)
        patches = model.forward_features(tensor)["x_norm_patchtokens"][0]
    finally:
        hook.remove()

    heads = attention.num_heads
    tokens, channels = captured["qkv"].shape[1], captured["qkv"].shape[2] // 3
    qkv = captured["qkv"].reshape(tokens, 3, heads, channels // heads)
    cls_query, keys = qkv[0, 0], qkv[:, 1]
    scores = torch.einsum("hd,nhd->hn", cls_query, keys)
    scores = (scores / math.sqrt(channels // heads)).softmax(-1).mean(0)[1:]

    patches = F.normalize(patches.float(), dim=1)
    weights = scores.float() / scores.sum()

    if not (torch.isfinite(patches).all() and torch.isfinite(weights).all()):
        raise ValueError("Features contain invalid values")

    return Features(patches, weights, patch_colors(pixels))


def crop_to_object(image, weights, spread=config.ZOOM_SPREAD):
    """
    Crop the image to the region DINOv2 attends to.

    `weights` are the patch weights of the whole image. The box is the
    attention centre +/- `spread` standard deviations along each axis.
    """

    _, height, width = resize_to_patches(image).shape
    grid = weights.reshape(height // PATCH_SIZE, width // PATCH_SIZE)
    grid = torch.where(grid > grid.mean(), grid, 0)  # drop faint background
    if grid.sum() == 0:
        return image

    def bounds(profile, size):
        position = (torch.arange(len(profile), device=profile.device) + 0.5) / len(profile)
        profile = profile / profile.sum()
        centre = (profile * position).sum()
        deviation = (profile * (position - centre) ** 2).sum().sqrt()
        return centre.item() * size, max(spread * deviation.item(), 0.1) * size

    x, half_width = bounds(grid.sum(0), image.width)
    y, half_height = bounds(grid.sum(1), image.height)
    # Keep the box from becoming too narrow for elongated toys.
    shortest = max(half_width, half_height) / 2.5
    half_width, half_height = max(half_width, shortest), max(half_height, shortest)

    return image.crop((
        int(max(0, x - half_width)),
        int(max(0, y - half_height)),
        int(min(image.width, x + half_width)),
        int(min(image.height, y + half_height)),
    ))
