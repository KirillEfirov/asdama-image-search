import io

import pytest
import torch
from PIL import Image

from src.embeddings import InvalidImageError, crop_to_object, open_image, patch_colors, resize_to_patches
from src.model import get_device


def encoded(image, image_format, **options):
    buffer = io.BytesIO()
    image.save(buffer, image_format, **options)
    buffer.seek(0)
    return buffer


@pytest.mark.parametrize("image_format", ["JPEG", "PNG", "WEBP"])
def test_supported_formats(image_format):
    image = open_image(encoded(Image.new("RGB", (60, 80)), image_format))
    assert image.mode == "RGB"
    assert image.size == (60, 80)


def test_exif_rotation_is_applied():
    exif = Image.Exif()
    exif[0x0112] = 6  # "rotate 90 degrees to display"
    image = open_image(encoded(Image.new("RGB", (80, 60)), "JPEG", exif=exif))
    assert image.size == (60, 80)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        open_image(tmp_path / "missing.jpg")


def test_not_an_image():
    with pytest.raises(InvalidImageError):
        open_image(io.BytesIO(b"this is not an image"))


def test_truncated_image():
    data = encoded(Image.effect_noise((200, 200), 50), "JPEG").getvalue()
    with pytest.raises(InvalidImageError):
        open_image(io.BytesIO(data[:len(data) // 2]))


def test_unsupported_format():
    with pytest.raises(InvalidImageError):
        open_image(encoded(Image.new("RGB", (60, 60)), "GIF"))


@pytest.mark.parametrize("size", [(10, 10), (40, 900)])
def test_unusable_dimensions(size):
    with pytest.raises(InvalidImageError):
        open_image(encoded(Image.new("RGB", size), "PNG"))


@pytest.mark.parametrize("size", [(750, 1000), (1000, 750), (500, 500), (300, 1400)])
def test_preprocess_keeps_whole_patches(size):
    _, height, width = resize_to_patches(Image.new("RGB", size)).shape
    assert height % 14 == 0 and width % 14 == 0
    assert width / height == pytest.approx(size[0] / size[1], rel=0.05)


def test_cpu_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert get_device("auto").type == "cpu"
    assert get_device("cuda").type == "cpu"


def test_cuda_is_used_when_available(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert get_device("auto").type == "cuda"
    assert get_device("cpu").type == "cpu"


def patch_weights(image, rows, columns):
    """Weights concentrated on the given fraction of the patch grid."""
    _, height, width = resize_to_patches(image).shape
    grid = torch.zeros(height // 14, width // 14)
    grid[slice(*(int(r * grid.shape[0]) for r in rows)),
         slice(*(int(c * grid.shape[1]) for c in columns))] = 1
    return (grid / grid.sum()).flatten()


def test_crop_zooms_in_on_the_object():
    image = Image.new("RGB", (900, 1200), "white")
    image.paste("red", (540, 720, 720, 960))
    cropped = crop_to_object(image, patch_weights(image, (0.6, 0.8), (0.6, 0.8)))
    red = sum(pixel == (255, 0, 0) for pixel in cropped.get_flattened_data())
    assert red > 0.95 * 180 * 240                           # the object is kept
    assert red / (cropped.width * cropped.height) > 0.5     # and fills the crop


def test_crop_stays_inside_the_image():
    image = Image.new("RGB", (900, 1200))
    cropped = crop_to_object(image, patch_weights(image, (0, 0.1), (0, 0.1)))
    assert 0 < cropped.width <= 900 and 0 < cropped.height <= 1200


def test_uniform_attention_keeps_the_image():
    image = Image.new("RGB", (900, 1200))
    assert crop_to_object(image, patch_weights(image, (0, 1), (0, 1))).size == image.size


def test_patch_colors_are_cielab():
    red = torch.zeros(3, 14, 28)
    red[0] = 1
    white = torch.ones(3, 14, 14)
    assert patch_colors(red)[0].tolist() == pytest.approx([53.2, 80.1, 67.2], abs=0.5)
    assert patch_colors(red).shape == (2, 3)
    assert patch_colors(white)[0].tolist() == pytest.approx([100, 0, 0], abs=0.5)
