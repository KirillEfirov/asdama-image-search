"""All tunable settings in one place."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CATALOG_PATH = DATA_DIR / "catalog.json"
# Photos offered as one-click examples in the web interface.
DEMO_DIR = DATA_DIR / "demo_photos"

# "auto" = CUDA when available, otherwise CPU. Force with ASDAMA_DEVICE=cpu.
DEVICE = os.environ.get("ASDAMA_DEVICE", "auto")

# --- Features (rebuild the index after changing these) ---------------------
# Images are resized to about this many pixels, keeping the aspect ratio.
IMAGE_AREA = 336 * 448
# Catalog photos indexed per product (the cover comes first, then the gallery).
REFERENCE_PHOTOS = 3
# Patches kept per catalog photo: those DINOv2 attends to most (the toy, not
# the advertising text and background). 192 = 25% of a 3:4 photo.
REFERENCE_PATCHES = 192

# --- Query zoom (no rebuild needed) ----------------------------------------
# The query is cropped to the attention centre +/- this many standard
# deviations, so that a toy that is small in the frame fills the image.
ZOOM_SPREAD = 2.0

# --- Colour (no rebuild needed) -------------------------------------------
# DINOv2 mostly compares shape. These penalties for the colour and lightness
# difference of matched patches separate toys that differ only in colouring.
COLOR_PENALTY = 0.2
LIGHTNESS_PENALTY = 0.1  # lower: brightness also depends on the lighting

# --- Decision thresholds (no rebuild needed) -------------------------------
# evidence = similarity + margin, where margin = top-1 minus top-2 similarity.
# Chosen on the 51 labelled photos in test_cases.csv; see README, "Thresholds".
FOUND_EVIDENCE = 0.65       # at or above: FOUND (if the margin is also enough)
NOT_FOUND_EVIDENCE = 0.54   # below: NOT_FOUND (unless the margin is clear)
# The lead over the second product that counts as clear. FOUND requires it, and
# a product with such a lead is at worst AMBIGUOUS, never NOT_FOUND.
CLEAR_MARGIN = 0.07

TOP_K = 3
