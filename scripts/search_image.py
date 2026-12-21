"""Search the catalog from the command line."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.classifier import classify
from src.embeddings import InvalidImageError, open_image
from src.model import get_device, load_model
from src.search import load_index, search_image


def main():
    parser = argparse.ArgumentParser(description="Find ASDAMA products by image")
    parser.add_argument("image", help="Path to the query image")
    args = parser.parse_args()

    try:
        image = open_image(args.image)
    except (FileNotFoundError, InvalidImageError) as error:
        parser.error(str(error))

    device = get_device()
    index = load_index(device=device)
    model = load_model(device)

    candidates = search_image(image, model, device, index)
    decision = classify(candidates)

    print(f"\nResult: {decision.status}")
    print(f"Best similarity: {decision.similarity:.4f}, margin: {decision.margin:.4f}")
    print("\nNearest products (for diagnostics):")
    for index, item in enumerate(candidates, 1):
        print(f"#{index} {item['similarity']:.4f} {item['article']} {item['title']}")
        print(f"   {item['url']}")


if __name__ == "__main__":
    main()
