
import argparse
import asyncio
import csv
import json

from pathlib import Path
from urllib.parse import urlsplit

from playwright.async_api import async_playwright


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

INPUT = DATA_DIR / "selected_products.csv"
IMAGE_DIR = DATA_DIR / "catalog_images"


def detect_extension(body, content_type, url):
    """Determine image extension using its actual content."""

    if body.startswith(b"\xff\xd8\xff"):
        return ".jpg"

    if body.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"

    if body[:4] == b"RIFF" and body[8:12] == b"WEBP":
        return ".webp"

    if body.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"

    if "image/webp" in content_type:
        return ".webp"

    if "image/png" in content_type:
        return ".png"

    if "image/jpeg" in content_type:
        return ".jpg"

    suffix = Path(urlsplit(url).path).suffix.lower()

    if suffix in (".jpg", ".jpeg", ".png", ".webp", ".gif"):
        return suffix

    if content_type.startswith("image/"):
        return ".img"

    raise ValueError(
        f"Downloaded content is not recognized as an image: "
        f"{content_type}"
    )


async def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Download only the first N products"
    )

    args = parser.parse_args()

    with INPUT.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:
        products = list(csv.DictReader(file))

    if not products:
        raise RuntimeError("Selected products CSV is empty")

    if args.limit:
        products = products[:args.limit]

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    catalog = []
    failures = []

    async with async_playwright() as p:
        request = await p.request.new_context(
            extra_http_headers={
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) "
                    "AppleWebKit/537.36 "
                    "(KHTML, like Gecko) "
                    "Chrome/131.0.0.0 Safari/537.36"
                ),
                "Referer": "https://www.wildberries.ru/",
            },
            timeout=30000,
        )

        try:
            for index, product in enumerate(products, 1):
                article = product["article"].strip()
                title = product["title"].strip()
                product_url = product["url"].strip()
                image_url = product["preview_image"].strip()

                print(
                    f"[{index}/{len(products)}] "
                    f"{article} | {title}"
                )

                try:
                    if not article.isdigit():
                        raise ValueError("Invalid article number")

                    if not all([title, product_url, image_url]):
                        raise ValueError("Missing product data")

                    response = await request.get(image_url)

                    if not response.ok:
                        raise RuntimeError(
                            f"HTTP status: {response.status}"
                        )

                    body = await response.body()

                    content_type = response.headers.get(
                        "content-type", ""
                    )

                    extension = detect_extension(
                        body,
                        content_type,
                        image_url
                    )

                    filename = f"{article}{extension}"
                    image_path = IMAGE_DIR / filename

                    image_path.write_bytes(body)

                    relative_path = (
                        Path("catalog_images") / filename
                    )

                    catalog.append({
                        "article": article,
                        "title": title,
                        "url": product_url,
                        "images": [
                            relative_path.as_posix()
                        ],
                        "source_image_url": image_url
                    })

                    print(f"  Downloaded: {filename}")

                except Exception as error:
                    print(f"  FAILED: {error}")

                    failures.append({
                        "article": article,
                        "title": title,
                        "error": str(error)
                    })

                await asyncio.sleep(0.7)

        finally:
            await request.dispose()

    if args.limit:
        output = DATA_DIR / "catalog_preview.json"
    else:
        output = DATA_DIR / "catalog.json"

    output.write_text(
        json.dumps(
            catalog,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    failure_output = DATA_DIR / "failed_downloads.csv"

    with failure_output.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["article", "title", "error"]
        )

        writer.writeheader()
        writer.writerows(failures)

    print("\n========== SUMMARY ==========")
    print(f"Selected: {len(products)}")
    print(f"Downloaded: {len(catalog)}")
    print(f"Failed: {len(failures)}")
    print(f"Catalog: {output}")
    print(f"Images: {IMAGE_DIR}")
    print("=============================")


if __name__ == "__main__":
    asyncio.run(main())
