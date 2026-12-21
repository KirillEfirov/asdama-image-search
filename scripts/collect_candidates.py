
import asyncio
import csv
from pathlib import Path

from playwright.async_api import async_playwright

CATALOG_URL = (
    "https://www.wildberries.ru/catalog/"
    "zdorove/ozdorovlenie/tags/asdama"
)

OUTPUT = Path("data/candidates.csv")

TARGET_PRODUCTS = 160
MAX_SCROLLS = 60
MAX_IDLE_SCROLLS = 8


async def extract_candidates(page):
    return await page.evaluate(
        """() => {
            const products = new Map();

            const cards = document.querySelectorAll(
                'article.product-card[data-nm-id]'
            );

            for (const card of cards) {
                const link = card.querySelector(
                    'a[data-testid="product-card-link"]'
                );

                if (!link) continue;

                const match = link.href.match(
                    /\\/catalog\\/(\\d+)\\/detail\\.aspx/i
                );

                if (!match) continue;

                const article =
                    card.getAttribute("data-nm-id") || match[1];

                const image = card.querySelector("img");

                const title =
                    link.getAttribute("aria-label")?.trim() ||
                    image?.alt?.trim() ||
                    "";

                const previewImage =
                    image?.currentSrc ||
                    image?.src ||
                    image?.getAttribute("data-src") ||
                    "";

                products.set(article, {
                    article,
                    title,
                    url: link.href,
                    preview_image: previewImage
                });
            }

            return Array.from(products.values());
        }"""
    )


async def main():
    candidates = {}
    idle_scrolls = 0

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)

        page = await browser.new_page(
            locale="ru-RU",
            viewport={"width": 1440, "height": 1000}
        )

        print("Opening ASDAMA catalog...")

        await page.goto(
            CATALOG_URL,
            wait_until="domcontentloaded",
            timeout=60000
        )

        await page.locator(
            "article.product-card[data-nm-id]"
        ).first.wait_for(timeout=30000)

        await page.wait_for_timeout(3000)

        for step in range(1, MAX_SCROLLS + 1):
            products = await extract_candidates(page)

            previous_count = len(candidates)

            for product in products:
                candidates[product["article"]] = product

            new_count = len(candidates) - previous_count

            if new_count > 0:
                idle_scrolls = 0
            else:
                idle_scrolls += 1

            metrics = await page.evaluate("""() => ({
                scrollY: Math.round(window.scrollY),
                scrollHeight: document.documentElement.scrollHeight,
                viewportHeight: window.innerHeight,
                visibleCards: document.querySelectorAll(
                    'article.product-card[data-nm-id]'
                ).length
            })""")

            print(
                f"Scroll {step}/{MAX_SCROLLS} | "
                f"New: {new_count} | "
                f"Total: {len(candidates)} | "
                f"DOM cards: {metrics['visibleCards']} | "
                f"Idle: {idle_scrolls}"
            )

            if len(candidates) >= TARGET_PRODUCTS:
                print("Target product count reached.")
                break

            if idle_scrolls >= MAX_IDLE_SCROLLS:
                print("No new products after several scrolls.")
                break

            # Scroll down gradually to trigger lazy loading.
            await page.evaluate(
                """() => window.scrollBy(
                    0,
                    Math.floor(window.innerHeight * 0.8)
                )"""
            )

            await page.wait_for_timeout(2000)

        await browser.close()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "include",
                "article",
                "title",
                "url",
                "preview_image"
            ]
        )

        writer.writeheader()

        for product in candidates.values():
            writer.writerow({
                "include": "",
                **product
            })

    missing_titles = sum(
        not product["title"]
        for product in candidates.values()
    )

    missing_images = sum(
        not product["preview_image"]
        for product in candidates.values()
    )

    print("\n========== SUMMARY ==========")
    print(f"Total products: {len(candidates)}")
    print(f"Missing titles: {missing_titles}")
    print(f"Missing images: {missing_images}")
    print(f"CSV file: {OUTPUT}")
    print("=============================")


if __name__ == "__main__":
    asyncio.run(main())
