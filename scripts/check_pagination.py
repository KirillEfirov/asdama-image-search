
import asyncio
from playwright.async_api import async_playwright

BASE_URL = (
    "https://www.wildberries.ru/catalog/"
    "zdorove/ozdorovlenie/tags/asdama"
)


async def get_products(page):
    return await page.locator(
        "article.product-card[data-nm-id]"
    ).evaluate_all(
        """cards => cards.slice(0, 5).map(card => ({
            article: card.getAttribute("data-nm-id"),
            title: card.querySelector(
                'a[data-testid="product-card-link"]'
            )?.getAttribute("aria-label")
        }))"""
    )


async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)

        page = await browser.new_page(
            locale="ru-RU",
            viewport={"width": 1440, "height": 1000}
        )

        print("\n--- PAGE 1 ---")

        await page.goto(
            BASE_URL,
            wait_until="domcontentloaded",
            timeout=60000
        )

        await page.locator(
            "article.product-card[data-nm-id]"
        ).first.wait_for(timeout=30000)

        await page.wait_for_timeout(3000)

        print("URL:", page.url)
        print("Title:", await page.title())
        print("Products:", await get_products(page))

        pagination = await page.locator(
            'a[href*="page="]'
        ).evaluate_all(
            """links => links.map(a => ({
                text: a.innerText.trim(),
                href: a.href,
                ariaLabel: a.getAttribute("aria-label")
            }))"""
        )

        print("\nPagination links:")
        print(pagination)

        print("\n--- PAGE 2 ---")

        await page.goto(
            BASE_URL + "?page=2",
            wait_until="domcontentloaded",
            timeout=60000
        )

        await page.locator(
            "article.product-card[data-nm-id]"
        ).first.wait_for(timeout=30000)

        await page.wait_for_timeout(4000)

        print("URL:", page.url)
        print("Title:", await page.title())
        print("Products:", await get_products(page))

        print("\nBrowser will remain open for inspection.")
        await page.wait_for_timeout(10000)

        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
