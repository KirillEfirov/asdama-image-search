
import csv
import json
import html

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

RESULTS_PATH = DATA / "test_results.csv"
CATALOG_PATH = DATA / "catalog.json"
OUTPUT_PATH = DATA / "diagnostic_report.html"


def load_catalog():
    with CATALOG_PATH.open(encoding="utf-8") as file:
        products = json.load(file)

    return {
        str(product["article"]): product
        for product in products
    }


def image_tag(relative_path, alt=""):
    path = DATA / relative_path

    if not path.exists():
        return '<div class="missing">Image unavailable</div>'

    src = html.escape(relative_path, quote=True)
    alt = html.escape(alt, quote=True)

    return f"""
        <img src="{src}" alt="{alt}" loading="lazy">
    """


def product_card(product, similarity=None):
    if not product:
        return '<div class="missing">Product not found</div>'

    title = html.escape(product["title"])
    article = html.escape(str(product["article"]))
    url = html.escape(product["url"], quote=True)

    images = product.get("images", [])
    image_html = (
        image_tag(images[0], title)
        if images else '<div class="missing">No image</div>'
    )

    score_html = (
        f'<p class="score">Similarity: {similarity:.4f}</p>'
        if similarity is not None else ""
    )

    return f"""
        <div class="product">
            {image_html}
            <h4>{title}</h4>
            <p>Article: {article}</p>
            {score_html}
            <a href="{url}" target="_blank">
                Open Wildberries
            </a>
        </div>
    """


def main():
    catalog = load_catalog()

    with RESULTS_PATH.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:
        results = list(csv.DictReader(file))

    # Show misclassified cases first.
    def sort_key(row):
        is_positive = row["expected_in_catalog"] == "true"

        if is_positive and row["top1_correct"] != "True":
            return (0, -float(row["top1_similarity"]))

        if not is_positive:
            return (1, -float(row["top1_similarity"]))

        return (2, 0)

    results.sort(key=sort_key)

    sections = []

    for row in results:
        is_positive = row["expected_in_catalog"] == "true"
        expected_article = row["expected_article"]

        if is_positive:
            status = (
                "TOP-1 CORRECT"
                if row["top1_correct"] == "True"
                else "TOP-1 INCORRECT"
            )

            expected_product = catalog.get(expected_article)
            expected_html = product_card(expected_product)
        else:
            status = "NEGATIVE: MUST BE REJECTED"
            expected_html = """
                <div class="missing">
                    Product is absent from catalog
                </div>
            """

        query_path = row["image_path"].replace("data/", "", 1)

        query_html = image_tag(
            query_path,
            "Review photo"
        )

        candidates = json.loads(row["top3_candidates"])

        candidate_cards = []

        for candidate in candidates:
            product = catalog.get(candidate["article"])

            candidate_cards.append(
                product_card(
                    product,
                    candidate["similarity"]
                )
            )

        candidates_html = "\n".join(candidate_cards)

        sections.append(f"""
            <section class="case">
                <div class="case-header">
                    <div>
                        <h2>{html.escape(Path(query_path).name)}</h2>
                        <p>{status}</p>
                    </div>
                    <div>
                        <strong>Split: {html.escape(row["split"])}</strong>
                    </div>
                </div>

                <div class="query-grid">
                    <div>
                        <h3>Review photo</h3>
                        {query_html}
                    </div>

                    <div>
                        <h3>Expected product</h3>
                        {expected_html}
                    </div>
                </div>

                <h3>Top 3 search candidates</h3>
                <div class="candidates">
                    {candidates_html}
                </div>
            </section>
        """)

    document = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport"
              content="width=device-width, initial-scale=1">

        <title>ASDAMA Search Diagnostics</title>

        <style>
            * { box-sizing: border-box; }

            body {
                margin: 0;
                padding: 24px;
                background: #f3f4f6;
                color: #222;
                font-family: Arial, sans-serif;
            }

            main {
                max-width: 1300px;
                margin: auto;
            }

            .case {
                background: white;
                margin-bottom: 30px;
                padding: 24px;
                border-radius: 12px;
                box-shadow: 0 2px 8px #0000000d;
            }

            .case-header {
                display: flex;
                justify-content: space-between;
                flex-wrap: wrap;
                border-bottom: 1px solid #ddd;
                margin-bottom: 20px;
            }

            .query-grid {
                display: grid;
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 20px;
            }

            .candidates {
                display: grid;
                grid-template-columns:
                    repeat(3, minmax(0, 1fr));
                gap: 16px;
            }

            .product {
                padding: 12px;
                border: 1px solid #ddd;
                border-radius: 8px;
                min-width: 0;
            }

            img {
                width: 100%;
                height: 240px;
                object-fit: contain;
                background: #f7f7f7;
            }

            h3 { margin-top: 20px; }

            h4 {
                min-height: 40px;
                font-size: 14px;
            }

            .score {
                font-weight: bold;
                color: #2563eb;
            }

            .missing {
                padding: 50px 10px;
                background: #eee;
                text-align: center;
            }

            @media (max-width: 700px) {
                .query-grid, .candidates {
                    grid-template-columns: 1fr;
                }
            }
        </style>
    </head>

    <body>
        <main>
            <h1>ASDAMA Image Search Diagnostics</h1>
            <p>Visual comparison of review photos and search results.</p>

            SECTIONS_PLACEHOLDER

        </main>
    </body>
    </html>
    """

    document = document.replace(
        "SECTIONS_PLACEHOLDER",
        "\n".join(sections)
    )

    OUTPUT_PATH.write_text(document, encoding="utf-8")

    print("Diagnostic report created:", OUTPUT_PATH)
    print("Cases:", len(results))


if __name__ == "__main__":
    main()
