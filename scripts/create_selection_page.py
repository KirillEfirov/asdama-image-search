
import csv
import html
from pathlib import Path

INPUT = Path("data/candidates.csv")
OUTPUT = Path("data/select_products.html")

with INPUT.open(encoding="utf-8-sig") as file:
    products = list(csv.DictReader(file))

if not products:
    raise RuntimeError("No products found in candidates.csv")


cards = []

for product in products:
    article = html.escape(product["article"], quote=True)
    title = html.escape(product["title"], quote=True)
    url = html.escape(product["url"], quote=True)
    image = html.escape(product["preview_image"], quote=True)

    search = html.escape(
        (product["title"] + " " + product["article"]).lower(),
        quote=True
    )

    cards.append(f"""
        <article class="card" data-search="{search}">
            <div class="select-row">
                <label>
                    <input
                        type="checkbox"
                        class="product-select"
                        data-article="{article}"
                        data-title="{title}"
                        data-url="{url}"
                        data-image="{image}"
                    >
                    Select product
                </label>
            </div>

            <img
                class="product-image"
                src="{image}"
                alt="{title}"
                loading="lazy"
                onerror="this.alt='Image unavailable'; this.style.display='none'"
            >

            <div class="product-info">
                <h3>{title}</h3>
                <p>Article: {article}</p>
                <a href="{url}" target="_blank" rel="noopener">
                    Open on Wildberries
                </a>
            </div>
        </article>
    """)

cards_html = "\n".join(cards)

document = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">

<title>ASDAMA Product Selection</title>

<style>
* { box-sizing: border-box; }

body {
    margin: 0;
    padding: 24px;
    background: #f4f5f7;
    color: #222;
    font-family: Arial, sans-serif;
}

header {
    max-width: 1200px;
    margin: auto;
}

.toolbar {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
    margin: 20px 0;
}

input[type="search"] {
    flex: 1;
    min-width: 200px;
    padding: 12px;
    border: 1px solid #ccc;
    border-radius: 8px;
}

button {
    border: 0;
    padding: 12px 20px;
    border-radius: 8px;
    background: #2563eb;
    color: white;
    cursor: pointer;
    font-size: 15px;
}

button:hover { background: #1d4ed8; }

#counter {
    font-weight: bold;
    margin: 12px 0;
}

.grid {
    display: grid;
    grid-template-columns:
        repeat(auto-fill, minmax(210px, 1fr));
    gap: 16px;
    max-width: 1200px;
    margin: auto;
}

.card {
    background: white;
    border-radius: 12px;
    padding: 12px;
    border: 2px solid transparent;
}

.card:has(input:checked) {
    border-color: #2563eb;
}

.select-row {
    margin-bottom: 10px;
}

.product-image {
    width: 100%;
    height: 220px;
    object-fit: contain;
    background: #f8f8f8;
}

.product-info h3 {
    font-size: 14px;
    line-height: 1.4;
    min-height: 40px;
}

.product-info p {
    color: #666;
    font-size: 12px;
}

.product-info a {
    font-size: 13px;
}
</style>
</head>

<body>

<header>
    <h1>ASDAMA Product Selection</h1>

    <p>
        Review the products and select 100-150 actual toys.
    </p>

    <div class="toolbar">
        <input
            type="search"
            id="search"
            placeholder="Search by name or article..."
        >

        <button onclick="downloadSelected()">
            Download selected CSV
        </button>
    </div>

    <div id="counter">
        Selected: 0 / 100-150
    </div>
</header>

<main class="grid">
CARDS_PLACEHOLDER
</main>

<script>
const checkboxes = document.querySelectorAll(
    ".product-select"
);

function updateCounter() {
    const count = document.querySelectorAll(
        ".product-select:checked"
    ).length;

    document.getElementById("counter").textContent =
        `Selected: ${count} / 100-150`;
}

checkboxes.forEach(checkbox => {
    checkbox.addEventListener("change", updateCounter);
});

document.getElementById("search").addEventListener(
    "input",
    event => {
        const query = event.target.value.toLowerCase();

        document.querySelectorAll(".card").forEach(card => {
            card.style.display =
                card.dataset.search.includes(query)
                    ? ""
                    : "none";
        });
    }
);

function downloadSelected() {
    const selected = [
        ...document.querySelectorAll(
            ".product-select:checked"
        )
    ];

    if (selected.length < 100 || selected.length > 150) {
        alert(
            "Please select between 100 and 150 products. " +
            "Currently selected: " + selected.length
        );
        return;
    }

    const headers = [
        "include",
        "article",
        "title",
        "url",
        "preview_image"
    ];

    const escapeCSV = value =>
        '"' + String(value ?? "").replace(/"/g, '""') + '"';

    const rows = selected.map(input => [
        "1",
        input.dataset.article,
        input.dataset.title,
        input.dataset.url,
        input.dataset.image
    ]);

    const csv = [
        headers,
        ...rows
    ].map(row => row.map(escapeCSV).join(","))
     .join("\\r\\n");

    const blob = new Blob(
        ["\\uFEFF", csv],
        { type: "text/csv;charset=utf-8" }
    );

    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "selected_products.csv";
    link.click();

    URL.revokeObjectURL(link.href);
}
</script>

</body>
</html>
"""

document = document.replace("CARDS_PLACEHOLDER", cards_html)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(document, encoding="utf-8")

print(f"Products included: {len(products)}")
print(f"Selection page created: {OUTPUT}")
