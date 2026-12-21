"""Streamlit interface: streamlit run app.py"""

import html
import io
import time

import streamlit as st
from PIL import Image, ImageOps

import config
from src.classifier import AMBIGUOUS, FOUND, NOT_FOUND, classify
from src.embeddings import InvalidImageError, open_image
from src.model import get_device, load_model
from src.search import load_index, locate_toy, search_toy

PHOTO_TYPES = ["jpg", "jpeg", "png", "webp"]

VERDICTS = {
    FOUND: ("found", "✓", "Товар найден", "Эта игрушка есть в базе."),
    AMBIGUOUS: (
        "ambiguous", "?", "Точный товар определить не удалось",
        "В базе есть похожие игрушки. Сравните их с фото.",
    ),
    NOT_FOUND: (
        "missing", "✕", "Подходящий товар не найден в тестовой базе ASDAMA",
        "Ни один товар не похож на фото в достаточной степени.",
    ),
}

STYLE = """
<style>
.block-container {padding-top: 2rem; padding-bottom: 1rem; max-width: 1300px}
.verdict {display: flex; gap: 1rem; align-items: center; padding: 1rem 1.25rem;
          border-radius: 14px; margin-bottom: .5rem; color: #fff}
.verdict .sign {font-size: 2.2rem; font-weight: 700; line-height: 1}
.verdict .head {font-size: 1.5rem; font-weight: 700; line-height: 1.25}
.verdict .note {font-size: 1.05rem}
.found {background: #15803d}
.ambiguous {background: #b45309}
.missing {background: #475569}
.title {font-size: 1.35rem; font-weight: 650; line-height: 1.3; margin-bottom: .4rem}
.title.small {font-size: 1.05rem}
.fact {font-size: 1.05rem; margin-bottom: .2rem}
</style>
"""


@st.cache_resource(show_spinner="Загрузка модели и индекса…")
def load_resources():
    """Runs once per server process, not once per uploaded image."""
    device = get_device()
    index = load_index(device=device)
    return load_model(device), device, index


def set_photo(data):
    """Show this photo and clear the upload field."""
    st.session_state.photo = data
    st.session_state.upload_number += 1


def take_upload():
    upload = st.session_state[f"upload_{st.session_state.upload_number}"]
    st.session_state.photo = upload.getvalue() if upload else None


def fitted(image, height):
    """A copy no taller than `height`, so that the page fits one screen."""
    copy = image.copy()
    copy.thumbnail((height * 2, height))
    return copy


@st.cache_data
def example_thumbnail(path):
    with Image.open(path) as image:
        return ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (240, 280))


def product_facts(item, small=False):
    # Titles are escaped, never edited: they must match the catalog exactly.
    st.html(
        f'<div class="title {"small" if small else ""}">{html.escape(item["title"])}</div>'
        f'<div class="fact">Артикул: <b>{html.escape(item["article"])}</b></div>'
        f'<div class="fact">Сходство изображений: {item["similarity"]:.2f}</div>'
    )
    st.link_button("Открыть на Wildberries", item["url"])


def show_result(image, toy, decision, seconds, products_count):
    kind, sign, head, note = VERDICTS[decision.status]
    st.html(
        f'<div class="verdict {kind}"><div class="sign">{sign}</div>'
        f'<div><div class="head">{head}</div><div class="note">{note}</div></div></div>'
    )

    if decision.status == FOUND:
        product = decision.products[0]
        yours, catalog, facts = st.columns([1, 1, 1.1])
        yours.image(fitted(image, 400), caption="Ваше фото")
        catalog.image(fitted(open_image(config.DATA_DIR / product["cover"]), 400),
                      caption="Фото из каталога")
        with facts:
            product_facts(product)
    elif decision.status == AMBIGUOUS:
        yours, *cards = st.columns(1 + len(decision.products))
        yours.image(fitted(image, 300), caption="Ваше фото")
        for card, product in zip(cards, decision.products):
            with card:
                st.image(fitted(open_image(config.DATA_DIR / product["cover"]), 300))
                product_facts(product, small=True)
    else:
        st.image(fitted(image, 400), caption="Ваше фото")

    with st.expander("Как принято решение"):
        seen, text = st.columns([1, 4])
        seen.image(fitted(toy, 150))
        text.markdown(
            f"1. Программа нашла игрушку на фото (фрагмент слева).\n"
            f"2. Сравнила её с {products_count} товарами за {seconds:.1f} с.\n"
            f"3. Лучшее сходство: **{decision.similarity:.2f}**, "
            f"отрыв от второго товара: **{decision.margin:.2f}**, "
            f"сумма: **{decision.similarity + decision.margin:.2f}**.\n\n"
            f"«Найден»: сумма от {config.FOUND_EVIDENCE} и отрыв от "
            f"{config.CLEAR_MARGIN}. «Не найден»: сумма ниже "
            f"{config.NOT_FOUND_EVIDENCE} и отрыв меньше {config.CLEAR_MARGIN}. "
            f"Сходство — это мера близости "
            f"изображений, а не вероятность."
        )


def search_page(model, device, index, covers):
    controls, result = st.columns([1, 2.6], gap="large")

    with controls:
        st.file_uploader(
            "Загрузите фото игрушки",
            type=PHOTO_TYPES,
            key=f"upload_{st.session_state.upload_number}",
            on_change=take_upload,
        )
        examples = sorted(
            path for path in config.DEMO_DIR.glob("*")
            if path.suffix.lower().lstrip(".") in PHOTO_TYPES
        )
        if examples:
            st.markdown("**Или выберите пример**")
            for start in range(0, len(examples), 3):
                row = zip(st.columns(3), examples[start:start + 3])
                for number, (column, path) in enumerate(row, start + 1):
                    with column:
                        st.image(example_thumbnail(path))
                        st.button(f"Фото {number}", key=f"example_{path.name}",
                                  width="stretch", on_click=set_photo,
                                  args=(path.read_bytes(),))

    with result:
        if st.session_state.photo is None:
            st.subheader("Есть ли эта игрушка в базе?")
            st.markdown(
                "Загрузите фото слева. Ответ появится здесь:\n\n"
                "- **Товар найден** — название, артикул и ссылка на товар;\n"
                "- **Точный товар не определён** — до трёх похожих товаров;\n"
                "- **Товар не найден** — подходящей игрушки в базе не нашлось."
            )
            return

        try:
            image = open_image(io.BytesIO(st.session_state.photo))
        except InvalidImageError:
            st.error("Не удалось прочитать изображение. "
                     "Загрузите исправный файл JPG, PNG или WebP.")
            return

        with st.spinner("Поиск…"):
            started = time.perf_counter()
            toy = locate_toy(image, model, device)
            decision = classify(search_toy(toy, model, device, index))
            seconds = time.perf_counter() - started

        for product in decision.products:
            product["cover"] = covers[product["article"]]["image"]
        show_result(image, toy, decision, seconds, len(covers))


@st.fragment
def catalog_page(covers):
    query = st.text_input("Поиск по названию или артикулу",
                          placeholder="Например: minecraft или 971962951")
    words = query.lower().split()
    shown = [
        item for item in covers.values()
        if all(word in f"{item['title']} {item['article']}".lower() for word in words)
    ]
    if not shown:
        st.info("Таких товаров в базе нет.")
        return
    st.caption(f"Показано товаров: {len(shown)} из {len(covers)}")
    st.image(
        [str(config.DATA_DIR / item["image"]) for item in shown],
        caption=[f"{item['title']} · {item['article']}" for item in shown],
        width=190,
    )


st.set_page_config(page_title="Поиск игрушек ASDAMA", page_icon="🧸", layout="wide")
st.html(STYLE)
st.session_state.setdefault("photo", None)
st.session_state.setdefault("upload_number", 0)

try:
    model, device, index = load_resources()
except (FileNotFoundError, ValueError) as error:
    st.error(f"Индекс каталога недоступен. {error}")
    st.stop()

# The first indexed photo of each product is its cover.
covers = {}
for item in index.items:
    covers.setdefault(item["article"], item)

st.title("Поиск игрушек ASDAMA по фото")
search_tab, catalog_tab = st.tabs(["Поиск по фото", f"База товаров ({len(covers)})"])
with search_tab:
    search_page(model, device, index, covers)
with catalog_tab:
    catalog_page(covers)
