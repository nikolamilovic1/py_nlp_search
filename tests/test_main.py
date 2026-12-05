import pytest
from fastapi.testclient import TestClient

import main
from main import (
    Filters,
    Product,
    apply_filters,
    extract_price_constraints,
    normalize_categories,
    sanitize_sort_by,
)

client = TestClient(main.app)


def make_product(id, title, price, category, rate, description=""):
    return Product(
        id=id,
        title=title,
        price=price,
        description=description,
        category=category,
        image="",
        rating={"rate": rate, "count": 1},
    )


PRODUCTS = [
    make_product(1, "USB-C cable", 9.99, "electronics", 4.1),
    make_product(2, "4K monitor", 320.0, "electronics", 4.7),
    make_product(3, "Gold ring", 150.0, "jewelery", 3.9),
    make_product(4, "Wireless mouse", 25.0, "electronics", 4.5, description="Ergonomic wireless mouse"),
]


@pytest.mark.parametrize(
    "query, expected",
    [
        ("electronics under $100", (None, 100.0)),
        ("jackets over 50", (50.0, None)),
        ("rings between $20 and $50", (20.0, 50.0)),
        ("from 80 to 30 dollars", (30.0, 80.0)),
        ("something nice", (None, None)),
    ],
)
def test_extract_price_constraints(query, expected):
    assert extract_price_constraints(query) == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, "relevance"),
        ("price_asc", "price_asc"),
        ("Best rated first", "rating_desc"),
        ("cheapest", "price_asc"),
        ("most expensive", "price_desc"),
        ("by color", "relevance"),
    ],
)
def test_sanitize_sort_by(value, expected):
    assert sanitize_sort_by(value) == expected


def test_normalize_categories_maps_synonyms_and_drops_unknown():
    assert normalize_categories(["Men", "jewelry", "shoes", "electronics", "toys"]) == [
        "electronics",
        "jewelery",
        "men's clothing",
    ]


def test_apply_filters_price_category_and_sort():
    f = Filters(categories=["electronics"], price_max=100, sort_by="price_desc")
    assert [p.id for p in apply_filters(PRODUCTS, f)] == [4, 1]


def test_apply_filters_keywords_require_all_tokens():
    assert [p.id for p in apply_filters(PRODUCTS, Filters(keywords=["wireless", "ergonomic"]))] == [4]
    assert apply_filters(PRODUCTS, Filters(keywords=["wireless", "keyboard"])) == []


def test_apply_filters_rating_threshold():
    f = Filters(rating_min=4.5, sort_by="rating_desc")
    assert [p.id for p in apply_filters(PRODUCTS, f)] == [2, 4]


def test_empty_query_returns_400():
    assert client.post("/nlp-search", json={"query": "   "}).status_code == 400


def test_ollama_down_returns_503(monkeypatch):
    monkeypatch.setattr(main, "OLLAMA_URL", "http://127.0.0.1:9")  # nothing listens on the discard port
    r = client.post("/nlp-search", json={"query": "electronics under $100"})
    assert r.status_code == 503
    assert "ollama serve" in r.json()["detail"]


def test_literal_price_overrides_model(monkeypatch):
    async def fake_mistral(query):
        return Filters(categories=["electronics"], price_max=100)  # the model inverted "over"

    async def fake_products():
        return PRODUCTS

    monkeypatch.setattr(main, "call_mistral", fake_mistral)
    monkeypatch.setattr(main, "fetch_products", fake_products)

    body = client.post("/nlp-search", json={"query": "electronics over $100"}).json()
    assert body["filters"]["price_min"] == 100
    assert body["filters"]["price_max"] is None
    assert [p["id"] for p in body["results"]] == [2]
