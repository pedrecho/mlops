import os
import sqlite3
import sys

import pandas as pd
import pytest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

import extract_descriptions as ed  # noqa: E402
from evaluate_search import evaluate

HEADER = [
    "picture-image src",
    "s6L8c",
    "sNO6x href",
    "s6KKu",
    "s6KKu 2",
    "s6KKu 3",
    "sS4xs",
    "sgzUn",
    "si5bH",
    "s7NDB",
    "s5oAg",
]


def _write_xlsx(path) -> None:
    rows = [
        HEADER,
        [
            "https://img.dmclk.ru/1.jpg",
            "Квартира проверена",
            "https://domclick.ru/card/sale__flat__111",
            "2-комн. квартира",
            "50,5 м²",
            "5/9 эт.",
            "Москва, улица Тестовая, 1",
            "Тестово",
            "Продажа",
            "Уютная квартира с ремонтом.\\nРядом парк.",
            "12 000 000 ₽",
        ],
        [
            "https://img.dmclk.ru/2.jpg",
            "Квартира проверена",
            "",
            "1-комн. квартира",
            "33 м²",
            "2/5 эт.",
            "Москва, улица Пустая, 2",
            "Пусто",
            "Продажа",
            "Строка без ссылки на объявление — должна быть пропущена.",
            "9 000 000 ₽",
        ],
    ]
    pd.DataFrame(rows).to_excel(path, header=False, index=False)


def test_extract_listings_parses_description_and_meta(tmp_path):
    xlsx = tmp_path / "domclick.xlsx"
    _write_xlsx(xlsx)

    listings = ed.extract_listings_from_file(str(xlsx))

    assert len(listings) == 1
    listing = listings[0]
    assert listing["id"] == "111"
    assert listing["rooms"] == 2
    assert listing["area"] == 50.5
    assert (listing["floor"], listing["total_floors"]) == (5, 9)
    assert listing["price"] == 12_000_000
    assert listing["address"] == "Москва, улица Тестовая, 1"
    assert listing["description"] == "Уютная квартира с ремонтом.\nРядом парк."


def test_save_listings_is_idempotent(tmp_path):
    xlsx = tmp_path / "domclick.xlsx"
    _write_xlsx(xlsx)
    listings = ed.extract_listings_from_file(str(xlsx))
    db_path = tmp_path / "listings.db"

    assert ed.save_listings(listings, str(db_path)) == 1
    ed.save_listings(listings, str(db_path))

    with sqlite3.connect(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM listing_descriptions").fetchone()[0]
        description = conn.execute(
            "SELECT description FROM listing_descriptions WHERE id = '111'"
        ).fetchone()[0]
    assert count == 1
    assert "ремонтом" in description


def test_main_writes_embeddings_and_logs(tmp_path, monkeypatch):
    xlsx = tmp_path / "domclick.xlsx"
    _write_xlsx(xlsx)
    db_path = tmp_path / "listings.db"
    log_path = tmp_path / "extract.log"
    embedded_batches = []

    def fake_embed(texts, *, model, ollama_url=None, batch_size=32):
        embedded_batches.append(list(texts))
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(ed.vector_store, "embed_texts", fake_embed)

    ed.main(data_dir=str(tmp_path), db_path=str(db_path), embed_model="test-embed", log_file=str(log_path))

    assert len(embedded_batches) == 1
    assert len(embedded_batches[0]) == 1
    assert log_path.exists()

    with sqlite3.connect(db_path) as conn:
        model = conn.execute(
            "SELECT embed_model FROM listing_embedding_state WHERE listing_id = '111'"
        ).fetchone()[0]
    assert model == "test-embed"

    conn = ed.vector_store.connect(str(db_path))
    try:
        assert ed.vector_store.stats(conn)["documents"] == 1
    finally:
        conn.close()

    # Повторный запуск не пересчитывает эмбеддинги неизменённых описаний
    ed.main(data_dir=str(tmp_path), db_path=str(db_path), embed_model="test-embed", log_file=str(log_path))
    assert sum(len(batch) for batch in embedded_batches) == 1


def test_vector_store_search_returns_nearest(tmp_path, monkeypatch):
    listings = [
        {
            "id": "1",
            "url": "https://domclick.ru/card/sale__flat__1",
            "description": "Квартира рядом с парком",
            "rooms": 1,
            "area": 33.0,
            "floor": 2,
            "total_floors": 5,
            "price": 9_000_000,
            "address": "Москва",
            "metro": "Парковая",
            "source_file": "test.xlsx",
        },
        {
            "id": "2",
            "url": "https://domclick.ru/card/sale__flat__2",
            "description": "Студия у метро",
            "rooms": 0,
            "area": 25.0,
            "floor": 7,
            "total_floors": 12,
            "price": 12_000_000,
            "address": "Москва",
            "metro": "Центральная",
            "source_file": "test.xlsx",
        },
    ]
    db_path = tmp_path / "listings.db"
    ed.save_listings(listings, str(db_path))

    monkeypatch.setattr(
        ed.vector_store,
        "embed_texts",
        lambda texts, **kwargs: [[1.0, 0.0] if "парк" in text.lower() else [0.0, 1.0] for text in texts],
    )

    conn = ed.vector_store.connect(str(db_path))
    try:
        ed.vector_store.index_documents(
            conn,
            [{"id": item["id"], "text": ed.vector_store.build_content(item)} for item in listings],
            model="test-embed",
        )
        rows = ed.vector_store.search(conn, [0.9, 0.1], top_k=2)
        assert ed.vector_store.stats(conn) == {"documents": 2, "model": "test-embed", "dim": 2}
        affordable = ed.vector_store.search(conn, [0.0, 1.0], top_k=1, max_price=9_000_000)
        assert [row["id"] for row in affordable] == ["1"]
    finally:
        conn.close()

    assert [row["id"] for row in rows] == ["1", "2"]
    assert rows[0]["description"] == "Квартира рядом с парком"
    assert rows[0]["distance"] < rows[1]["distance"]


def test_snapshot_is_atomic_and_removes_missing_cards(tmp_path, monkeypatch):
    xlsx = tmp_path / "domclick.xlsx"
    _write_xlsx(xlsx)
    first, = ed.extract_listings_from_file(str(xlsx))
    second = {**first, "id": "222", "description": "У метро"}
    db_path = str(tmp_path / "listings.db")

    def embed(texts, **kwargs):
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(ed.vector_store, "embed_texts", embed)
    ed.index_embeddings([first, second], db_path, "test-model", None)

    def offline(*args, **kwargs):
        raise ed.vector_store.VectorStoreError("offline")

    monkeypatch.setattr(ed.vector_store, "embed_texts", offline)
    changed = {**first, "description": "Обновление"}
    with pytest.raises(ed.vector_store.VectorStoreError):
        ed.index_embeddings([changed], db_path, "test-model", None)
    with sqlite3.connect(db_path) as conn:
        saved = dict(conn.execute("SELECT id, description FROM listing_descriptions"))
        assert saved == {first["id"]: first["description"], "222": "У метро"}
        assert ed.vector_store.stats(conn)["documents"] == 2

    monkeypatch.setattr(ed.vector_store, "embed_texts", embed)
    stats = ed.index_embeddings([changed], db_path, "test-model", None)
    assert stats["removed"] == stats["indexed"] == 1
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT id FROM listing_descriptions").fetchall() == [("111",)]
        assert ed.vector_store.stats(conn)["documents"] == 1


def test_retrieval_evaluation_excludes_ambiguous_addresses(tmp_path, monkeypatch):
    xlsx = tmp_path / "domclick.xlsx"
    _write_xlsx(xlsx)
    first, = ed.extract_listings_from_file(str(xlsx))
    listings = [first, {**first, "id": "2"}, {**first, "id": "3", "address": "Москва, Мира, 1"}]
    db_path = str(tmp_path / "listings.db")

    def embed(texts, **kwargs):
        return [[1.0, 0.0] if "Мира" in text else [0.0, 1.0] for text in texts]

    monkeypatch.setattr(ed.vector_store, "embed_texts", embed)
    ed.index_embeddings(listings, db_path, "test-model", None)
    conn = ed.vector_store.connect(db_path)
    try:
        assert evaluate(conn, "test-model", None, top_k=1) == (1, 1)
    finally:
        conn.close()
