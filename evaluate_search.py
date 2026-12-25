"""Проверка поиска по адресам из индекса без вызова генератора."""

import os
from contextlib import closing

from dotenv import load_dotenv

from service import vector_store


def evaluate(conn, model, url, top_k):
    info = vector_store.stats(conn)
    if not info["documents"] or info["model"] != model:
        raise ValueError("Обновите индекс через python extract_descriptions.py")
    # Для однозначного эталона оставляем только адреса с одной карточкой.
    rows = conn.execute("""
        SELECT MIN(id) AS id, address
        FROM listing_descriptions
        WHERE TRIM(address) <> ''
        GROUP BY address HAVING COUNT(*) = 1
        ORDER BY address
    """).fetchall()
    if not rows:
        raise ValueError("Нет адресов с единственной карточкой")

    queries = [f"Есть ли квартира по адресу {row['address']}?" for row in rows]
    vectors = vector_store.embed_texts(queries, model=model, ollama_url=url)
    hits = 0
    for row, vector in zip(rows, vectors, strict=True):
        found = vector_store.search(conn, vector, top_k)
        hits += any(item["id"] == row["id"] for item in found)
    return hits, len(rows)


if __name__ == "__main__":
    load_dotenv()
    load_dotenv(".env.example")
    k = max(1, min(int(os.environ["RAG_TOP_K"]), 20))
    with closing(vector_store.connect(os.environ["LISTINGS_DB_PATH"])) as db:
        hits, count = evaluate(db, os.environ["OLLAMA_EMBED_MODEL"], os.environ["OLLAMA_URL"], k)
    print(f"Hit@{k} по уникальным адресам = {hits}/{count} ({hits / count:.1%})")
