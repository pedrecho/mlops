"""
extract_descriptions.py — извлекает описания объявлений domclick из data/*.xlsx
в SQLite-базу, удобную для загрузки документов в Haystack RAG.

Каждое объявление становится документом: текст описания + метаданные
(id, адрес, метро, комнаты, площадь, этаж, цена, ссылка). После сохранения
описаний скрипт считает эмбеддинги (Ollama) и складывает их в векторный
индекс sqlite-vec в той же базе, чтобы сервис искал по уже готовому индексу.

Запуск:
    python extract_descriptions.py
    python extract_descriptions.py --data-dir data --db features/listings.db
"""

import argparse
import logging
import logging.handlers
import os
import sqlite3
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from listings import read_listings
from service import vector_store

logger = logging.getLogger("extract_descriptions")

load_dotenv()
load_dotenv(".env.example")
DEFAULT_DB_PATH = os.getenv("LISTINGS_DB_PATH", vector_store.DEFAULT_DB_PATH)
DEFAULT_LOG_FILE = os.path.join("logs", "extract_descriptions.log")


def setup_logging(log_file: str, verbose: bool = False) -> None:
    """Пишет логи одновременно в консоль и в файл (с ротацией)."""
    os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.handlers.RotatingFileHandler(
                log_file, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
            ),
        ],
        force=True,
    )


def extract_listings_from_file(path: str) -> list[dict]:
    return read_listings(path, require_description=True)


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS listing_descriptions (
            id TEXT PRIMARY KEY,
            url TEXT,
            description TEXT NOT NULL,
            rooms INTEGER,
            area REAL,
            floor INTEGER,
            total_floors INTEGER,
            price INTEGER,
            address TEXT,
            metro TEXT,
            source_file TEXT,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()


def save_listings(listings: list[dict], db_path: str) -> int:
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        init_db(conn)
        _upsert(conn, listings)
    return len(listings)


def _upsert(conn, listings):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.executemany(
        """
        INSERT INTO listing_descriptions
            (id, url, description, rooms, area, floor, total_floors, price,
             address, metro, source_file, updated_at)
        VALUES
            (:id, :url, :description, :rooms, :area, :floor, :total_floors, :price,
             :address, :metro, :source_file, :updated_at)
        ON CONFLICT(id) DO UPDATE SET
            url = excluded.url,
            description = excluded.description,
            rooms = excluded.rooms,
            area = excluded.area,
            floor = excluded.floor,
            total_floors = excluded.total_floors,
            price = excluded.price,
            address = excluded.address,
            metro = excluded.metro,
            source_file = excluded.source_file,
            updated_at = excluded.updated_at
        """,
        [{**item, "updated_at": now} for item in listings],
    )


def index_embeddings(listings: list[dict], db_path: str, embed_model: str, ollama_url: str | None) -> dict:
    """Считает эмбеддинги описаний и записывает их в векторную базу sqlite-vec."""
    documents = [{"id": item["id"], "text": vector_store.build_content(item)} for item in listings]
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=True)
    with closing(vector_store.connect(db_path)) as conn, conn:
        init_db(conn)
        # Публикуем карточки и векторы одной транзакцией, включая удалённые объявления.
        _upsert(conn, listings)
        conn.execute("CREATE TEMP TABLE current_ids (id TEXT PRIMARY KEY)")
        conn.executemany("INSERT INTO current_ids VALUES (?)", [(item["id"],) for item in listings])
        conn.execute("DELETE FROM listing_descriptions WHERE id NOT IN (SELECT id FROM current_ids)")
        return vector_store.index_documents(conn, documents, model=embed_model, ollama_url=ollama_url)


def main(
    data_dir: str = "data",
    db_path: str = DEFAULT_DB_PATH,
    *,
    embed_model: str | None = None,
    ollama_url: str | None = None,
    log_file: str = DEFAULT_LOG_FILE,
    verbose: bool = False,
) -> None:
    setup_logging(log_file, verbose=verbose)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    embed_model = embed_model or os.getenv("OLLAMA_EMBED_MODEL", vector_store.DEFAULT_EMBED_MODEL)
    ollama_url = ollama_url or os.getenv("OLLAMA_URL", vector_store.DEFAULT_OLLAMA_URL)

    files = sorted(p for p in Path(data_dir).glob("*.xlsx") if not p.name.startswith("~$"))
    if not files:
        raise FileNotFoundError(f"В папке {data_dir} нет выгрузок XLSX")

    # Дубли по id между файлами схлопываем, оставляя самое длинное описание
    unique: dict[str, dict] = {}
    for path in files:
        logger.info("Обработка: %s", path)
        listings = extract_listings_from_file(path)
        logger.info("  → найдено описаний: %d", len(listings))
        for item in listings:
            current = unique.get(item["id"])
            if current is None or len(item["description"]) > len(current["description"]):
                unique[item["id"]] = item

    if not unique:
        raise ValueError("Выгрузки не содержат описаний, прежний индекс сохранён")

    stats = index_embeddings(list(unique.values()), db_path, embed_model, ollama_url)
    logger.info(
        "Эмбеддинги: +%d новых, %d без изменений, удалено %d; всего в индексе %d "
        "(модель '%s', размерность %s)",
        stats["indexed"],
        stats["skipped"],
        stats["removed"],
        stats["total"],
        stats["model"],
        stats["dim"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Извлечение описаний объявлений в SQLite и векторный индекс")
    parser.add_argument("--data-dir", default="data", help="Папка с Excel-выгрузками")
    parser.add_argument(
        "--db", default=DEFAULT_DB_PATH, help="Путь к SQLite-базе с описаниями и эмбеддингами"
    )
    parser.add_argument(
        "--embed-model",
        default=None,
        help="Модель эмбеддингов Ollama "
        f"(по умолчанию OLLAMA_EMBED_MODEL или {vector_store.DEFAULT_EMBED_MODEL})",
    )
    parser.add_argument(
        "--ollama-url",
        default=None,
        help=f"URL сервера Ollama (по умолчанию OLLAMA_URL или {vector_store.DEFAULT_OLLAMA_URL})",
    )
    parser.add_argument("--log-file", default=DEFAULT_LOG_FILE, help="Файл лога")
    parser.add_argument("--verbose", action="store_true", help="Подробное логирование")
    args = parser.parse_args()

    try:
        main(
            data_dir=args.data_dir,
            db_path=args.db,
            embed_model=args.embed_model,
            ollama_url=args.ollama_url,
            log_file=args.log_file,
            verbose=args.verbose,
        )
    except vector_store.VectorStoreError as exc:
        logger.error("Не удалось построить векторный индекс: %s", exc)
        sys.exit(1)
