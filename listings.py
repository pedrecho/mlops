"""Чтение карточек Домклик для регрессии и поиска."""

import os
import re

import pandas as pd

# Заголовки колонок Instant Data Scraper (одинаковые во всех выгрузках domclick)
ID_HEADER = "sNO6x href"
DESCRIPTION_HEADER = "s7NDB"
ROOMS_HEADER = "s6KKu"
AREA_HEADER = "s6KKu 2"
FLOOR_HEADER = "s6KKu 3"
ADDRESS_HEADER = "sS4xs"
METRO_HEADER = "sgzUn"
PRICE_HEADER = "s5oAg"

def find_column_by_header(df: pd.DataFrame, header: str) -> int | None:
    """Ищет индекс колонки по имени заголовка в первой строке."""
    names = [str(v).strip().lower() for v in df.iloc[0].tolist()] if len(df) else []
    for idx, name in enumerate(names):
        if name == header.lower():
            return idx
    return None


def find_description_column(df: pd.DataFrame) -> int | None:
    """Ищет колонку с длинными текстами описаний (запасной вариант, если нет заголовка)."""
    best_idx, best_len = None, 0
    for col_idx in df.columns:
        values = df.iloc[1:, col_idx].dropna().astype(str)
        if values.empty:
            continue
        mean_len = values.str.len().mean()
        # Описания — самый длинный текст в выгрузке, ссылки/цены/площади короче
        if mean_len > best_len and mean_len >= 100 and not values.str.startswith("http").all():
            best_idx, best_len = col_idx, mean_len
    return best_idx


def extract_id_from_url(text: str) -> str | None:
    m = re.search(r"/card/[a-z_]+__(\d+)", text)
    return m.group(1) if m else None


def parse_rooms(text: str) -> int | None:
    text = str(text)
    m = re.search(r"(\d+)\s*-\s*комн", text, re.IGNORECASE)
    if m:
        return int(m.group(1))
    if re.search(r"студи", text, re.IGNORECASE):
        return 0
    return None


def parse_area(text: str) -> float | None:
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*м", str(text))
    return float(m.group(1).replace(",", ".")) if m else None


def parse_floor(text: str) -> tuple[int | None, int | None]:
    m = re.search(r"(\d+)\s*/\s*(\d+)", str(text))
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def parse_price(text: str) -> int | None:
    match = re.fullmatch(r"(\d+)\s*₽?", re.sub(r"\s+", "", str(text)))
    return int(match.group(1)) if match else None


def clean_description(text: str) -> str:
    """Убирает литералы \\n из ячеек Excel и лишние пробелы."""
    text = str(text).replace("\\n", "\n").replace("\r", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def read_listings(path, *, require_description=False) -> list[dict]:
    """Читает выгрузку. Для регрессии допустимы карточки без описания."""
    df = pd.read_excel(path, header=None, dtype=str).fillna("")
    if df.empty:
        raise ValueError(f"{path}: пустой файл")

    id_col = find_column_by_header(df, ID_HEADER)
    desc_col = find_column_by_header(df, DESCRIPTION_HEADER)
    if require_description and desc_col is None:
        desc_col = find_description_column(df)
    if id_col is None:
        # Запасной вариант: колонка, где встречаются ссылки на card
        for col_idx in df.columns:
            if df.iloc[1:, col_idx].astype(str).str.contains(r"/card/[a-z_]+__\d+").any():
                id_col = col_idx
                break
    if id_col is None or (require_description and desc_col is None):
        raise ValueError(f"{path}: не найдены колонки объявления")

    meta_cols = {
        "rooms": find_column_by_header(df, ROOMS_HEADER),
        "area": find_column_by_header(df, AREA_HEADER),
        "floor": find_column_by_header(df, FLOOR_HEADER),
        "address": find_column_by_header(df, ADDRESS_HEADER),
        "metro": find_column_by_header(df, METRO_HEADER),
        "price": find_column_by_header(df, PRICE_HEADER),
    }

    if not require_description:
        missing = [key for key, idx in meta_cols.items() if key != "metro" and idx is None]
        if missing:
            raise ValueError(f"{path}: отсутствуют поля {missing}")

    def cell(row, name: str) -> str:
        idx = meta_cols[name]
        return str(row.iloc[idx]).strip() if idx is not None else ""

    listings = []
    for _, row in df.iloc[1:].iterrows():
        url = str(row.iloc[id_col]).strip()
        listing_id = extract_id_from_url(url)
        description = clean_description(row.iloc[desc_col]) if desc_col is not None else ""
        if listing_id is None or (require_description and not description):
            continue

        floor, total_floors = parse_floor(cell(row, "floor"))
        listings.append({
            "id": listing_id,
            "url": url,
            "description": description,
            "rooms": parse_rooms(cell(row, "rooms")),
            "area": parse_area(cell(row, "area")),
            "floor": floor,
            "total_floors": total_floors,
            "price": parse_price(cell(row, "price")),
            "address": cell(row, "address"),
            "metro": cell(row, "metro"),
            "source_file": os.path.basename(path),
        })
    if not listings and not require_description:
        raise ValueError(f"{path}: нет карточек с ID")
    return listings
