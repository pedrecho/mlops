"""Подготовка воспроизводимой выборки из выгрузок Домклик."""

from pathlib import Path

import pandas as pd

from listings import read_listings
from service.features import make_features


def build_train_features(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in raw.to_dict("records"):
        address = " ".join(str(row["address"]).casefold().split())
        if not address or pd.isna(row["address"]) or pd.isna(row["price"]) or row["price"] <= 0:
            continue
        try:
            features = make_features(row)
        except (ValueError, TypeError, OverflowError):
            continue
        rows.append({
            "id": row["id"],
            "address": address,
            **features,
            "price": float(row["price"]),
            "source_file": row["source_file"],
        })
    if not rows:
        raise ValueError("Нет полных объявлений для обучения")
    # Неполная карточка из первой выгрузки не должна вытеснять полную копию.
    return pd.DataFrame(rows).drop_duplicates("id").sort_values("id").reset_index(drop=True)


def main(folder="data", out_dir="features"):
    files = sorted(path for path in Path(folder).glob("*.xlsx") if not path.name.startswith("~$"))
    if not files:
        raise FileNotFoundError(f"В {folder} нет выгрузок XLSX")

    records = [item for path in files for item in read_listings(path)]
    raw = pd.DataFrame(records).drop(columns=["description", "metro", "url"], errors="ignore")
    train = build_train_features(raw)
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    raw.to_csv(output / "raw_features.csv", index=False, lineterminator="\n")
    train.to_csv(output / "train_features.csv", index=False, lineterminator="\n")
    print(f"Файлов {len(files)}, строк {len(raw)}, уникальных валидных объявлений {len(train)}, "
          f"адресов {train['address'].nunique()}")


if __name__ == "__main__":
    main()
