import pandas as pd
import pytest

from preprocess import main
from service.features import make_features


def test_preparation_uses_named_columns_and_keeps_valid_copy(tmp_path):
    raw = {
        "sNO6x href": "https://domclick.ru/card/sale__flat__12",
        "s6KKu": "4-комн. квартира",
        "s6KKu 2": "65,5 м²",
        "s6KKu 3": "8/8 эт.",
        "sS4xs": "Москва,  дом 1",
        "s7NDB": "Ипотека от 105 000 ₽ в месяц",
        "sa3w3": "250 000 ₽/м²",
        "s5oAg": "16 375 000 ₽",
    }
    pd.DataFrame([{**raw, "s6KKu 3": "9/8 эт."}, raw, raw]).to_excel(tmp_path / "a.xlsx", index=False)
    main(tmp_path, tmp_path)
    df = pd.read_csv(tmp_path / "train_features.csv")
    assert len(df) == 1
    row = df.iloc[0]
    assert row["price"] == 16_375_000
    assert row["address"] == "москва, дом 1"
    assert row["total_meters"] == 65.5
    assert row["rooms_3"] and row["last_floor"] and not row["first_floor"]


def test_studio_in_single_storey_building():
    row = make_features({"area": 35, "rooms": 0, "floor": 1, "total_floors": 1})
    assert row["first_floor"] and row["last_floor"]
    assert row["rooms_1"] + row["rooms_2"] + row["rooms_3"] == 0


@pytest.mark.parametrize("invalid", [
    {"area": 0}, {"area": float("inf")}, {"rooms": 2.5}, {"rooms": -1},
    {"floor": 0}, {"floor": 10}, {"total_floors": True},
])
def test_bad_input_rejected(invalid):
    with pytest.raises(ValueError):
        make_features({"area": 56, "rooms": 2, "floor": 2, "total_floors": 9, **invalid})


def test_missing_input_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        main(tmp_path, tmp_path)
    pd.DataFrame([{"sNO6x href": "https://domclick.ru/card/sale__flat__1"}]).to_excel(
        tmp_path / "incomplete.xlsx", index=False,
    )
    with pytest.raises(ValueError, match="price"):
        main(tmp_path, tmp_path)
