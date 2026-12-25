import numpy as np
import pandas as pd
import pytest

from service.features import FEATURES, make_features
from train import build_model, can_promote, evaluate, select_model, split_data


def sample_data():
    rows = []
    for i in range(40):
        area = 30 + i
        features = make_features({"area": area, "rooms": 2, "floor": 3, "total_floors": 9})
        rows.append({"address": f"дом {i // 2}", **features, "price": area * 200_000})
    return pd.DataFrame(rows)


def test_grouped_split_and_price_direction():
    train, test = split_data(sample_data())
    assert set(train.address).isdisjoint(test.address)
    assert len(test) == 8
    model, _, scores = select_model(train)
    assert len(scores) >= 2
    X = test[list(FEATURES)]
    predicted = model.predict(X)
    baseline = evaluate(test.price, np.full(len(test), train.price.median()))
    assert can_promote(model, X, predicted, evaluate(test.price, predicted)["mae"], baseline["mae"])
    assert not can_promote(model, X, predicted, baseline["mae"], baseline["mae"])


def test_decreasing_price_blocks_promotion():
    data = sample_data()
    X = data[list(FEATURES)]
    model = build_model(0).fit(X, 20_000_000 - data.price)
    assert not can_promote(model, X, model.predict(X), 0, 1)


def test_error_units():
    result = evaluate([100, 200], [90, 220])
    assert result["mae"] == 15
    assert result["mape_pct"] == pytest.approx(10)
    assert result["rmse"] == pytest.approx(np.sqrt(250))
