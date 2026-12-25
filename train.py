"""Сравнение линейных моделей на разных домах и выпуск через MLflow."""

import hashlib
import os
import subprocess
from importlib.metadata import version
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from service.features import FEATURES

DATA_PATH = Path("features/train_features.csv")
SEED = 42
TEST_SIZE = 0.2
FOLDS = 5


def load_data():
    stage = yaml.safe_load(Path("dvc.lock").read_text(encoding="utf-8"))["stages"]["prepare"]
    snapshot = yaml.safe_load(Path("data.dvc").read_text(encoding="utf-8"))["outs"][0]["md5"]
    source = next(dep for dep in stage["deps"] if dep["path"] == "data")
    output = next(out for out in stage["outs"] if out["path"] == DATA_PATH.as_posix())
    digest = hashlib.md5(DATA_PATH.read_bytes(), usedforsecurity=False).hexdigest()
    if source["md5"] != snapshot or digest != output["md5"]:
        raise ValueError("CSV не соответствует версии данных. Выполните dvc repro")
    data = pd.read_csv(DATA_PATH, dtype={"id": str})
    if data["id"].duplicated().any() or data.isna().any().any() or (data["price"] <= 0).any():
        raise ValueError("Проверьте дубликаты, пропуски и цены в выборке")
    return data, snapshot


def split_data(data):
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(data, groups=data["address"]))
    train, test = data.iloc[train_idx], data.iloc[test_idx]
    if train["address"].nunique() < FOLDS:
        raise ValueError("Недостаточно адресов для групповой кросс-валидации")
    return train, test


def build_model(alpha):
    regressor = LinearRegression() if alpha == 0 else Ridge(alpha=alpha)
    return TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), regressor),
        func=np.log1p,
        inverse_func=np.expm1,
    )


def evaluate(actual, predicted):
    return {
        "mae": mean_absolute_error(actual, predicted),
        "mape_pct": 100 * mean_absolute_percentage_error(actual, predicted),
        "rmse": root_mean_squared_error(actual, predicted),
    }


def select_model(train):
    X, y = train[list(FEATURES)], train["price"]
    folds = list(GroupKFold(n_splits=FOLDS).split(X, groups=train["address"]))
    scores = {}
    for alpha in (0, 1, 10, 100):
        prediction = cross_val_predict(build_model(alpha), X, y, cv=folds)
        scores[alpha] = evaluate(y, prediction)
    best = min(scores, key=lambda alpha: scores[alpha]["mae"])
    return build_model(best).fit(X, y), best, scores


def can_promote(model, X, predictions, mae, baseline_mae):
    larger = X.assign(total_meters=X["total_meters"] + 10)
    return bool(
        mae < baseline_mae
        and np.isfinite(predictions).all()
        and (predictions > 0).all()
        and (model.predict(larger) > predictions).all()
    )


def train():
    load_dotenv()
    load_dotenv(".env.example")
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment("domclick_price_regression")
    name = os.environ["MLFLOW_MODEL_NAME"]
    data, snapshot = load_data()
    training, test = split_data(data)
    X_train, X_test = training[list(FEATURES)], test[list(FEATURES)]
    y_train, y_test = training["price"], test["price"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()

    with mlflow.start_run(run_name="grouped_regression") as run:
        mlflow.set_tags({"git_commit": commit, "dvc_md5": snapshot})
        mlflow.log_params({
            "seed": SEED, "test_fraction_groups": TEST_SIZE, "folds": FOLDS,
            "train_rows": len(training), "test_rows": len(test),
            "train_addresses": training.address.nunique(), "test_addresses": test.address.nunique(),
            "features": ",".join(FEATURES), "target_transform": "log1p",
        })
        model, alpha, scores = select_model(training)
        mlflow.log_params({"model": "ridge" if alpha else "linear", "alpha": alpha})
        mlflow.log_dict({str(key): value for key, value in scores.items()}, "validation.json")
        predicted = model.predict(X_test)
        baseline = np.full(len(test), y_train.median())
        results = {
            "train": evaluate(y_train, model.predict(X_train)),
            "val": scores[alpha],
            "test": evaluate(y_test, predicted),
            "baseline": evaluate(y_test, baseline),
        }
        for part, metrics in results.items():
            mlflow.log_metrics({f"{part}_{key}": value for key, value in metrics.items()})
            print(part, {key: round(value, 2) for key, value in metrics.items()})

        errors = test[["id", "price"]].assign(prediction=predicted, abs_error=abs(y_test - predicted))
        errors["rooms"] = np.select(
            [test.rooms_1 == 1, test.rooms_2 == 1, test.rooms_3 == 1], ["1", "2", "3+"], default="0"
        )
        slices = errors.groupby("rooms").abs_error.agg(["size", "mean"]).reset_index()
        mlflow.log_table(errors.sort_values("abs_error", ascending=False), "predictions.json")
        mlflow.log_table(slices, "room_slices.json")
        mlflow.log_dict({"mean_area": float(X_train.total_meters.mean())}, "reference.json")

        passed = can_promote(model, X_test, predicted, results["test"]["mae"], results["baseline"]["mae"])
        mlflow.set_tag("quality_gate", "passed" if passed else "failed")
        info = mlflow.sklearn.log_model(
            model, name="model", input_example=X_train.head(3),
            pip_requirements=[f"{pkg}=={version(pkg)}" for pkg in (
                "scikit-learn", "numpy", "pandas", "cloudpickle", "scipy"
            )],
        )
        print(f"run_id={run.info.run_id}, alpha={alpha}, gate={passed}")
        if passed:
            registered = mlflow.register_model(info.model_uri, name)
            client = MlflowClient()
            client.set_registered_model_alias(name, "champion", registered.version)
            print(f"{name} v{registered.version} @champion")


if __name__ == "__main__":
    train()
