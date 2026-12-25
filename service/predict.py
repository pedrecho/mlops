"""Модели предсказания стоимости квартиры.

Каждая модель — функция, которая принимает матрицу признаков X
(список строк в порядке FEATURES) и возвращает последовательность цен.

Чтобы добавить новую модель, достаточно объявить функцию и зарегистрировать
её в MODELS — она сразу станет доступна через `--model` и `MODEL_NAME`.

Дополнительно поддерживается загрузка «чемпионской» модели:
  * из MLflow Model Registry по тегу CHAMPION_TAG (если заданы
    MLFLOW_TRACKING_URI и MLFLOW_MODEL_NAME);
  * либо из локального .pkl-файла (CHAMPION_PATH, models/champion.pkl,
    service/models/champion.pkl).
"""
import logging
import os
import dotenv
import joblib
import pandas as pd

if __package__:
    from .features import FEATURES
else:
    from features import FEATURES

dotenv.load_dotenv()
dotenv.load_dotenv('.env.example')
logger = logging.getLogger(__name__)


def baseline_const():
    def const_predictor(X):
        return [10_000_000 for _ in X]
    return const_predictor


CHAMPION_TAG = os.getenv("CHAMPION_TAG", "champion")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME")
CHAMPION_PATH = os.getenv("CHAMPION_PATH")


def _load_champion_from_mlflow():
    """Пытается загрузить модель champion (по алиасу или тегу) из MLflow Registry."""
    if not MLFLOW_TRACKING_URI or not MLFLOW_MODEL_NAME:
        return None
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
        from mlflow.exceptions import MlflowException
    except ImportError:
        logger.warning("mlflow не установлен, пропускаем загрузку champion-модели")
        return None

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()
    model_uri = None

    # 1. Сначала проверяем алиас (например, models:/LinReg@champion)
    try:
        mv = client.get_model_version_by_alias(MLFLOW_MODEL_NAME, CHAMPION_TAG)
        model_uri = f"models:/{MLFLOW_MODEL_NAME}/{mv.version}"
        logger.info("Найдена модель %s по алиасу @%s (v%s)", MLFLOW_MODEL_NAME, CHAMPION_TAG, mv.version)
    except MlflowException:
        pass

    # 2. Если алиаса нет — ищем среди тегов всех версий модели
    if model_uri is None:
        versions = client.search_model_versions(f"name='{MLFLOW_MODEL_NAME}'")
        champion_versions = []
        for v in versions:
            logger.info("Версия %s модели %s: tags=%s", v.version, MLFLOW_MODEL_NAME, v.tags)
            # Проверяем, встречается ли 'champion' в ключах или значениях тегов
            has_tag = any(
                k.lower() == CHAMPION_TAG.lower() and str(val).lower() in ("true", "1", "yes", "")
                or str(val).lower() == CHAMPION_TAG.lower()
                for k, val in v.tags.items()
            )
            if has_tag:
                champion_versions.append(v)

        if not champion_versions:
            logger.warning(
                "Модель '%s' с алиасом или тегом '%s' не найдена в MLflow",
                MLFLOW_MODEL_NAME, CHAMPION_TAG,
            )
            return None

        mv = max(champion_versions, key=lambda v: int(v.version))
        model_uri = f"models:/{MLFLOW_MODEL_NAME}/{mv.version}"

    logger.info("Загружаем champion-модель из MLflow: %s", model_uri)
    loaded = mlflow.pyfunc.load_model(model_uri)

    def predictor(X):
        df = pd.DataFrame(X, columns=FEATURES)

        # Приводим типы строго под схему модели в MLflow
        df["total_meters"] = df["total_meters"].astype("float64")
        df["floors_count"] = df["floors_count"].astype("int64")
        for col in ("rooms_1", "rooms_2", "rooms_3"):
            df[col] = df[col].astype("int64")
        for col in ("first_floor", "last_floor"):
            df[col] = df[col].astype(bool)

        return loaded.predict(df)

    predictor.version = f"{MLFLOW_MODEL_NAME} v{mv.version}"
    try:
        reference = mlflow.artifacts.load_dict(f"runs:/{mv.run_id}/reference.json")
        predictor.mean_area = float(reference["mean_area"])
    except (MlflowException, KeyError, ValueError, OSError):
        logger.warning("Для модели %s нет эталона площади", predictor.version)
    return predictor


def _load_champion_from_file():
    """Fallback: ищет локальный .pkl champion-модели."""
    candidates = [
        CHAMPION_PATH,
        os.path.join("models", f"{CHAMPION_TAG}.pkl"),
        os.path.join("service", "models", f"{CHAMPION_TAG}.pkl"),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            logger.info("Загружаем champion-модель из файла: %s", path)
            return joblib.load(path).predict
    return None


def mlflow_champion():
    try:
        predictor = _load_champion_from_mlflow()
    except Exception:
        logger.warning("Не удалось прочитать реестр MLflow", exc_info=True)
        predictor = None
    if predictor is None:
        predictor = _load_champion_from_file()
    if predictor is None:
        raise RuntimeError(
            "Не удалось загрузить champion-модель из MLflow или файла"
        )
    return predictor


# ---------------------------------------------------------------------------
# Публичный API
# ---------------------------------------------------------------------------

MODELS = {
    "baseline_const": baseline_const,
    "mlflow_champion": mlflow_champion
}


def get_predictor(name):
    """Загружает один из зарегистрированных предикторов."""
    if name not in MODELS:
        raise ValueError(f"Неизвестная модель: {name}")
    return MODELS[name]()
