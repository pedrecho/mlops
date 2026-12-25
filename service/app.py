import argparse
from contextlib import closing
from datetime import datetime
from math import ceil
from time import perf_counter
import json
import os
import sqlite3
from logging.config import dictConfig

import dotenv
from flask import Flask, render_template, request
from flask_cors import CORS
from flask_httpauth import HTTPTokenAuth

dictConfig(
    {
        "version": 1,
        "formatters": {
            "default": {
                "format": "[%(asctime)s] %(levelname)s in %(module)s: %(message)s",
            }
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "stream": "ext://sys.stdout",
                "formatter": "default",
            },
            "file": {
                "class": "logging.FileHandler",
                "filename": "service/flask.log",
                "encoding": "utf-8",
                "formatter": "default",
            },
        },
        "root": {"level": "INFO", "handlers": ["console", "file"]},
    }
)

app = Flask(__name__)
dotenv.load_dotenv()
dotenv.load_dotenv(".env.example")
config = os.environ

CORS(app, resources={r"/api/*": {"origins": config.get("ORIGIN", "http://localhost:5500")}})

auth = HTTPTokenAuth(scheme='Bearer')
tokens = {config['APP_TOKEN']: "user1"}


@auth.verify_token
def verify_token(token):
    if token and token in tokens:
        return tokens[token]


@auth.error_handler
def auth_error(status):
    return {"status": "error", "data": "Проверьте токен доступа"}, status


if __package__:
    from . import predict as prediction_models
    from .features import make_features
else:
    import predict as prediction_models
    from features import make_features

# RAG-чат не должен ломать сервис, если haystack/ollama не установлены
try:
    if __package__:
        from . import llm_chat
    else:
        import llm_chat
except ImportError:
    app.logger.warning("Поиск по описаниям недоступен", exc_info=True)
    llm_chat = None

MODEL_NAME = config.get("MODEL_NAME", "baseline_const")
DB_PATH = config.get("PREDICTIONS_DB_PATH", "service/predictions.db")

app.config["model_name"] = MODEL_NAME
app.config["predictor"] = None


# ----------------------------- Работа с SQLite -----------------------------
def get_db_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Создает таблицу логов предсказаний в SQLite, если её еще нет."""
    with closing(get_db_connection()) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                model TEXT NOT NULL,
                status TEXT NOT NULL,
                raw_input TEXT NOT NULL,
                features TEXT,
                prediction INTEGER,
                error TEXT
            )
            """
        )
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(prediction_logs)")}
        for column, kind in (("latency_ms", "REAL"), ("http_status", "INTEGER"), ("mean_area", "REAL")):
            if column not in columns:
                conn.execute(f"ALTER TABLE prediction_logs ADD COLUMN {column} {kind}")
        conn.commit()


def model_label():
    return getattr(app.config["predictor"], "version", app.config["model_name"])


def log_prediction(
    raw_input: dict,
    features: dict | None,
    output_price: int | None,
    http_status: int,
    latency_ms: float,
    error: str | None = None,
):
    """Записывает вход и выход модели в SQLite."""
    with closing(get_db_connection()) as conn:
        conn.execute(
            """
            INSERT INTO prediction_logs (timestamp, model, status, raw_input, features, prediction,
                                         error, http_status, latency_ms, mean_area)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                model_label(),
                "success" if http_status == 200 else "error",
                json.dumps(raw_input, ensure_ascii=False),
                json.dumps(features, ensure_ascii=False) if features else None,
                output_price,
                error,
                http_status,
                latency_ms,
                getattr(app.config["predictor"], "mean_area", None),
            ),
        )
        conn.commit()


def get_dashboard_data(limit: int = 100) -> tuple[list[dict], dict]:
    """Статистика и таблица используют одно и то же окно запросов."""
    with closing(get_db_connection()) as conn:
        records = [dict(row) for row in conn.execute(
            "SELECT * FROM prediction_logs ORDER BY id DESC LIMIT ?", (limit,)
        )]
    for row in records:
        row["raw_input"] = json.loads(row["raw_input"])
        row["features"] = json.loads(row["features"]) if row["features"] else None

    successes = [r for r in records if r["status"] == "success"]
    times = sorted(r["latency_ms"] for r in records if r["latency_ms"] is not None)
    codes = [r["http_status"] for r in records if r["http_status"] is not None]
    # Сравниваем только прогнозы активной версии, для которой известна обучающая выборка.
    areas = [
        r["features"]["total_meters"] / r["mean_area"]
        for r in successes if r["model"] == model_label() and r["mean_area"] and r["features"]
    ]
    stats = {
        "total": len(records),
        "ok_count": len(successes),
        "avg_price": sum(r["prediction"] for r in successes) / len(successes) if successes else None,
        "p95": times[ceil(0.95 * len(times)) - 1] if times else None,
        "error_pct": 100 * sum(c >= 500 for c in codes) / len(codes) if codes else None,
        "area_delta": 100 * (sum(areas) / len(areas) - 1) if areas else None,
        "area_count": len(areas),
    }
    return records, stats


init_db()


# ----------------------------- Маршруты API -----------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/numbers", methods=["POST"])
@auth.login_required
def process_numbers():
    started = perf_counter()
    data = request.get_json(silent=True)
    fields = ("area", "rooms", "floor", "total_floors")
    raw = {key: data[key] for key in fields if key in data} if isinstance(data, dict) else {}
    features = None
    price, error = None, None
    try:
        features = make_features(raw)
    except (ValueError, KeyError, TypeError, OverflowError):
        code, error = 400, "Проверьте площадь, комнаты, этаж и этажность"
    else:
        try:
            if app.config["predictor"] is None:
                app.config["predictor"] = prediction_models.get_predictor(app.config["model_name"])
            row = [features[key] for key in prediction_models.FEATURES]
            result = int(app.config["predictor"]([row])[0])
            if result <= 0:
                raise ValueError("Цена должна быть положительной")
            price, code = result, 200
        except Exception:
            app.logger.exception("Ошибка прогноза")
            code, error = 503, "Модель недоступна"

    log_prediction(raw, features, price, code, (perf_counter() - started) * 1000, error)
    return {"status": "error" if error else "success", "data": error or price}, code


@app.route("/api/chat", methods=["POST"])
@auth.login_required
def chat():
    """RAG-чат: подбор квартир по описанию объявлений (Ollama + Haystack)."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return {"status": "error", "data": "Ожидается объект JSON"}, 400
    question = data.get("question") or data.get("message")
    if not isinstance(question, str) or not 1 <= len(question.strip()) <= 1000:
        return {"status": "error", "data": "Введите вопрос от 1 до 1000 символов"}, 400
    question = question.strip()
    limit = data.get("max_price")
    if limit is not None and (type(limit) is not int or not 0 < limit < 2**63):
        return {"status": "error", "data": "Бюджет задаётся целым числом рублей больше нуля"}, 400
    if llm_chat is None:
        return {"status": "error", "data": "Модуль поиска недоступен"}, 503

    try:
        result = llm_chat.ask(question, max_price=limit)
    except llm_chat.ChatError as exc:
        app.logger.warning("Ошибка чата: %s", exc)
        return {"status": "error", "data": str(exc)}, 503
    except Exception:
        app.logger.exception("Ошибка чата")
        return {"status": "error", "data": "Не удалось выполнить поиск"}, 500

    app.logger.info("Подбор квартир, найдено %d", len(result["documents"]))
    return {"status": "success", "data": result}


@app.route("/dashboard")
def dashboard():
    records, stats = get_dashboard_data(limit=100)
    return render_template(
        "dash.html",
        records=records,
        stats=stats,
        active_model=model_label(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m",
        "--model",
        choices=prediction_models.MODELS,
        default=MODEL_NAME,
    )
    args = parser.parse_args()

    app.config["model_name"] = args.model
    app.logger.info(f"Use model: {args.model}")
    app.run(host="127.0.0.1", port=5500)
