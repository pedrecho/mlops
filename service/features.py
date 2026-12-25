"""Единая схема признаков для обучения и прогноза."""

import math

FEATURES = (
    "total_meters",
    "floors_count",
    "rooms_1",
    "rooms_2",
    "rooms_3",
    "first_floor",
    "last_floor",
)


def number(value):
    if isinstance(value, bool):
        raise ValueError("Ожидается число")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Ожидается конечное число")
    return result


def integer(value):
    result = number(value)
    if not result.is_integer():
        raise ValueError("Ожидается целое число")
    return int(result)


def make_features(row):
    area = number(row["area"])
    rooms = integer(row["rooms"])
    floor = integer(row["floor"])
    floors = integer(row["total_floors"])
    if area <= 0 or rooms < 0 or not 1 <= floor <= floors:
        raise ValueError("Проверьте площадь, комнаты, этаж и этажность")
    return {
        "total_meters": area,
        "floors_count": floors,
        "rooms_1": int(rooms == 1),
        "rooms_2": int(rooms == 2),
        "rooms_3": int(rooms >= 3),
        "first_floor": floor == 1,
        "last_floor": floor == floors,
    }
