"""Unit conversion for length, mass, volume, time, speed, data, and temperature."""
from __future__ import annotations

# canonical unit -> (dimension, factor to SI base)
_UNITS: dict[str, tuple[str, float]] = {
    # length (m)
    "m": ("length", 1.0), "km": ("length", 1000.0), "cm": ("length", 0.01),
    "mm": ("length", 0.001), "mi": ("length", 1609.344), "ft": ("length", 0.3048),
    "in": ("length", 0.0254), "yd": ("length", 0.9144), "nmi": ("length", 1852.0),
    # mass (kg)
    "kg": ("mass", 1.0), "g": ("mass", 0.001), "mg": ("mass", 1e-6),
    "lb": ("mass", 0.45359237), "oz": ("mass", 0.028349523125), "t": ("mass", 1000.0),
    "st": ("mass", 6.35029318),
    # volume (L)
    "l": ("volume", 1.0), "ml": ("volume", 0.001), "gal": ("volume", 3.785411784),
    "qt": ("volume", 0.946352946), "cup": ("volume", 0.2365882365),
    "floz": ("volume", 0.0295735295625), "tbsp": ("volume", 0.01478676478125),
    "tsp": ("volume", 0.00492892159375),
    # time (s)
    "s": ("time", 1.0), "ms": ("time", 0.001), "min": ("time", 60.0),
    "h": ("time", 3600.0), "day": ("time", 86400.0), "week": ("time", 604800.0),
    # speed (m/s)
    "m/s": ("speed", 1.0), "km/h": ("speed", 1000 / 3600), "mph": ("speed", 0.44704),
    "kn": ("speed", 1852 / 3600),
    # data (bytes)
    "b": ("data", 1.0), "kb": ("data", 1e3), "mb": ("data", 1e6), "gb": ("data", 1e9),
    "tb": ("data", 1e12), "kib": ("data", 1024.0), "mib": ("data", 1024.0**2),
    "gib": ("data", 1024.0**3),
    # temperature handled specially
    "c": ("temperature", 1.0), "f": ("temperature", 1.0), "k": ("temperature", 1.0),
}

_ALIASES = {
    "meter": "m", "metre": "m", "kilometer": "km", "kilometre": "km",
    "centimeter": "cm", "centimetre": "cm", "millimeter": "mm", "millimetre": "mm",
    "mile": "mi", "foot": "ft", "feet": "ft", "inch": "in", "inches": "in",
    "yard": "yd", "nautical mile": "nmi",
    "kilogram": "kg", "kilo": "kg", "kgs": "kg", "gram": "g", "milligram": "mg",
    "pound": "lb", "lbs": "lb", "ounce": "oz", "tonne": "t", "metric ton": "t", "stone": "st",
    "liter": "l", "litre": "l", "milliliter": "ml", "millilitre": "ml", "gallon": "gal",
    "quart": "qt", "fluid ounce": "floz", "fl oz": "floz", "tablespoon": "tbsp",
    "teaspoon": "tsp",
    "second": "s", "sec": "s", "millisecond": "ms", "minute": "min", "mins": "min",
    "hour": "h", "hr": "h", "hrs": "h", "d": "day",
    "kph": "km/h", "kmh": "km/h", "kmph": "km/h", "mile per hour": "mph",
    "meter per second": "m/s", "knot": "kn",
    "byte": "b", "kilobyte": "kb", "megabyte": "mb", "gigabyte": "gb", "terabyte": "tb",
    "celsius": "c", "°c": "c", "degc": "c", "centigrade": "c",
    "fahrenheit": "f", "°f": "f", "degf": "f", "kelvin": "k",
}


def normalize_unit(u: str) -> str:
    key = " ".join(u.strip().lower().replace("degrees ", "").replace("degree ", "").split())
    if key in _UNITS:
        return key
    if key in _ALIASES:
        return _ALIASES[key]
    # plural forms: "miles", "kilometers", "hours", "cups"
    for suffix in ("es", "s"):
        if key.endswith(suffix):
            stem = key[: -len(suffix)]
            if stem in _UNITS:
                return stem
            if stem in _ALIASES:
                return _ALIASES[stem]
    # "miles per hour" -> "mile per hour"
    if " per " in key:
        head, tail = key.split(" per ", 1)
        return normalize_unit(head.rstrip("s") + " per " + tail) if head.endswith("s") else key
    raise ValueError(f"unknown unit: {u!r}")


def _to_kelvin(v: float, u: str) -> float:
    return {"c": v + 273.15, "f": (v - 32) * 5 / 9 + 273.15, "k": v}[u]


def _from_kelvin(v: float, u: str) -> float:
    return {"c": v - 273.15, "f": (v - 273.15) * 9 / 5 + 32, "k": v}[u]


def convert(value: float, from_unit: str, to_unit: str) -> dict:
    fu, tu = normalize_unit(from_unit), normalize_unit(to_unit)
    fdim, ffac = _UNITS[fu]
    tdim, tfac = _UNITS[tu]
    if fdim != tdim:
        raise ValueError(f"cannot convert {fdim} ({fu}) to {tdim} ({tu})")
    if fdim == "temperature":
        result = _from_kelvin(_to_kelvin(value, fu), tu)
    else:
        result = value * ffac / tfac
    return {"value": value, "from_unit": fu, "to_unit": tu, "result": round(result, 6)}
