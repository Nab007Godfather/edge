"""Offline weather lookup.

The agent is designed to run fully on-device with no network, so this tool
serves a fixed fixture of current conditions. Swap `lookup` for a real API
client if network access is available; the tool contract stays the same.
"""
from __future__ import annotations

# city -> (temp_c, condition, humidity_pct, wind_kph, precipitation_chance_pct)
_FIXTURE: dict[str, tuple[float, str, int, float, int]] = {
    "london": (9.0, "light rain", 87, 18.0, 80),
    "paris": (11.0, "overcast", 76, 12.0, 35),
    "berlin": (4.0, "cloudy", 81, 15.0, 40),
    "tokyo": (14.0, "rain", 90, 9.0, 85),
    "new york": (6.0, "clear", 58, 22.0, 5),
    "toronto": (-2.0, "snow", 84, 25.0, 70),
    "singapore": (30.0, "thunderstorms", 82, 10.0, 75),
    "sydney": (24.0, "sunny", 55, 16.0, 5),
    "dubai": (27.0, "sunny", 45, 14.0, 0),
    "lahore": (19.0, "haze", 62, 6.0, 0),
    "karachi": (27.0, "sunny", 50, 15.0, 0),
    "mumbai": (31.0, "humid", 70, 11.0, 10),
    "cairo": (22.0, "clear", 40, 13.0, 0),
    "san francisco": (13.0, "fog", 85, 19.0, 15),
    "reykjavik": (-1.0, "windy", 74, 41.0, 30),
}

_ALIASES = {"nyc": "new york", "new york city": "new york", "sf": "san francisco",
            "bombay": "mumbai"}


def lookup(city: str, units: str = "metric") -> dict:
    key = " ".join(city.strip().lower().split(",")[0].split())
    key = _ALIASES.get(key, key)
    if key not in _FIXTURE:
        known = ", ".join(sorted(c.title() for c in _FIXTURE))
        raise LookupError(f"no weather data for {city!r}; known cities: {known}")
    temp_c, cond, hum, wind_kph, precip = _FIXTURE[key]
    out = {"city": key.title(), "condition": cond, "humidity_pct": hum,
           "precipitation_chance_pct": precip, "source": "offline-fixture"}
    if units == "imperial":
        out.update(temperature=round(temp_c * 9 / 5 + 32, 1), temperature_unit="F",
                   wind=round(wind_kph / 1.609344, 1), wind_unit="mph")
    else:
        out.update(temperature=temp_c, temperature_unit="C", wind=wind_kph, wind_unit="km/h")
    return out
