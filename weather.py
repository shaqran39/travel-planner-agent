"""Weather forecasts for places and times, from Open-Meteo.

Open-Meteo is free for non-commercial use (fewer than 10,000 requests a day)
and needs no API key. Terms: https://open-meteo.com/en/terms
Weather data by Open-Meteo.com, licensed under CC BY 4.0.
"""

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import requests

from geocode import USER_AGENT

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
FORECAST_DAYS = 16  # the most Open-Meteo forecasts ahead

HOURLY_VALUES = "temperature_2m,precipitation_probability,wind_speed_10m,weather_code"

# Open-Meteo describes the sky with a WMO weather code. Plain words for each:
# https://open-meteo.com/en/docs (section "WMO Weather interpretation codes")
WEATHER_WORDS = {
    0: "clear sky",
    1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "freezing fog",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    56: "light freezing drizzle", 57: "freezing drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain",
    66: "light freezing rain", 67: "freezing rain",
    71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains",
    80: "light showers", 81: "showers", 82: "heavy showers",
    85: "light snow showers", 86: "heavy snow showers",
    95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with heavy hail",
}


class WeatherServiceError(Exception):
    """Open-Meteo could not be reached or sent back an error."""


def _ask_open_meteo(latitudes, longitudes, **extra):
    """One request for one or more places. Always returns a list (one per place)."""
    params = {
        "latitude": ",".join(f"{lat:.4f}" for lat in latitudes),
        "longitude": ",".join(f"{lon:.4f}" for lon in longitudes),
        "timezone": "auto",  # each place's own time zone
        **extra,
    }
    try:
        response = requests.get(
            FORECAST_URL, params=params, headers={"User-Agent": USER_AGENT}, timeout=20
        )
        data = response.json()
    except (requests.RequestException, ValueError) as error:
        raise WeatherServiceError(f"Could not get the weather from Open-Meteo ({error}).") from error
    if isinstance(data, dict) and data.get("error"):
        raise WeatherServiceError(f"Open-Meteo returned an error: {data.get('reason')}")
    # One place gives a single answer, several places give a list.
    return data if isinstance(data, list) else [data]


def timezone_at(latitude, longitude):
    """The time zone at a place, e.g. ZoneInfo('Australia/Sydney')."""
    answer = _ask_open_meteo([latitude], [longitude], forecast_days=1)[0]
    return ZoneInfo(answer["timezone"])


def get_weather(places):
    """Forecast for each place at the time you'll be there.

    places: a list of dicts, each with "latitude", "longitude" and "arrival"
    (a datetime that includes its time zone).

    Asks Open-Meteo about all places in one request. Returns one dict per
    place, in the same order:
      "local_time":   the arrival in that place's own time zone
      "available":    True if there is a forecast for that time
      "reason":       why not, if there isn't
      "temperature_c", "rain_chance_percent", "wind_kmh", "description"
    """
    if not places:
        return []

    answers = _ask_open_meteo(
        [p["latitude"] for p in places],
        [p["longitude"] for p in places],
        hourly=HOURLY_VALUES,
        forecast_days=FORECAST_DAYS,
        timeformat="unixtime",  # times as seconds since 1970 (UTC), so no mix-ups
    )

    now = datetime.now(timezone.utc)
    results = []
    for place, answer in zip(places, answers):
        local_time = place["arrival"].astimezone(ZoneInfo(answer["timezone"]))
        result = {"local_time": local_time, "available": False, "reason": ""}
        results.append(result)

        if place["arrival"] < now:
            result["reason"] = "this time is in the past"
            continue

        # The forecast is hourly: use the hour nearest the arrival.
        nearest_hour = (place["arrival"] + timedelta(minutes=30)).replace(
            minute=0, second=0, microsecond=0)
        hourly = answer["hourly"]
        try:
            i = hourly["time"].index(int(nearest_hour.timestamp()))
        except ValueError:
            i = None
        values = [hourly[key][i] if i is not None else None for key in HOURLY_VALUES.split(",")]
        if None in values:
            result["reason"] = f"forecasts only reach about {FORECAST_DAYS} days ahead"
            continue

        temperature, rain_chance, wind, code = values
        result.update({
            "available": True,
            "code": code,
            "temperature_c": round(temperature),
            "rain_chance_percent": rain_chance,
            "wind_kmh": round(wind),
            "description": WEATHER_WORDS.get(code, f"weather code {code}"),
        })
    return results


RAIN_LIKELY_PERCENT = 50       # this chance of rain or more counts as "likely"
STORM_CODES = {95, 96, 99}
WET_CODES = set(range(51, 68)) | set(range(80, 83))  # drizzle, rain, showers


def weather_kind(weather):
    """One word for the kind of weather, for choosing a picture:
    clear, partly-cloudy, cloudy, fog, rain, storm, snow or unknown."""
    if not weather or not weather["available"]:
        return "unknown"
    code = weather["code"]
    if code in STORM_CODES:
        return "storm"
    if code in WET_CODES:
        return "rain"
    if 71 <= code <= 77 or code in (85, 86):
        return "snow"
    if code in (45, 48):
        return "fog"
    return {0: "clear", 1: "partly-cloudy", 2: "partly-cloudy"}.get(code, "cloudy")


def weather_icon(weather):
    """A small picture (emoji) for one result of get_weather."""
    return {"storm": "⛈️", "rain": "🌧️", "snow": "🌨️", "fog": "🌫️", "clear": "☀️",
            "partly-cloudy": "🌤️", "cloudy": "☁️"}.get(weather_kind(weather), "❔")


def rain_likely(weather):
    """'storm', 'rain' or None, for one result of get_weather."""
    if not weather or not weather["available"]:
        return None
    if weather["code"] in STORM_CODES:
        return "storm"
    if weather["code"] in WET_CODES or weather["rain_chance_percent"] >= RAIN_LIKELY_PERCENT:
        return "rain"
    return None


def describe(weather):
    """Turn one result of get_weather into a short line of text."""
    if not weather["available"]:
        return f"No forecast: {weather['reason']}."
    return (f"{weather['temperature_c']}°C, {weather['description']}, "
            f"{weather['rain_chance_percent']}% chance of rain, "
            f"wind {weather['wind_kmh']} km/h")


if __name__ == "__main__":
    # Quick check: Sydney and Canberra, two hours from now.
    in_two_hours = datetime.now(timezone.utc) + timedelta(hours=2)
    test_places = [
        {"latitude": -33.87, "longitude": 151.21, "arrival": in_two_hours},
        {"latitude": -35.28, "longitude": 149.13, "arrival": in_two_hours},
    ]
    for name, weather in zip(["Sydney", "Canberra"], get_weather(test_places)):
        print(f"{name} at {weather['local_time']:%H:%M %Z}: {describe(weather)}")
