"""Get the driving route between two Australian places.

Uses geocode.py to find both places, then the free OSRM demo server for
the route. Demo server usage policy:
https://github.com/Project-OSRM/osrm-backend/wiki/Demo-server
"""

import time

import requests

from geocode import USER_AGENT, geocode

OSRM_URL = "https://router.project-osrm.org/route/v1/driving"

# The OSRM demo server allows at most 1 request per second.
MIN_SECONDS_BETWEEN_REQUESTS = 1.0
_last_request_time = 0.0


class RouteServiceError(Exception):
    """The route server could not be reached or sent back an error."""


def get_route(start_lat, start_lon, end_lat, end_lon):
    """Ask OSRM for the driving route between two points.

    Returns a dict with the distance in km, the driving time in minutes and
    the route's points as (latitude, longitude) pairs.
    Returns None if there is no driving route between the points.
    Raises RouteServiceError if the server is down or answers with an error.
    """
    global _last_request_time

    wait = MIN_SECONDS_BETWEEN_REQUESTS - (time.monotonic() - _last_request_time)
    if wait > 0:
        time.sleep(wait)

    # OSRM wants longitude first, then latitude.
    coordinates = f"{start_lon},{start_lat};{end_lon},{end_lat}"
    params = {
        "overview": "full",       # every point along the road, not a rough outline
        "geometries": "geojson",  # points as a plain list of [lon, lat]
    }
    try:
        response = requests.get(
            f"{OSRM_URL}/{coordinates}",
            params=params,
            headers={"User-Agent": USER_AGENT},
            timeout=20,
        )
    except requests.RequestException as error:
        raise RouteServiceError(f"Could not reach the route server ({error}).") from error
    finally:
        _last_request_time = time.monotonic()

    # OSRM answers 400 with code "NoRoute" when the places aren't connected by road.
    try:
        data = response.json()
    except ValueError:
        raise RouteServiceError(f"The route server sent an unreadable reply (HTTP {response.status_code}).")

    code = data.get("code")
    if code in ("NoRoute", "NoSegment"):
        return None
    if code != "Ok":
        message = data.get("message", f"HTTP {response.status_code}")
        raise RouteServiceError(f"The route server returned an error: {code} ({message}).")

    route = data["routes"][0]
    points = [(lat, lon) for lon, lat in route["geometry"]["coordinates"]]
    return {
        "distance_km": route["distance"] / 1000,
        "duration_minutes": route["duration"] / 60,
        "points": points,
    }


def format_duration(minutes):
    """Turn 185.4 into '3 h 5 min'."""
    total = round(minutes)
    hours, mins = divmod(total, 60)
    return f"{hours} h {mins} min" if hours else f"{mins} min"


def ask_for_place(label):
    """Ask the user for a place and geocode it. Returns the result or None."""
    # Windows can add an invisible marker (\ufeff) to the start; remove it.
    text = input(f"{label}: ").replace("\ufeff", "").strip()
    if not text:
        print(f"No {label.lower()} entered.")
        return None
    place = geocode(text)
    if place is None:
        print(f"Sorry, I couldn't find that {label.lower()} in Australia.")
        return None
    print(f"  Matched: {place['address']}")
    if place["approximate"]:
        print("  Note: this match is approximate (the exact address wasn't found).")
    return place


if __name__ == "__main__":
    try:
        start = ask_for_place("Start")
        end = ask_for_place("Destination") if start else None
    except requests.RequestException as error:
        print(f"Could not reach the place search service ({error}).")
        raise SystemExit(1)
    if not (start and end):
        raise SystemExit(1)

    try:
        route = get_route(start["latitude"], start["longitude"], end["latitude"], end["longitude"])
    except RouteServiceError as error:
        print(error, "Please try again later.")
        raise SystemExit(1)

    if route is None:
        print("Sorry, there is no driving route between those places.")
        raise SystemExit(1)

    print(f"\nDistance: {route['distance_km']:.1f} km")
    print(f"Driving time: {format_duration(route['duration_minutes'])}")
    print(f"The route has {len(route['points'])} points.")
