"""Turn an Australian address, suburb or landmark into coordinates.

Uses OpenStreetMap's free Nominatim service. Usage policy:
https://operations.osmfoundation.org/policies/nominatim/
"""

import json
import re
import time
from pathlib import Path

import requests

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"

# Every service we use asks apps to identify themselves with a User-Agent.
# Wikimedia also asks for contact details, so we include the project's page.
USER_AGENT = (
    "travel-planner-agent/0.1 "
    "(+https://github.com/shaqran39/travel-planner-agent; Australian road trip planner)"
)

# Saved answers live here, so we never ask Nominatim the same thing twice.
CACHE_FILE = Path(__file__).parent / "geocode_cache.json"

# Nominatim allows at most 1 request per second.
MIN_SECONDS_BETWEEN_REQUESTS = 1.0
_last_request_time = 0.0


def _load_cache():
    if CACHE_FILE.exists():
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    return {}


def _save_cache(cache):
    CACHE_FILE.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


def _ask_nominatim(query, save=True):
    """Ask Nominatim about one search text. Returns the best match, or None.
    With save=False the text isn't written to the cache file."""
    global _last_request_time

    cache = _load_cache()
    key = query.strip().lower()
    if key in cache:
        return cache[key]

    # Wait if the previous request was less than a second ago.
    wait = MIN_SECONDS_BETWEEN_REQUESTS - (time.monotonic() - _last_request_time)
    if wait > 0:
        time.sleep(wait)

    params = {
        "q": query,
        "format": "jsonv2",
        "countrycodes": "au",   # only search inside Australia
        "addressdetails": 1,    # include the address split into parts
        "limit": 1,             # we only need the best match
    }
    response = requests.get(
        NOMINATIM_URL, params=params, headers={"User-Agent": USER_AGENT}, timeout=10
    )
    _last_request_time = time.monotonic()
    response.raise_for_status()

    results = response.json()
    best = results[0] if results else None

    # Save the answer (even "nothing found") so a repeat costs no request.
    if save:
        cache[key] = best
        _save_cache(cache)
    return best


def _simpler_versions(text):
    """Make less exact search texts to try if the full one finds nothing.

    "12 Example Street, Suburb NSW" -> "Example Street, Suburb NSW" -> "Suburb NSW"
    """
    versions = []
    without_number = re.sub(r"^\s*\d+[a-zA-Z]?(?:[-/]\d+)?\s+", "", text)
    if without_number != text:
        versions.append(without_number)
    parts = [p.strip() for p in without_number.split(",") if p.strip()]
    if len(parts) > 1:
        versions.append(", ".join(parts[1:]))
    return versions


def geocode(text, save=True):
    """Find coordinates for an Australian place.

    Returns a dict with latitude, longitude, the full matched address and
    whether the match is only approximate. Returns None if nothing is found.
    save=False is for the website, which doesn't save what people type.
    """
    starts_with_number = bool(re.match(r"^\s*\d", text))

    for i, query in enumerate([text] + _simpler_versions(text)):
        place = _ask_nominatim(query, save)
        if place is None:
            continue

        # Approximate if we had to simplify the text, or if a street number
        # was typed but the match has no house number (e.g. only the street).
        approximate = i > 0 or (
            starts_with_number and "house_number" not in place.get("address", {})
        )
        return {
            "latitude": float(place["lat"]),
            "longitude": float(place["lon"]),
            "address": place["display_name"],
            "label": short_label(place, prefer_street=starts_with_number),
            "approximate": approximate,
        }
    return None


def short_label(place, prefer_street=False):
    """A short name for a Nominatim match, for labels like "Leave ...".

    A landmark's own name if it has one, otherwise the number and street
    ("10 Example Street"), otherwise the first part of the full address.
    If prefer_street is True (a street number was typed), the number and
    street come first, even when the building has a name.
    """
    address = place.get("address", {})
    name = (place.get("name") or "").strip()
    street = " ".join(part for part in (address.get("house_number"), address.get("road")) if part)
    if prefer_street and address.get("house_number") and street:
        return street
    if name and name != address.get("road"):
        return name
    return street or name or place["display_name"].split(",")[0]


if __name__ == "__main__":
    print("Type an Australian address, suburb or landmark (press Enter on an empty line to stop).")
    while True:
        try:
            # Windows can add an invisible "﻿" marker to the start; remove it.
            text = input("\nPlace: ").replace("﻿", "").strip()
        except EOFError:
            break
        if not text:
            break

        result = geocode(text)
        if result is None:
            print("Sorry, I couldn't find that place in Australia.")
            continue

        print("Matched address:", result["address"])
        print("Coordinates:", result["latitude"], result["longitude"])
        if result["approximate"]:
            print("Note: this match is approximate (the exact address wasn't found).")
