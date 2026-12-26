"""Find Australian places while someone types, and match what they typed.

Uses Photon (https://photon.komoot.io), a free search-as-you-type service by
komoot with OpenStreetMap data. It can handle small typos. Its terms: "please
be fair - extensive usage will be throttled", and it may not always be there.
So we ask one thing at a time, pause when it's busy, and the website only
searches after a short break in typing.

(Nominatim, in geocode.py, forbids suggestions while typing. We only use it
if Photon can't be reached, for a trip someone has actually asked for.)

What people type is never saved or logged here.
"""

import re
import threading
import time
from difflib import SequenceMatcher

import requests

from geocode import geocode
from stops import _distance_km

PHOTON_URL = "https://photon.komoot.io/api"
USER_AGENT = f"AustralianRoadTripPlanner/0.1 python-requests/{requests.__version__}"
AUSTRALIA_BOX = "112.9,-43.8,153.8,-10.5"

MIN_LETTERS = 3
MAX_OPTIONS = 6
SECONDS_BETWEEN_REQUESTS = 1.0
PAUSE_WHEN_BUSY_S = 20
SAME_PLACE_KM = 2       # two matches this close are the same place to a driver
NEARBY_KM = 100         # a match this close to the other end of the trip is likely meant

# Things on the map nobody plans a trip to.
HIDDEN_KINDS = {"emergency_access_point", "bus_stop", "platform", "stop_position", "atm",
                "lifeguard", "stream", "drain", "parking_entrance", "elevator"}

SHORT_FORMS = {
    "st": "street", "rd": "road", "ave": "avenue", "av": "avenue", "dr": "drive",
    "hwy": "highway", "pde": "parade", "ln": "lane", "ct": "court", "pl": "place",
    "cres": "crescent", "tce": "terrace", "bvd": "boulevard", "blvd": "boulevard",
    "sq": "square", "mt": "mount",
    "nsw": "new south wales", "act": "australian capital territory", "vic": "victoria",
    "qld": "queensland", "sa": "south australia", "wa": "western australia",
    "tas": "tasmania", "nt": "northern territory",
}
STATES = {"New South Wales": "NSW", "Australian Capital Territory": "ACT", "Victoria": "VIC",
          "Queensland": "QLD", "South Australia": "SA", "Western Australia": "WA",
          "Tasmania": "TAS", "Northern Territory": "NT"}

# "5/12a Example Street" -> "12a" and "Example Street"
HOUSE_NUMBER = re.compile(r"^\s*(?:(?:unit|flat|shop)\s+)?(?:\d+[a-z]?\s*/\s*)?"
                          r"(\d+[a-z]?)(?:\s*-\s*\d+[a-z]?)?,?\s+(\D.*)$", re.I)


class PlacesUnavailable(Exception):
    """Photon is busy or can't be reached."""


# ---------- Asking Photon ----------

_session = requests.Session()  # keeps the connection open, which is much faster
_session.headers["User-Agent"] = USER_AGENT
_one_at_a_time = threading.Lock()
_next_request = 0.0


def _ask_photon(text, near, **extra):
    """One polite request. near is a (lat, lon) that results should be close
    to, or None. The text is never part of an error message."""
    global _next_request
    params = {"q": text, "limit": 20, "lang": "en", "countrycode": "AU",
              "bbox": AUSTRALIA_BOX, **extra}
    if near:
        params.update(lat=near[0], lon=near[1])
    with _one_at_a_time:
        wait = _next_request - time.monotonic()
        if wait > 4:
            raise PlacesUnavailable("Photon asked us to slow down.")
        if wait > 0:
            time.sleep(wait)
        _next_request = time.monotonic() + SECONDS_BETWEEN_REQUESTS
        try:
            response = _session.get(PHOTON_URL, params=params, timeout=6)
            if response.status_code in (429, 503):
                _next_request = time.monotonic() + PAUSE_WHEN_BUSY_S
            response.raise_for_status()
            return response.json()["features"]
        except (requests.RequestException, ValueError, KeyError):
            raise PlacesUnavailable("Photon didn't answer.") from None


# ---------- Making sense of the answers ----------

def _words(text):
    """'100 George St, Sydney' -> ['100', 'george', 'street', 'sydney']"""
    text = re.sub(r"['’]", "", text.lower())
    words = [SHORT_FORMS.get(w, w) for w in re.findall(r"[^\W_]+", text)]
    return " ".join(words).split()


def _alike(a, b):
    return SequenceMatcher(None, a, b).ratio()


def _to_option(feature):
    """A Photon answer -> the place details we use, or None to hide it."""
    p = feature["properties"]
    if p.get("osm_value") in HIDDEN_KINDS:
        return None
    number, street = p.get("housenumber", ""), p.get("street", "")
    label = p.get("name") or f"{number} {street}".strip()
    if not label:
        return None
    details = [f"{number} {street}".strip(), p.get("district"), p.get("city")]
    if p.get("type") not in ("city", "state"):
        details.append(p.get("county") if not p.get("city") and not p.get("district") else None)
    state = " ".join(filter(None, [STATES.get(p.get("state"), p.get("state")), p.get("postcode")]))
    detail = ", ".join(dict.fromkeys(d for d in [*details, state] if d and d != label))
    lon, lat = feature["geometry"]["coordinates"]
    return {"label": label, "detail": detail, "latitude": lat, "longitude": lon,
            "approximate": False,
            # Only used in this file:
            "type": p.get("type"), "number": number, "street": street or label,
            "words": _words(f"{label} {detail} {p.get('state', '')}")}


def _has_number(option, number):
    """True if this is the house number we want. '98-102' includes 100."""
    found = option["number"].lower().split("/")[-1].replace(" ", "")
    ends = re.fullmatch(r"(\d+)-(\d+)", found)
    if ends and number.isdigit():
        return int(ends[1]) <= int(number) <= int(ends[2])
    return number.lower() in re.split(r"[,;]", found)


def _on_typed_street(option, typed_words):
    """True if the option's street was typed, allowing for a small typo."""
    first = _words(option["street"])[:1]
    return any(_alike(first[0], word) >= 0.75 for word in typed_words) if first else False


def _options(features):
    options, seen = [], set()
    for option in map(_to_option, features):
        if option and (option["label"], option["detail"]) not in seen:
            seen.add((option["label"], option["detail"]))
            options.append(option)
    return options


def _search(text, near):
    """Returns (options, note), best first. note explains a missing house
    number, otherwise it's None."""
    options = _options(_ask_photon(text, near))
    typed = _words(text)
    address = HOUSE_NUMBER.match(text)
    if address:
        number, rest = address[1], address[2]
        rest_words = _words(rest)
        houses = [o for o in options
                  if _has_number(o, number) and _on_typed_street(o, rest_words)]
        if houses:
            return houses, None
        # "12 Apostles" starts with a number too, but it's a name.
        named = [o for o in options if number.lower() in _words(o["label"])]
        if not named:
            streets = [{**o, "approximate": True}
                       for o in _options(_ask_photon(rest, near, layer="street"))
                       if _on_typed_street(o, rest_words)]
            if streets:
                return streets, (f"Number {number} isn't in the map data. "
                                 "You can use the street instead.")
    # Places named almost exactly like the text first. Otherwise a second
    # Coogee Beach could be hidden below shops with a similar name.
    typed_text = " ".join(typed)
    options.sort(key=lambda o: _alike(" ".join(_words(o["label"])), typed_text) < 0.85)
    return options, None


def _exact_match(text, options, near):
    """The option that is clearly what was typed, or None if we should ask."""
    typed = set(_words(text))
    address = HOUSE_NUMBER.match(text)
    exact = [o for o in options
             if not o["approximate"] and typed <= set(o["words"]) | set(_words(o["number"]))
             and (set(_words(o["label"])) <= typed or (address and _has_number(o, address[1])))]
    if not exact:
        return None
    first = exact[0]

    def km_from(option, place):
        return _distance_km(option["latitude"], option["longitude"], *place)

    others = [o for o in exact[1:]
              if km_from(o, (first["latitude"], first["longitude"])) > SAME_PLACE_KM]
    if first["type"] == "city":  # "Newcastle" means the city, not a suburb elsewhere
        others = [o for o in others if o["type"] == "city"]
    if near and km_from(first, near) <= NEARBY_KM:
        others = [o for o in others if km_from(o, near) <= NEARBY_KM]
    return None if others else first


def _public(option):
    return {key: option[key] for key in ("label", "detail", "latitude", "longitude", "approximate")}


# ---------- For the website ----------

def suggest(text, near=None):
    """Suggestions for text that is still being typed: (options, note)."""
    if len(re.findall(r"[^\W\d_]", text)) < MIN_LETTERS:
        return [], None
    options, note = _search(text.strip(), near)
    return [_public(o) for o in options[:MAX_OPTIONS]], note


def to_place(option):
    """A suggestion -> the same kind of dict that geocode() returns."""
    address = ", ".join(filter(None, [option["label"], option["detail"]]))
    return {"latitude": option["latitude"], "longitude": option["longitude"],
            "label": option["label"], "address": address, "approximate": option["approximate"]}


def match(text, near=None):
    """Match text that was typed without choosing a suggestion.

    Returns (place, options, message). Either place is filled in, because the
    text clearly means one place, or message says what's wrong and options
    lists close matches to choose from (possibly none).
    """
    try:
        options, note = _search(text.strip(), near)
    except PlacesUnavailable:
        place = geocode(text, save=False)
        if place:
            return place, [], None
        return None, [], ("We couldn't find this place in Australia. Check the spelling, "
                          "or add the suburb or state.")
    found = _exact_match(text, options, near)
    if found:
        return to_place(found), [], None
    if options:
        return (None, [_public(o) for o in options[:MAX_OPTIONS]],
                note or "Which place do you mean?")
    return None, [], ("We couldn't find this place in Australia. Check the spelling, "
                      "or add the suburb or state.")
