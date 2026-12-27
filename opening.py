"""When is a place open on the day of the trip?

OpenStreetMap gives opening hours as a short text, such as
"Mo-Fr 10:00-16:00; Sa-Su 11:00-16:00; PH off" (PH means public holidays).
Two free libraries do the hard work:
- opening-hours-py reads that text: weekdays, seasons, sunset, exceptions.
- holidays knows the public holidays of every Australian state.

If a place has no hours that can be read, we guess: 9:00 to 17:00 for places that
usually close, and always open for the rest (a beach, a lookout). A guess is never
"confirmed", and the website says so.
"""

import json
import re
from datetime import datetime, time, timedelta
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import holidays
from opening_hours import OpeningHours, ParserError, State

# State borders from OpenStreetMap, simplified to within about 300 m.
BORDERS_FILE = Path(__file__).parent / "state_borders.json"
STATES = ("ACT", "NSW", "VIC", "QLD", "SA", "WA", "TAS", "NT")
TYPICAL_HOURS = "09:00-17:00"
CLOSES_AT_NIGHT = {"Museum", "Art gallery", "Zoo", "Theme park", "Tourist attraction"}
WEEKDAYS = ("Mo", "Tu", "We", "Th", "Fr", "Sa", "Su")
# You can't just walk in: closed for a road trip.
NOT_FOR_VISITORS = re.compile(r"appointment|booking|events? only|not (generally )?open", re.I)


# ---------- Public holidays ----------

@lru_cache(maxsize=1)
def _borders():
    return json.loads(BORDERS_FILE.read_text(encoding="utf-8"))


def _inside(ring, x, y):
    """Is a point inside a closed line? It is if a ray from it crosses the line
    an odd number of times."""
    inside = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) / (y2 - y1) * (x2 - x1):
            inside = not inside
    return inside


@lru_cache(maxsize=2000)
def state_at(latitude, longitude):
    """The state or territory of a point, such as "NSW", or None."""
    for state in STATES:
        for outline, *holes in _borders()[state]:
            if (_inside(outline, longitude, latitude)
                    and not any(_inside(hole, longitude, latitude) for hole in holes)):
                return state
    return None


@lru_cache(maxsize=100)
def _holidays(state, year):
    return dict(holidays.Australia(subdiv=state, years=year, language="en_AU"))


def public_holiday(day, latitude, longitude):
    """The name of the public holiday at a place on this date, or None."""
    return _holidays(state_at(latitude, longitude), day.year).get(day)


# ---------- The hours of one day ----------

def _read(text, day, place, holiday):
    """Read an OpenStreetMap text for one day. Returns the times it is open, as
    a list of (from, until), or None if it can't be read."""
    unquoted = re.sub(r'"[^"]*"', "", text)
    if re.search(r"\bSH\b|\bPH\s*[-+]", unquoted):  # school holidays, "day after a holiday"
        return None
    if holiday:
        # The library only knows national holidays. We only need this one day, so
        # on a holiday that is a Monday, "PH" means the same as "Mo".
        text = "".join(part if part.startswith('"') else re.sub(r"\bPH\b", WEEKDAYS[day.weekday()], part)
                       for part in re.split(r'("[^"]*")', text))
    try:
        # Without a country, any PH that is left never matches: it's no holiday.
        hours = OpeningHours(text, auto_country=False,
                             coords=(place["latitude"], place["longitude"]))
        midnight = datetime.combine(day, time())
        found = list(hours.intervals(midnight, midnight + timedelta(days=1)))
    except ParserError:
        return None
    times = []
    for start, end, state, comment in found:
        if state == State.CLOSED or NOT_FOR_VISITORS.search(comment):
            continue
        # Only words, such as "ask at the shop", say nothing about the time.
        if state == State.UNKNOWN or (comment and end - start >= timedelta(days=1)):
            return None
        if times and times[-1][1] == start:  # the same, with another comment
            start = times.pop()[0]
        times.append((start, end))
    return times


def hours_on(place, day):
    """The hours of a place from stops.py on this date. Returns a dict:
      "times":     [(from, until), ...] with the place's own time zone. Empty if
                   it's closed all day, None if we think it never closes
      "confirmed": True if the map data says so, False if it's (partly) a guess
      "holiday":   the name of the public holiday there, or None
    """
    holiday = public_holiday(day, place["latitude"], place["longitude"])
    text = place.get("opening_hours")
    times = _read(text, day, place, holiday) if text else None
    if times is not None:
        # Hours that don't mention holidays may be wrong on one.
        sure = not holiday or not times or "PH" in text or text.strip() == "24/7"
        return {"times": times, "confirmed": sure, "holiday": holiday}
    if place["kind"] in CLOSES_AT_NIGHT:
        times = _read(TYPICAL_HOURS, day, place, None)
    return {"times": times, "confirmed": False, "holiday": holiday}


def add_hours(places, day):
    """Give every place its "hours" for the day of the trip."""
    for place in places:
        if "hours" not in place:
            place["hours"] = hours_on(place, day)


# ---------- Does a visit fit? ----------

def is_open(place, arrive, leave):
    """Is a place open for the whole visit, not just on arrival?"""
    times = place["hours"]["times"]
    return times is None or any(start <= arrive and leave <= end for start, end in times)


def opens_later(place, arrive, stay):
    """When a place next opens for long enough, if you'd arrive before that. None
    if it's open already, or won't open again that day."""
    if is_open(place, arrive, arrive + stay):
        return None
    return next((start for start, end in place["hours"]["times"]
                 if start > arrive and end - start >= stay), None)


def hours_text(place):
    """The hours in words: "Open 10:00–16:00", "Closed today" or "Usually open all day"."""
    hours = place["hours"]
    if hours["times"] is None:
        return "Usually open all day" if place["setting"] == "outdoor" else "Opening hours not listed"
    if not hours["times"]:
        return "Closed on this day"
    if all(end - start >= timedelta(hours=23) for start, end in hours["times"]):
        return "Open 24 hours"
    spans = [f"{start:%H:%M}–{'24:00' if end.date() > start.date() and end.time() == time() else f'{end:%H:%M}'}"
             for start, end in hours["times"]]
    guess = not place.get("opening_hours") or (not hours["confirmed"] and not hours["holiday"])
    return ("Usually " if guess else "Open ") + " and ".join(spans)
