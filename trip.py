"""Plan a one-day road trip: a start, a destination, a date, a departure time
and a latest arrival time in; a timetable with as many good stops as fit, their
arrival times and the weather out.

Uses route.py (places and driving route), stops.py (tourist spots), opening.py
(opening hours on the day) and weather.py (forecasts).
"""

import math
import re
from datetime import date, datetime, time, timedelta

import requests

from opening import add_hours, hours_text, is_open
from route import (RouteServiceError, ask_for_place, format_duration, get_drive_minutes,
                   get_route)
from stops import ServiceBusyError, find_stops, say
from weather import FORECAST_DAYS, WeatherServiceError, describe, get_weather, timezone_at

MINUTES_PER_STOP = 45        # time spent at each stop
PARKING_MINUTES = 5          # finding a place to park at each stop
MAX_EXTRA_DRIVE_MINUTES = 45  # a stop may add at most this much driving
SAFETY_MINUTES = 3           # keep this much free, as times are rounded
DEFAULT_ARRIVE_BY = time(19, 0)
STOPS_PER_SECTION = 2        # at most this many in each eighth of the drive, for variety
FAVOURITE_POINTS = 1         # extra points for a favourite: worth one more stop
SPARE_TIME_MINUTES = 90      # mention time left over if it's at least this much
MIN_TRIP_KM = 0.5            # closer than this is the same place


# ---------- Reading the date and time ----------

def parse_date(text, today):
    """'today', 'tomorrow', '23/12/2026', '23/12' or '2026-12-23' -> a date.
    Returns None if the text isn't a date we understand."""
    text = text.strip().lower()
    if text == "today":
        return today
    if text == "tomorrow":
        return today + timedelta(days=1)
    try:
        if re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", text):
            return date.fromisoformat("-".join(part.zfill(2) for part in text.split("-")))
        match = re.fullmatch(r"(\d{1,2})/(\d{1,2})(?:/(\d{4}))?", text)
        if match:
            day, month, year = match.groups()
            return date(int(year or today.year), int(month), int(day))
    except ValueError:  # e.g. 31/02
        return None
    return None


def parse_time(text):
    """'8', '8:30', '08:30', '8am', '8:30 PM' or '20:30' -> a time.
    Returns None if the text isn't a time we understand."""
    match = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", text.strip().lower())
    if not match:
        return None
    hour, minute, half = int(match[1]), int(match[2] or 0), match[3]
    if half:
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if half == "pm" else 0)
    if hour > 23 or minute > 59:
        return None
    return time(hour, minute)


def ask_until_valid(question, parse, help_text):
    """Keep asking until the answer can be read. Returns None if input ends."""
    while True:
        try:
            text = input(question).replace("﻿", "")
        except EOFError:
            return None
        value = parse(text)
        if value is not None:
            return value
        print(f"  Sorry, I didn't understand that. {help_text}")


def ask_departure(zone):
    """Ask for the date and departure time (in the start's own time zone).
    Returns a datetime, or None if it's in the past or input ends."""
    now = datetime.now(zone)
    day = ask_until_valid("Date (e.g. tomorrow or 23/12/2026): ",
                          lambda t: parse_date(t, now.date()),
                          "Try 'today', 'tomorrow', 23/12/2026 or 2026-12-23.")
    if day is None:
        return None
    clock = ask_until_valid("Departure time (e.g. 8:00 or 8 AM): ", parse_time,
                            "Try 8:00, 8 AM or 14:30.")
    if clock is None:
        return None

    departure = datetime.combine(day, clock, tzinfo=zone)
    # "Today" means today at the start, which can differ from this computer's date.
    print(f"  Leaving {departure:%A %d %B %Y at %H:%M} ({departure:%Z}, the start's local time).")
    problem, note = check_departure(departure)
    if problem:
        print(f"\n{problem}")
        return None
    if note:
        print(f"\nNote: {note}")
    return departure


def check_departure(departure):
    """Check a departure (a datetime with the start's time zone).

    Returns (problem, note): problem is a reason the trip can't be planned
    (or None), note is something to tell the user (or None).
    """
    now = datetime.now(departure.tzinfo)
    if departure < now:
        return (f"That departure ({departure:%a %d %b %Y, %H:%M}) is in the past. "
                f"Please choose a time from now on."), None
    last_forecast_day = now.date() + timedelta(days=FORECAST_DAYS - 1)
    if departure.date() > last_forecast_day:
        return None, (f"Weather forecasts only reach {FORECAST_DAYS} days ahead "
                      f"(up to {last_forecast_day:%a %d %b}). The plan will be made, "
                      f"but it can't include the weather yet.")
    return None, None


# ---------- Choosing the stops ----------

def choose_stops(good_stops, start, end, departure, minutes, favourites=()):
    """Pick the stops that make the best day in this many minutes, driving
    after departure, driving included. Returns them in driving order.
    good_stops must be sorted with the best first, and have their "hours".

    Every stop counts for 1 point, plus up to about 1 more for being popular.
    So more stops usually win, but not by swapping a favourite for two that
    hardly anyone visits. The names in favourites (from stop_agent.py) count for more.
    """
    per_section, options = {}, []
    for stop in good_stops:
        if stop["hours"]["times"] == []:  # closed that day: leave room for another
            continue
        per_section[stop["section"]] = per_section.get(stop["section"], 0) + 1
        if per_section[stop["section"]] <= STOPS_PER_SECTION:
            options.append(stop)
    if not options:
        return []
    options.sort(key=lambda stop: stop["km_along"])

    # Real driving times between the start (0), the options and the end (last).
    places = [start, *options, end]
    drive = get_drive_minutes([(p["latitude"], p["longitude"]) for p in places])
    last = len(places) - 1

    def leg(a, b):
        return math.inf if drive[a][b] is None else math.ceil(drive[a][b])

    def visit_fits(stop, left, drives):
        """Is a place open for the whole visit, if we leave it this many minutes
        after departure? We round every drive up, so with this many drives we may
        really be there a few minutes earlier."""
        leave = departure + timedelta(minutes=left)
        return is_open(stop, leave - timedelta(minutes=MINUTES_PER_STOP + drives), leave)

    # best[place] = {minutes used on arrival: (points, stops so far)}. We go
    # through the places in driving order and keep the best way to reach each
    # one at each time, so we don't have to try every possible combination.
    best = {0: {0: (0.0, [])}}
    for here in range(1, last + 1):
        best[here] = {}
        if here < last:
            stop = options[here - 1]
            if leg(0, here) + leg(here, last) - leg(0, last) > MAX_EXTRA_DRIVE_MINUTES:
                continue
            points = 1 + math.log10(1 + stop["page_views"]) / 3
            points += FAVOURITE_POINTS if stop["name"] in favourites else 0
            cost, visit = PARKING_MINUTES + MINUTES_PER_STOP, [stop]
        else:
            points, cost, visit = 0, 0, []
        for before in range(here):
            for used, (total, stops) in best[before].items():
                now = used + leg(before, here) + cost
                if here < last and not visit_fits(stop, now, len(stops) + 1):
                    continue
                if now <= minutes and total + points > best[here].get(now, (-1,))[0]:
                    best[here][now] = (total + points, stops + visit)
    # The most points; if that's equal, the shortest day.
    ways = sorted(best[last].items(), key=lambda way: (-way[1][0], way[0]))
    return ways[0][1][1] if ways else []


def fit_stops(options, direct, start, end, departure, latest, favourites=()):
    """Choose the stops that fit, and work out the real drive through them.
    options: see choose_stops. direct: the route without stops. Returns (route,
    rows, arrival, totals), see plan_times."""
    minutes = (latest.timestamp() - departure.timestamp()) / 60 - SAFETY_MINUTES
    while True:
        stops = choose_stops(options, start, end, departure, minutes, favourites)
        route = direct
        if stops:  # the real drive, through every stop
            say("Working out the drive through the stops...")
            route = get_route(start["latitude"], start["longitude"], end["latitude"],
                              end["longitude"], [(s["latitude"], s["longitude"]) for s in stops])
            if route is None:
                raise RouteServiceError("No route through the stops.")
        rows, arrival, totals = plan_times(route, stops, departure)
        # Rare: the real drive differs so much that a place is closed. Choose without it.
        closed = [r["stop"] for r in rows if not is_open(r["stop"], r["arrive_at"], r["leave_at"])]
        if not closed:
            return route, rows, arrival, totals
        options = [s for s in options if s not in closed]


# ---------- Working out the times ----------

def plan_times(route, stops, departure):
    """Work out arrival and leaving times, in whole minutes after departure.

    route is the drive through all the stops. Each stop takes the drive there,
    PARKING_MINUTES to park and MINUTES_PER_STOP to look around.
    """
    legs = [round(minutes) for minutes in route["leg_minutes"]]
    clock = 0  # minutes since departure
    rows = []
    for stop, drive in zip(stops, legs):
        arrive = clock + drive + PARKING_MINUTES
        clock = arrive + MINUTES_PER_STOP
        rows.append({"stop": stop, "drive": drive,
                     "arrive_at": departure + timedelta(minutes=arrive),
                     "leave_at": departure + timedelta(minutes=clock)})
    clock += legs[-1]
    totals = {
        "drive": sum(legs),
        "parking": PARKING_MINUTES * len(rows),
        "at_stops": MINUTES_PER_STOP * len(rows),
        "trip": clock,
    }
    # The pieces must add up to the whole trip.
    assert totals["drive"] + totals["parking"] + totals["at_stops"] == totals["trip"]
    return rows, departure + timedelta(minutes=clock), totals


# ---------- Showing the plan ----------

def clock_text(moment, weather, home_zone_name):
    """Local time like 09:15, plus the zone if it differs from the start's."""
    local = weather["local_time"] if weather else moment
    text = f"{local:%H:%M}"
    zone = local.tzname()
    return text if zone == home_zone_name else f"{text} {zone}"


def show_timetable(start, end, route, departure, rows, arrival, totals, weather):
    home = departure.tzname()
    w_start, *w_stops, w_end = weather
    print(f"\n=== Your day trip, {departure:%A %d %B %Y} ===")
    print(f"{route['distance_km']:.0f} km, {format_duration(totals['drive'])} "
          f"of driving. Times are local ({home}).\n")

    print(f"{clock_text(departure, w_start, home):<7}  Leave {start['label']}")
    if w_start:
        print(f"{'':7}  Weather: {describe(w_start)}")
    for number, (row, w) in enumerate(zip(rows, w_stops), 1):
        stop = row["stop"]
        print(f"\n{clock_text(row['arrive_at'], w, home):<7}  Stop {number}: {stop['name']}  "
              f"[{stop['setting']}]")
        print(f"{'':7}  {stop['description']}")
        print(f"{'':7}  {hours_text(stop)}"
              f"{'' if stop['hours']['confirmed'] else ' (hours not confirmed)'}")
        print(f"{'':7}  {row['drive']} min drive + {PARKING_MINUTES} min to park "
              f"({stop['distance_from_road_km']} km off the road). "
              f"Stay {MINUTES_PER_STOP} min, leave at {row['leave_at']:%H:%M}.")
        if w:
            print(f"{'':7}  Weather: {describe(w)}")

    print(f"\n{clock_text(arrival, w_end, home):<7}  Arrive at {end['label']}")
    if w_end:
        print(f"{'':7}  Weather: {describe(w_end)}")

    print(f"\nCheck: {totals['drive']} min driving + {totals['parking']} min to park + "
          f"{totals['at_stops']} min at stops = {totals['trip']} min "
          f"({format_duration(totals['trip'])}). "
          f"{departure:%H:%M} + {format_duration(totals['trip'])} = {arrival:%H:%M}.")
    if arrival.date() != departure.date():
        print("Warning: this plan ends after midnight. Consider leaving earlier.")


def main():
    start = ask_for_place("Start")
    end = ask_for_place("Destination") if start else None
    if not (start and end):
        return 1

    zone = timezone_at(start["latitude"], start["longitude"])
    departure = ask_departure(zone)
    if departure is None:
        return 1
    arrive_by = ask_until_valid("Arrive by (e.g. 19:00 or 7 PM): ", parse_time,
                                "Try 19:00 or 7 PM.")
    if arrive_by is None:
        return 1

    try:
        plan = plan_trip(start, end, departure, arrive_by)
    except TripProblem as problem:
        print(f"\n{problem}")
        return 1
    if plan["stops_note"]:
        print(f"\n{plan['stops_note']}")
    if plan["weather_error"]:
        print(f"\n{plan['weather_error']} The plan is shown without weather.")
    show_timetable(start, end, plan["route"], departure, plan["rows"], plan["arrival"],
                   plan["totals"], plan["weather"])
    return 0


def plan_trip(start, end, departure, arrive_by=DEFAULT_ARRIVE_BY):
    """Plan the day: route, stops, times and weather.

    start and end are results of geocode() or places.to_place(); departure is a
    datetime with the start's time zone; arrive_by is a time on the same day,
    local to the destination. Raises TripProblem if there is no driving route
    or not enough time to drive it. Otherwise returns a dict with "latest" (the
    arrive_by moment), "stops_note" (a message about the stops, or None),
    "route" (through all the stops), "rows" (one per stop, see plan_times), "arrival", "totals", "weather" (start, each stop, destination; None if unavailable),
    "weather_error" (a message, or None), "shortlist" and "good" (other places along
    the way, see find_stops; both agents choose from them) and "direct_route" (no stops).
    Progress messages go through stops.say().
    """
    say("Getting the driving route...")
    route = get_route(start["latitude"], start["longitude"], end["latitude"], end["longitude"])
    if route is None:
        raise TripProblem("There's no driving route between those places.")
    if route["distance_km"] < MIN_TRIP_KM:
        raise TripProblem("The start and destination are the same place, or right next to "
                          "each other. Please choose two different places.")

    end_zone = timezone_at(end["latitude"], end["longitude"])
    latest = datetime.combine(departure.date(), arrive_by, tzinfo=end_zone)
    drive = round(route["duration_minutes"])
    minutes = (latest.timestamp() - departure.timestamp()) / 60
    if minutes < drive:
        earliest = (departure + timedelta(minutes=drive)).astimezone(end_zone)
        raise TripProblem(
            f"There isn't enough time for this drive. Without any stops it takes "
            f"{format_duration(drive)}, so leaving at {departure:%H:%M} you'd arrive around "
            f"{earliest:%H:%M}{' the next day' if earliest.date() > latest.date() else ''}, "
            f"after your arrive-by time of {latest:%H:%M}. Leave earlier or arrive later.")
    say(f"Route: {route['distance_km']:.0f} km. Looking for stops...")

    found = find_stops(route["points"])
    good = found["good"]
    add_hours(good + [p for section in found["shortlist"] for p in section["options"]],
              departure.date())
    direct = route
    route, rows, arrival, totals = fit_stops(good, direct, start, end, departure, latest)

    spare = round((latest - arrival).total_seconds() / 60)
    stops_note = None
    if not good:
        stops_note = ("We found no well-known sights along this route that are worth a "
                      "detour, so this is just the drive.")
    elif not rows:
        stops_note = ("There's no time for a stop if you want to arrive by "
                      f"{latest:%H:%M}. Leave earlier or arrive later to add some.")
    elif spare >= SPARE_TIME_MINUTES:
        stops_note = (f"You'd arrive {format_duration(spare)} before your arrive-by time. "
                      "The other places we found are less popular, too far out of the way "
                      "or closed when you could be there, so we left them out.")

    # Weather for the start, every stop and the destination, in one request.
    say("Getting the weather forecast...")
    places = ([{**start, "arrival": departure}]
              + [{**r["stop"], "arrival": r["arrive_at"]} for r in rows]
              + [{**end, "arrival": arrival}])
    weather_error = None
    try:
        weather = get_weather(places)
    except WeatherServiceError as error:
        weather_error = str(error)
        weather = [None] * len(places)

    return {"latest": latest, "stops_note": stops_note, "route": route, "rows": rows,
            "arrival": arrival, "totals": totals, "weather": weather,
            "weather_error": weather_error, "shortlist": found["shortlist"],
            "good": good, "direct_route": direct}


class TripProblem(Exception):
    """A reason the trip can't be planned, written for the user to read."""


def plan_day(start, end, day, leave_at, arrive_by):
    """Plan a trip between two places on a date (used by the website).

    leave_at is local time at the start, arrive_by at the destination. Returns
    plan_trip()'s dict plus "start", "end", "departure" and "note" (a message
    for the user, or None). Raises TripProblem with a friendly message if the
    trip can't be planned. Online services can still raise RouteServiceError,
    ServiceBusyError, WeatherServiceError or requests.RequestException.
    """
    zone = timezone_at(start["latitude"], start["longitude"])
    departure = datetime.combine(day, leave_at, tzinfo=zone)
    problem, note = check_departure(departure)
    if problem:
        raise TripProblem(problem)
    plan = plan_trip(start, end, departure, arrive_by)
    return {"start": start, "end": end, "departure": departure, "note": note, **plan}


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RouteServiceError, ServiceBusyError, WeatherServiceError) as error:
        print(error, "Please try again later.")
    except requests.RequestException as error:
        print(f"Could not reach an online service ({error}). Please try again later.")
    raise SystemExit(1)
