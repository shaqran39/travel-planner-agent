"""Plan a one-day road trip: a start, a destination, a date and a departure
time in; a timetable with 4 stops, arrival times and weather out.

Uses route.py (places and driving route), stops.py (tourist spots) and
weather.py (forecasts).
"""

import re
from datetime import date, datetime, time, timedelta

import requests

from geocode import geocode
from route import RouteServiceError, ask_for_place, format_duration, get_route
from stops import ServiceBusyError, find_stops, say
from weather import FORECAST_DAYS, WeatherServiceError, describe, get_weather, timezone_at

STOPS_PER_DAY = 4            # 8 is too many for one day
MINUTES_PER_STOP = 45        # time spent at each stop
DETOUR_FIXED_MINUTES = 10    # leaving the main road, parking, getting back on
DETOUR_MINUTES_PER_KM = 3    # per km off the road: 2 km (there and back) at about 40 km/h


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


# ---------- Working out the times ----------

def plan_times(route, stops, departure):
    """Work out arrival and leaving times, in whole minutes after departure.

    Driving time to a stop is the route's driving time, shared out by how far
    along the route the stop is. Each stop adds a detour (to get off the main
    road and back) and MINUTES_PER_STOP at the stop.
    """
    total_drive = round(route["duration_minutes"])
    clock = 0          # minutes since departure
    driven = 0         # driving minutes used so far (along the main route)
    rows = []
    for stop in stops:
        share = min(stop["km_along"] / route["distance_km"], 1)
        drive_to_here = round(total_drive * share)
        detour = round(DETOUR_FIXED_MINUTES + DETOUR_MINUTES_PER_KM * stop["distance_from_road_km"])
        detour_in = detour // 2           # half the detour on the way in...
        detour_out = detour - detour_in   # ...half on the way back to the road

        clock += (drive_to_here - driven) + detour_in
        arrive = clock
        clock += MINUTES_PER_STOP + detour_out
        rows.append({"stop": stop, "arrive": arrive, "leave": clock,
                     "drive": drive_to_here - driven, "detour": detour})
        driven = drive_to_here

    clock += total_drive - driven
    totals = {
        "drive": total_drive,
        "detours": sum(r["detour"] for r in rows),
        "at_stops": MINUTES_PER_STOP * len(rows),
        "trip": clock,
    }
    # The pieces must add up to the whole trip.
    assert totals["drive"] + totals["detours"] + totals["at_stops"] == totals["trip"]
    for r in rows:
        r["arrive_at"] = departure + timedelta(minutes=r["arrive"])
        r["leave_at"] = departure + timedelta(minutes=r["leave"])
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
    print(f"{route['distance_km']:.0f} km, {format_duration(route['duration_minutes'])} "
          f"of driving without stops. Times are local ({home}).\n")

    print(f"{clock_text(departure, w_start, home):<7}  Leave {start['label']}")
    if w_start:
        print(f"{'':7}  Weather: {describe(w_start)}")
    for number, (row, w) in enumerate(zip(rows, w_stops), 1):
        stop = row["stop"]
        print(f"\n{clock_text(row['arrive_at'], w, home):<7}  Stop {number}: {stop['name']}  "
              f"[{stop['setting']}]")
        print(f"{'':7}  {stop['description']}")
        print(f"{'':7}  {row['drive']} min drive + {row['detour'] // 2} min detour to get here "
              f"({stop['distance_from_road_km']} km off the road). "
              f"Stay {MINUTES_PER_STOP} min, leave at {row['leave_at']:%H:%M}.")
        if w:
            print(f"{'':7}  Weather: {describe(w)}")

    print(f"\n{clock_text(arrival, w_end, home):<7}  Arrive at {end['label']}")
    if w_end:
        print(f"{'':7}  Weather: {describe(w_end)}")

    print(f"\nCheck: {totals['drive']} min driving + {totals['detours']} min of detours + "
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

    plan = plan_trip(start, end, departure)
    if plan is None:
        print("Sorry, there is no driving route between those places.")
        return 1
    if not plan["rows"]:
        print("No tourist spots found along this route, so the plan has no stops.")
    if plan["weather_error"]:
        print(f"\n{plan['weather_error']} The plan is shown without weather.")
    show_timetable(start, end, plan["route"], departure, plan["rows"], plan["arrival"],
                   plan["totals"], plan["weather"])
    return 0


def plan_trip(start, end, departure):
    """Plan the day: route, stops, times and weather.

    start and end are results of geocode(); departure is a datetime with the
    start's time zone. Returns None if there is no driving route, otherwise
    a dict with "route", "rows" (one per stop, see plan_times), "arrival",
    "totals", "weather" (start, each stop, destination; None if unavailable)
    and "weather_error" (a message, or None).
    Progress messages go through stops.say().
    """
    say("Getting the driving route...")
    route = get_route(start["latitude"], start["longitude"], end["latitude"], end["longitude"])
    if route is None:
        return None
    say(f"Route: {route['distance_km']:.0f} km. Looking for stops...")

    stops = find_stops(route["points"], number_of_stops=STOPS_PER_DAY)["best"]
    rows, arrival, totals = plan_times(route, stops, departure)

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

    return {"route": route, "rows": rows, "arrival": arrival, "totals": totals,
            "weather": weather, "weather_error": weather_error}


class TripProblem(Exception):
    """A reason the trip can't be planned, written for the user to read."""


def plan_from_text(start_text, end_text, day, clock):
    """Plan a trip from what someone typed: two place names, a date and a time.

    The time is local time at the start. Returns plan_trip()'s dict plus
    "start", "end", "departure" and "note" (a message for the user, or None).
    Raises TripProblem with a friendly message if the trip can't be planned.
    Online services can still raise RouteServiceError, ServiceBusyError,
    WeatherServiceError or requests.RequestException.
    """
    if not start_text.strip() or not end_text.strip():
        raise TripProblem("Please enter both a start and a destination.")

    say("Finding your start and destination...")
    start = geocode(start_text)
    if start is None:
        raise TripProblem("We couldn't find the start in Australia. "
                          "Try adding the suburb or state.")
    end = geocode(end_text)
    if end is None:
        raise TripProblem("We couldn't find the destination in Australia. "
                          "Try adding the suburb or state.")

    departure = datetime.combine(day, clock, tzinfo=timezone_at(start["latitude"], start["longitude"]))
    problem, note = check_departure(departure)
    if problem:
        raise TripProblem(problem)

    plan = plan_trip(start, end, departure)
    if plan is None:
        raise TripProblem("There's no driving route between those places.")
    return {"start": start, "end": end, "departure": departure, "note": note, **plan}


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RouteServiceError, ServiceBusyError, WeatherServiceError) as error:
        print(error, "Please try again later.")
    except requests.RequestException as error:
        print(f"Could not reach an online service ({error}). Please try again later.")
    raise SystemExit(1)
