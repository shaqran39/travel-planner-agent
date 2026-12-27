"""The web server for the road trip planner.

Run it with:  uvicorn server:app --port 8000
Then open http://localhost:8000 in a browser.

It serves the website (the files in static/) and one API:
  POST /api/suggest  with JSON {"text", "near"}: places that match the text
  POST /api/plan     with JSON {"start", "destination", "date", "time", "arrive_by"}
                     and maybe "test_weather" ("storm" or "rain", for demos)
  POST /api/change   with JSON {"trip_id", "suggestion"}: use a suggested change
The plan is streamed as one JSON message per line ("NDJSON"):
  {"type": "progress", "step": "...", "message": "..."}   (many, while working)
  {"type": "result", "trip": {...}}                       (once, when it's planned)
  {"type": "error", "message": "..."}                     (instead, if it fails)
  {"type": "choose", "fields": {...}}                     (instead, if a typed place
                                                           could mean several places)
After the result, if rain or storms are likely at a stop that may be outdoors, the
weather agent (weather_agent.py) looks at those stops:
  {"type": "checking"}
  {"type": "suggestion", "suggestion": {...}}             (one per stop)
  {"type": "check_error", "message": "..."}               (if the agent can't work)
  {"type": "checked"}
A suggestion never changes the trip. Only /api/change does, when the visitor asks
for it. It answers with the same kinds of messages, or with
  {"type": "change_error", "message": "..."}              (the trip stays as it was)
The stops' descriptions follow as soon as each one is ready (saved ones first):
  {"type": "description", "stop": 1, "found": true, "text": "...", ...}
  {"type": "descriptions_error", "message": "..."}        (if they can't be written)

The planning itself happens in trip.py and the writing in describe.py; this
file only passes messages along and turns them into JSON for the browser. What
people type isn't logged or saved in a file. A planned trip stays in memory for
at most 3 hours, so that suggestions can be used, and is then forgotten. That's also why /api/suggest is a POST: the server
prints the address of every request, and a GET would have the text in it.
"""

import asyncio
import json
import secrets
import threading
import traceback
from datetime import date, time
from pathlib import Path
from time import monotonic
from typing import Literal

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import places
from describe import describe_stops, saved_description
from guides import GuideError
from route import RouteServiceError
from stops import ServiceBusyError, progress_reporter, simplify
from trip import MINUTES_PER_STOP, PARKING_MINUTES, TripProblem, clock_text, plan_day
from weather import WeatherServiceError, describe, get_weather, rain_likely, weather_kind
from weather_agent import (Cancelled, _forecasts, apply_change, explain_steps,
                           find_change_problems, look_after_stop, needs_check, pretend_weather)

STATIC = Path(__file__).parent / "static"
MAP_LINE_TOLERANCE_KM = 0.02  # route line for the map: within 20 m of the real road

app = FastAPI(title="Australian Road Trip Planner", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")

# One trip is planned at a time. The free services we use ask for light use,
# and our cache files aren't made for two writers at once.
planning_lock = threading.Lock()
# The weather agent and the descriptions share their own lock: the AI also handles
# one trip at a time, but someone else's trip can be planned in the meantime.
writing_lock = threading.Lock()


class Point(BaseModel):
    """A location in Australia."""
    latitude: float = Field(ge=-44, le=-9)
    longitude: float = Field(ge=112, le=154)


class PickedPlace(Point):
    """A suggestion that was chosen, sent back as we gave it."""
    label: str = Field(max_length=200)
    detail: str = Field(max_length=400)
    approximate: bool = False


class TypedPlace(BaseModel):
    text: str = Field(max_length=200)
    picked: PickedPlace | None = None  # None: typed without choosing a suggestion


class TripRequest(BaseModel):
    start: TypedPlace
    destination: TypedPlace
    date: date
    time: time
    arrive_by: time
    test_weather: Literal["storm", "rain"] | None = None  # pretend weather, for demos


class ChangeRequest(BaseModel):
    trip_id: str = Field(max_length=40)
    suggestion: int = Field(ge=0)


class SuggestRequest(BaseModel):
    text: str = Field(max_length=200)
    near: Point | None = None  # the other end of the trip, if it's known


# ---------- Trips in memory ----------

MAX_TRIPS = 100
KEEP_TRIP_SECONDS = 3 * 3600


class Trip:
    """A planned trip and the agent's suggestions for it."""

    def __init__(self, plan, test_weather=None):
        self.id = secrets.token_urlsafe(16)  # can't be guessed by others
        self.plan = plan
        self.test_weather = test_weather
        self.forecast = get_weather
        self.records = []        # everything the agent did; a suggestion's id is its place here
        self.outdated = set()    # ids of suggestions that no longer fit the trip
        self.used = set()        # ids of suggestions the visitor used
        self.changes = []        # the changes made, in words
        self.lock = threading.Lock()  # one change at a time
        self.last_used = monotonic()

    def stops(self):
        return [row["stop"] for row in self.plan["rows"]]

    def current(self):
        """The suggestions that still count: (id, record) pairs."""
        return [(i, r) for i, r in enumerate(self.records) if i not in self.outdated]


_trips = {}
_trips_lock = threading.Lock()


def _remember(trip):
    with _trips_lock:
        now = monotonic()
        for old in [t for t in _trips.values() if now - t.last_used > KEEP_TRIP_SECONDS]:
            del _trips[old.id]
        while len(_trips) >= MAX_TRIPS:
            del _trips[min(_trips.values(), key=lambda t: t.last_used).id]
        _trips[trip.id] = trip


def _recall(trip_id):
    with _trips_lock:
        trip = _trips.get(trip_id)
        if trip is None or monotonic() - trip.last_used > KEEP_TRIP_SECONDS:
            return None
        trip.last_used = monotonic()
        return trip


# ---------- Turning a plan into JSON ----------

def _weather_json(weather):
    if weather is None:
        return {"available": False, "summary": "No weather available.", "kind": "unknown",
                "wet": None}
    data = {"available": weather["available"], "summary": describe(weather),
            "kind": weather_kind(weather), "wet": rain_likely(weather),
            "test": bool(weather.get("test_data"))}
    if weather["available"]:
        data.update({key: weather[key] for key in
                     ("temperature_c", "rain_chance_percent", "wind_kmh", "description")})
    else:
        data["reason"] = weather["reason"]
    return data


def _place_json(place, moment, weather, home):
    return {
        "label": place["label"],
        "address": place["address"],
        "approximate": place["approximate"],
        "lat": place["latitude"],
        "lon": place["longitude"],
        "time": clock_text(moment, weather, home),
        "weather": _weather_json(weather),
    }


def _suggestion_json(trip, number, record):
    """One suggestion of the weather agent, with its steps in plain English."""
    names = [stop["name"] for stop in trip.stops()]
    place = record["new_place"]
    return {
        "id": number,
        "stop": names.index(record["stop"]) + 1 if record["stop"] in names else None,
        "stop_name": record["stop"],
        "setting": record["setting"],
        "decision": record["decision"],
        "used": number in trip.used,
        "problem": record["problem"],
        "test": record["test_data"],
        "reason": record["reason"],
        "new_place": place and {"name": place["name"], "about": place["description"],
                                "setting": place["setting"]},
        "steps": explain_steps(record),
    }


def trip_json(trip):
    """Everything the browser needs to show the trip."""
    plan = trip.plan
    departure, route, totals = plan["departure"], plan["route"], plan["totals"]
    home = departure.tzname()
    w_start, *w_stops, w_end = plan["weather"]

    stops = []
    for number, (row, weather) in enumerate(zip(plan["rows"], w_stops), 1):
        stop = row["stop"]
        stops.append({
            "number": number,
            "name": stop["name"],
            "description": stop["description"],
            "kind": stop["kind"],
            "setting": stop["setting"],
            "url": stop["url"],
            "link_name": "Wikipedia" if "wikipedia.org" in stop["url"] else "OpenStreetMap",
            "lat": stop["latitude"],
            "lon": stop["longitude"],
            "distance_from_road_km": stop["distance_from_road_km"],
            "arrive": clock_text(row["arrive_at"], weather, home),
            "leave": f"{row['leave_at']:%H:%M}",
            "drive_minutes": row["drive"],
            "parking_minutes": PARKING_MINUTES,
            "stay_minutes": MINUTES_PER_STOP,
            "weather": _weather_json(weather),
        })

    return {
        "id": trip.id,
        "test_weather": trip.test_weather,
        "changes": trip.changes,
        "suggestions": [_suggestion_json(trip, i, record) for i, record in trip.current()],
        "date_text": f"{departure:%A} {departure.day} {departure:%B %Y}",
        "timezone": home,
        "arrive_by": f"{plan['latest']:%H:%M}",
        "stops_note": plan["stops_note"],
        "distance_km": round(route["distance_km"]),
        "drive_minutes": totals["drive"],
        "parking_minutes": totals["parking"],
        "stop_minutes": totals["at_stops"],
        "trip_minutes": totals["trip"],
        "last_drive_minutes": totals["drive"] - sum(s["drive_minutes"] for s in stops),
        "start": _place_json(plan["start"], departure, w_start, home),
        "end": _place_json(plan["end"], plan["arrival"], w_end, home),
        "stops": stops,
        "route": [[round(lat, 5), round(lon, 5)]
                  for lat, lon in simplify(route["points"], MAP_LINE_TOLERANCE_KM)],
        "note": plan["note"],
        "weather_error": plan["weather_error"],
    }


# ---------- Progress messages ----------

def _step(message):
    """Which of the four main steps a progress message belongs to."""
    if message.startswith("Finding your start") or message.startswith("Another trip"):
        return "places"
    if message.startswith("Getting the driving route"):
        return "route"
    if message.startswith("Getting the weather"):
        return "weather"
    return "stops"


def _description_json(number, result):
    """One description for the browser. number is the stop's number."""
    if result["source"] is None:
        return {"type": "description", "stop": number, "found": False}
    site, page = result["source"].split(": ", 1)  # "Wikivoyage: Goulburn"
    return {"type": "description", "stop": number, "found": True,
            "text": result["description"], "quoted": result["made_by"] == "quote",
            "source": site, "page": page, "url": result["url"],
            "licence": result["licence"]}


def _send_descriptions(stops, send, cancelled):
    """Send each stop's description when it's ready. stops: (number, stop) pairs."""
    try:
        for position, result in describe_stops([stop for _, stop in stops]):
            send(_description_json(stops[position][0], result))
            if cancelled():  # don't keep the AI busy for nobody
                return
    except GuideError as error:
        send({"type": "descriptions_error", "message": str(error)})
    except (ServiceBusyError, requests.RequestException):
        send({"type": "descriptions_error",
              "message": "The travel guides aren't answering. Please try again later."})
    except Exception:
        traceback.print_exc()
        send({"type": "descriptions_error",
              "message": "Something went wrong while writing them."})


# ---------- The weather agent ----------

def _stops_to_check(trip):
    """Positions of stops with bad weather that have no suggestion yet. A stop the
    visitor swapped in was checked before it was suggested."""
    done = {name for _, r in trip.current() for name in (r["stop"], r["new_stop"])}
    return [p for p in needs_check(trip.plan) if trip.stops()[p]["name"] not in done]


def _check_stops(trip, plan, positions, send, cancelled):
    """Ask the agent about these stops, and send each suggestion when it's ready."""
    try:
        for position in positions:
            taken = [r["new_stop"] for _, r in trip.current() if r["new_stop"]]
            record = look_after_stop(plan, position, plan["weather"][position + 1],
                                     trip.forecast, taken, cancelled)
            with trip.lock:
                if cancelled():  # the trip was changed in the meantime
                    return
                trip.records.append(record)
                message = _suggestion_json(trip, len(trip.records) - 1, record)
            send({"type": "suggestion", "suggestion": message})
    except Cancelled:
        return
    except GuideError as error:
        send({"type": "check_error", "message": str(error)})
    except (RouteServiceError, ServiceBusyError, WeatherServiceError, requests.RequestException):
        send({"type": "check_error", "message": "One of the free online services isn't answering."})
    except Exception:
        traceback.print_exc()
        send({"type": "check_error", "message": "Something went wrong while checking."})
    send({"type": "checked"})


def _after_the_trip(trip, plan, send, visitor_left):
    """Everything that follows once the trip is on the visitor's screen: saved
    descriptions, the weather agent (only for bad weather), and new descriptions.
    Problems here never become a trip error."""
    progress_reporter.set(lambda message: None)  # the page shows its own status

    def cancelled():
        return visitor_left.is_set() or trip.plan is not plan

    waiting = []
    for number, row in enumerate(plan["rows"], 1):
        saved = saved_description(row["stop"])
        if saved:
            send(_description_json(number, saved))
        else:
            waiting.append((number, row["stop"]))
    positions = _stops_to_check(trip)
    if positions:
        send({"type": "checking"})
    elif not waiting:
        return
    while not writing_lock.acquire(timeout=1):
        if cancelled():
            return
    try:
        if positions:
            _check_stops(trip, plan, positions, send, cancelled)
        if waiting and not cancelled():
            _send_descriptions(waiting, send, cancelled)
    finally:
        writing_lock.release()


def _use_test_weather(trip):
    """Put pretend weather at every stop that isn't indoors, for demos."""
    outside = [stop for stop in trip.stops() if stop["setting"] != "indoor"]
    trip.forecast = pretend_weather(outside, trip.test_weather)
    if trip.plan["weather_error"] is None:
        trip.plan = {**trip.plan, "weather": _forecasts(trip.plan, trip.forecast)}


def _change_in_background(trip, number, send, visitor_left):
    """Use one suggestion: change the trip, then carry on as after planning."""
    progress_reporter.set(lambda message: None)
    try:
        with trip.lock:
            record = dict(trip.current()).get(number)
            if record is None or number in trip.used or record["decision"] == "keep":
                send({"type": "change_error",
                      "message": "This suggestion can't be used any more. Your trip hasn't changed."})
                return
            plan, problems, warnings = apply_change(trip.plan, record, trip.forecast)
            if plan is None:
                send({"type": "change_error", "message":
                      f"This change doesn't fit any more: {'; '.join(problems)}. Your trip hasn't changed."})
                return
            # Other suggestions were made for the old times. Forget the ones that
            # don't fit now; those stops are checked again if they still need it.
            outdated = set()
            weather = {row["stop"]["name"]: rain_likely(w)
                       for row, w in zip(plan["rows"], plan["weather"][1:])}
            for i, other in trip.current():
                if i == number or i in trip.used:
                    continue
                if (weather.get(other["stop"]) != other["problem"] or other["decision"] == "swap"
                        and find_change_problems(plan, other)[0] is None):
                    outdated.add(i)
            trip.plan = plan
            trip.used.add(number)
            trip.outdated |= outdated
            text = (f"Swapped {record['stop']} for {record['new_stop']}." if record["new_stop"]
                    else f"Skipped {record['stop']}.")
            if warnings:
                text += f" You're earlier now: {'; '.join(warnings)}. Leaving later may help."
            trip.changes = trip.changes + [text]
            message = {"type": "result", "trip": trip_json(trip)}
        send(message)
        _after_the_trip(trip, plan, send, visitor_left)
    except (RouteServiceError, WeatherServiceError, requests.RequestException):
        send({"type": "change_error", "message": "A free online service we need isn't answering. "
                                                 "Your trip hasn't changed. Please try again."})
    except Exception:
        traceback.print_exc()
        send({"type": "change_error",
              "message": "Something went wrong on our side. Your trip hasn't changed."})
    finally:
        send(None)  # the end


def _find_places(request):
    """The start and destination of a request: (places, questions). A place
    that isn't clear is missing from places, and has a question instead."""
    found, questions = {}, {}
    typed = {"start": request.start, "destination": request.destination}
    for field, place in typed.items():
        if place.picked:
            found[field] = places.to_place(place.picked.model_dump())
    for field, place in typed.items():
        if field in found:
            continue
        # Prefer matches close to the other end of the trip, if that's known.
        near = next(((p["latitude"], p["longitude"]) for p in found.values()), None)
        match, options, message = places.match(place.text, near)
        if match:
            found[field] = match
        else:
            questions[field] = {"message": message, "options": options}
    return found, questions


def _plan_in_background(request, send, visitor_left):
    """Runs in its own thread, so the server stays free while it works."""
    def report(message):
        message = message.strip()
        send({"type": "progress", "step": _step(message), "message": message})

    progress_reporter.set(report)  # this thread's progress goes to the browser
    try:
        # Before waiting for a turn, so a question about a place comes quickly.
        report("Finding your start and destination...")
        found, questions = _find_places(request)
        if questions:
            send({"type": "choose", "fields": questions})
            return
        if not planning_lock.acquire(blocking=False):
            report("Another trip is being planned. Yours will start as soon as it's done...")
            planning_lock.acquire()
        try:
            plan = plan_day(found["start"], found["destination"], request.date,
                            request.time, request.arrive_by)
            trip = Trip(plan, request.test_weather)
            if trip.test_weather:
                _use_test_weather(trip)
            _remember(trip)
            send({"type": "result", "trip": trip_json(trip)})
        finally:
            planning_lock.release()
        _after_the_trip(trip, trip.plan, send, visitor_left)
    except TripProblem as problem:
        send({"type": "error", "message": str(problem)})
    except (RouteServiceError, ServiceBusyError, WeatherServiceError,
            requests.RequestException) as error:
        print(f"Online service problem: {type(error).__name__}")  # no user text in logs
        send({"type": "error", "message": "One of the free online services we use is busy "
                                          "or not answering right now. Please try again "
                                          "in a few minutes."})
    except Exception:
        traceback.print_exc()
        send({"type": "error", "message": "Something went wrong on our side while planning "
                                          "this trip. Please try again."})
    finally:
        send(None)  # the end


# ---------- Web addresses ----------

@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/suggest")
def suggest(request: SuggestRequest):
    near = (request.near.latitude, request.near.longitude) if request.near else None
    try:
        options, note = places.suggest(request.text, near)
    except places.PlacesUnavailable:
        return {"available": False, "options": [], "note": None}
    return {"available": True, "options": options, "note": note}


def _stream(work, *arguments):
    """Run work(*arguments, send, visitor_left) in its own thread, and stream
    every message it sends as one line of JSON."""
    loop = asyncio.get_running_loop()
    messages = asyncio.Queue()
    visitor_left = threading.Event()

    def send(message):  # called from the working thread
        loop.call_soon_threadsafe(messages.put_nowait, message)

    threading.Thread(target=work, args=(*arguments, send, visitor_left), daemon=True).start()

    async def stream():
        try:
            while (message := await messages.get()) is not None:
                yield json.dumps(message, ensure_ascii=False) + "\n"
        finally:  # everything is sent, or the page was closed
            visitor_left.set()

    return StreamingResponse(stream(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store"})


@app.post("/api/plan")
async def plan(request: TripRequest):
    return _stream(_plan_in_background, request)


@app.post("/api/change")
async def change(request: ChangeRequest):
    trip = _recall(request.trip_id)
    if trip is None:
        raise HTTPException(404, "This trip isn't in memory any more.")
    return _stream(_change_in_background, trip, request.suggestion)
