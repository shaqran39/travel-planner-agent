"""The web server for the road trip planner.

Run it with:  uvicorn server:app --port 8000
Then open http://localhost:8000 in a browser.

It serves the website (the files in static/) and one API:
  POST /api/suggest  with JSON {"text", "near"}: places that match the text
  POST /api/plan     with JSON {"start", "destination", "date", "time", "arrive_by"}
The plan is streamed as one JSON message per line ("NDJSON"):
  {"type": "progress", "step": "...", "message": "..."}   (many, while working)
  {"type": "result", "trip": {...}}                       (once, when it's planned)
  {"type": "error", "message": "..."}                     (instead, if it fails)
  {"type": "choose", "fields": {...}}                     (instead, if a typed place
                                                           could mean several places)
After the result, the stops' descriptions follow as soon as each one is ready:
  {"type": "description", "stop": 1, "found": true, "text": "...", ...}
  {"type": "descriptions_error", "message": "..."}        (if they can't be written)

The planning itself happens in trip.py and the writing in describe.py; this
file only passes messages along and turns them into JSON for the browser. What
people type is used for the search or plan and then forgotten: it isn't logged
or saved by this server. That's also why /api/suggest is a POST: the server
prints the address of every request, and a GET would have the text in it.
"""

import asyncio
import json
import threading
import traceback
from datetime import date, time
from pathlib import Path

import requests
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import places
from describe import describe_stops
from guides import GuideError
from route import RouteServiceError
from stops import ServiceBusyError, progress_reporter, simplify
from trip import MINUTES_PER_STOP, PARKING_MINUTES, TripProblem, clock_text, plan_day
from weather import WeatherServiceError, describe, rain_likely, weather_kind

STATIC = Path(__file__).parent / "static"
MAP_LINE_TOLERANCE_KM = 0.02  # route line for the map: within 20 m of the real road

app = FastAPI(title="Australian Road Trip Planner", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")

# One trip is planned at a time. The free services we use ask for light use,
# and our cache files aren't made for two writers at once.
planning_lock = threading.Lock()
# Descriptions have their own lock: the AI also handles one trip at a time, but
# someone else's trip can be planned in the meantime.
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


class SuggestRequest(BaseModel):
    text: str = Field(max_length=200)
    near: Point | None = None  # the other end of the trip, if it's known


# ---------- Turning a plan into JSON ----------

def _weather_json(weather):
    if weather is None:
        return {"available": False, "summary": "No weather available.", "kind": "unknown",
                "wet": None}
    data = {"available": weather["available"], "summary": describe(weather),
            "kind": weather_kind(weather), "wet": rain_likely(weather)}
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


def trip_json(plan):
    """Everything the browser needs to show the trip."""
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


def _send_descriptions(stops, send, visitor_left):
    """Send each stop's description when it's ready. The trip is already on
    the visitor's screen, so problems here never become a trip error."""
    progress_reporter.set(lambda message: None)  # the page shows its own status
    try:
        while not writing_lock.acquire(timeout=1):
            if visitor_left.is_set():
                return
        try:
            for position, result in describe_stops(stops):
                send(_description_json(position + 1, result))
                if visitor_left.is_set():  # don't keep the AI busy for nobody
                    return
        finally:
            writing_lock.release()
    except GuideError as error:
        send({"type": "descriptions_error", "message": str(error)})
    except (ServiceBusyError, requests.RequestException):
        send({"type": "descriptions_error",
              "message": "The travel guides aren't answering. Please try again later."})
    except Exception:
        traceback.print_exc()
        send({"type": "descriptions_error",
              "message": "Something went wrong while writing them."})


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
            send({"type": "result", "trip": trip_json(plan)})
        finally:
            planning_lock.release()
        _send_descriptions([row["stop"] for row in plan["rows"]], send, visitor_left)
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


@app.post("/api/plan")
async def plan(request: TripRequest):
    loop = asyncio.get_running_loop()
    messages = asyncio.Queue()
    visitor_left = threading.Event()

    def send(message):  # called from the planning thread
        loop.call_soon_threadsafe(messages.put_nowait, message)

    threading.Thread(target=_plan_in_background, args=(request, send, visitor_left),
                     daemon=True).start()

    async def stream():
        try:
            while (message := await messages.get()) is not None:
                yield json.dumps(message, ensure_ascii=False) + "\n"
        finally:  # everything is sent, or the page was closed
            visitor_left.set()

    return StreamingResponse(stream(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store"})
