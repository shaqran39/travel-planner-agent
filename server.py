"""The web server for the road trip planner.

Run it with:  uvicorn server:app --port 8000
Then open http://localhost:8000 in a browser.

It serves the website (the files in static/) and one API:
  POST /api/plan  with JSON {"start", "destination", "date", "time"}
The answer is streamed as one JSON message per line ("NDJSON"):
  {"type": "progress", "step": "...", "message": "..."}   (many, while working)
  {"type": "result", "trip": {...}}                       (once, at the end)
  {"type": "error", "message": "..."}                     (instead, if it fails)

The planning itself happens in trip.py; this file only passes messages along
and turns the plan into JSON for the browser. What people type is used for
the plan and then forgotten: it isn't logged or saved by this server.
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

from route import RouteServiceError
from stops import ServiceBusyError, progress_reporter, simplify
from trip import MINUTES_PER_STOP, TripProblem, clock_text, plan_from_text
from weather import WeatherServiceError, describe, rain_likely, weather_kind

STATIC = Path(__file__).parent / "static"
MAP_LINE_TOLERANCE_KM = 0.02  # route line for the map: within 20 m of the real road

app = FastAPI(title="Australian Road Trip Planner", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")

# One trip is planned at a time. The free services we use ask for light use,
# and our cache files aren't made for two writers at once.
planning_lock = threading.Lock()


class TripRequest(BaseModel):
    start: str = Field(max_length=200)
    destination: str = Field(max_length=200)
    date: date
    time: time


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
            "detour_minutes": row["detour"] // 2,  # the half on the way in
            "stay_minutes": MINUTES_PER_STOP,
            "weather": _weather_json(weather),
        })

    return {
        "date_text": f"{departure:%A} {departure.day} {departure:%B %Y}",
        "timezone": home,
        "distance_km": round(route["distance_km"]),
        "drive_minutes": totals["drive"],
        "detour_minutes": totals["detours"],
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


def _plan_in_background(request, send):
    """Runs in its own thread, so the server stays free while it works."""
    def report(message):
        message = message.strip()
        send({"type": "progress", "step": _step(message), "message": message})

    progress_reporter.set(report)  # this thread's progress goes to the browser
    try:
        if not planning_lock.acquire(blocking=False):
            report("Another trip is being planned. Yours will start as soon as it's done...")
            planning_lock.acquire()
        try:
            plan = plan_from_text(request.start, request.destination, request.date, request.time)
            send({"type": "result", "trip": trip_json(plan)})
        finally:
            planning_lock.release()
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


@app.post("/api/plan")
async def plan(request: TripRequest):
    loop = asyncio.get_running_loop()
    messages = asyncio.Queue()

    def send(message):  # called from the planning thread
        loop.call_soon_threadsafe(messages.put_nowait, message)

    threading.Thread(target=_plan_in_background, args=(request, send), daemon=True).start()

    async def stream():
        while (message := await messages.get()) is not None:
            yield json.dumps(message, ensure_ascii=False) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store"})
