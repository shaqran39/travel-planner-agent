"""The road trip planner as a webpage.

Run it with:  streamlit run app.py

This file only shows things on the page. The planning itself happens in the
other files: geocode.py (places), trip.py (route, stops, times, weather).
"""

import html
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import folium
import requests
import streamlit as st
from streamlit_folium import st_folium

from geocode import geocode
from route import RouteServiceError, format_duration
from stops import ServiceBusyError, progress_reporter
from trip import MINUTES_PER_STOP, STOPS_PER_DAY, check_departure, clock_text, plan_trip
from weather import WeatherServiceError, describe, rain_likely, timezone_at, weather_icon

# Only used for the date picker's starting value; the plan itself uses the
# time zone at the start.
DEFAULT_ZONE = ZoneInfo("Australia/Sydney")

SETTING_BADGES = {
    "indoor": ":blue-badge[🏛️ Indoor]",
    "outdoor": ":green-badge[🌳 Outdoor]",
    "unknown": ":gray-badge[Indoor or outdoor: not known]",
}

CREDITS = """
**Data sources:**
Places, roads and map © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) (ODbL),
found with [Nominatim](https://nominatim.openstreetmap.org/) and
[Overpass](https://overpass-api.de/) ·
Driving routes by [OSRM](https://project-osrm.org/) ·
Popularity and descriptions from [Wikipedia](https://en.wikipedia.org/)
([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)) and
[Wikidata](https://www.wikidata.org/) (CC0) ·
[Weather data by Open-Meteo.com](https://open-meteo.com/)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))
"""


# ---------- Planning (runs when the button is clicked) ----------

class PlanError(Exception):
    """Something the user should read, shown as a friendly message."""


def make_plan(start_text, end_text, day, clock):
    """Plan the trip, showing live progress. Returns everything the page needs."""
    if not start_text.strip() or not end_text.strip():
        raise PlanError("Please enter both a start and a destination.")

    with st.status("Planning your trip...", expanded=True) as status:
        def report(message):
            # Main steps become the box's title; every message is listed inside.
            message = message.strip()
            if not message.startswith(("Wikipedia", "Wikidata", "Found")):
                status.update(label=message)
            status.write(message)

        token = progress_reporter.set(report)  # send progress messages here
        try:
            report("Finding your start and destination...")
            start = geocode(start_text)
            if start is None:
                raise PlanError(f"We couldn't find “{start_text}” in Australia. "
                                "Try adding the suburb or state.")
            end = geocode(end_text)
            if end is None:
                raise PlanError(f"We couldn't find “{end_text}” in Australia. "
                                "Try adding the suburb or state.")

            departure = datetime.combine(day, clock, tzinfo=timezone_at(
                start["latitude"], start["longitude"]))
            problem, note = check_departure(departure)
            if problem:
                raise PlanError(problem)

            report("A new trip can take a few minutes; trips planned before are quicker.")
            plan = plan_trip(start, end, departure)
            if plan is None:
                raise PlanError("There's no driving route between those places.")
        except PlanError:
            status.update(label="Couldn't plan this trip", state="error", expanded=False)
            raise
        except (RouteServiceError, ServiceBusyError, WeatherServiceError,
                requests.RequestException) as error:
            status.update(label="An online service didn't answer", state="error", expanded=False)
            raise PlanError("One of the free online services we use is busy or not answering "
                            f"right now. Please try again in a few minutes. ({error})") from error
        finally:
            progress_reporter.reset(token)

        status.update(label="Your trip is ready!", state="complete", expanded=False)
    return {"start": start, "end": end, "departure": departure, "note": note, **plan}


# ---------- Showing the plan ----------

def show_map(result):
    route_points = result["route"]["points"]
    trip_map = folium.Map(tiles="OpenStreetMap", control_scale=True)  # credits OSM itself
    folium.PolyLine(route_points, color="#2563eb", weight=5, opacity=0.8).add_to(trip_map)

    folium.Marker(route_points[0], tooltip="Start",
                  icon=folium.Icon(color="green", icon="play")).add_to(trip_map)
    folium.Marker(route_points[-1], tooltip="Destination",
                  icon=folium.Icon(color="red", icon="flag")).add_to(trip_map)

    for number, (row, weather) in enumerate(zip(result["rows"], result["weather"][1:-1]), 1):
        stop = row["stop"]
        colour = "#ea580c" if rain_likely(weather) else "#2563eb"  # orange when wet
        folium.Marker(
            [stop["latitude"], stop["longitude"]],
            tooltip=html.escape(f"{number}. {stop['name']}"),
            icon=folium.DivIcon(
                icon_size=(28, 28), icon_anchor=(14, 14),
                html=(f'<div style="background:{colour};color:white;border:2px solid white;'
                      f'border-radius:50%;width:28px;height:28px;line-height:24px;'
                      f'text-align:center;font:bold 14px sans-serif;'
                      f'box-shadow:0 1px 4px rgba(0,0,0,.4)">{number}</div>'),
            ),
        ).add_to(trip_map)

    all_points = route_points + [[r["stop"]["latitude"], r["stop"]["longitude"]]
                                 for r in result["rows"]]
    trip_map.fit_bounds([[min(p[0] for p in all_points), min(p[1] for p in all_points)],
                         [max(p[0] for p in all_points), max(p[1] for p in all_points)]])
    # returned_objects=[]: moving the map doesn't reload the page.
    st_folium(trip_map, height=420, use_container_width=True, returned_objects=[],
              key="trip_map")


def show_weather(weather):
    if weather is None:
        st.write("❔ No weather available.")
        return
    st.write(f"{weather_icon(weather)} {describe(weather)}")
    wet = rain_likely(weather)
    if wet == "storm":
        st.error("⛈️ Storms likely here. Think about an indoor option or a shorter visit.")
    elif wet == "rain":
        st.warning("🌧️ Rain likely here. Bring a raincoat or umbrella.")


def show_plan(result):
    home = result["departure"].tzname()
    route, totals = result["route"], result["totals"]
    w_start, *w_stops, w_end = result["weather"]

    st.subheader(f"Your day trip, {result['departure']:%A %d %B %Y}")
    for label, place in (("From", result["start"]), ("To", result["end"])):
        st.markdown(f"**{label}:** {place['address']}")
        if place["approximate"]:
            st.caption("This match is approximate: the exact address wasn't found.")
    st.caption("Not the right place? Add more detail, such as the suburb or state, and plan again.")

    col1, col2, col3 = st.columns(3)
    col1.metric("Distance", f"{route['distance_km']:.0f} km")
    col2.metric("Driving", format_duration(route["duration_minutes"]))
    col3.metric("Whole day", format_duration(totals["trip"]))

    if result["note"]:
        st.info(result["note"])
    if result["weather_error"]:
        st.warning(f"{result['weather_error']} The plan is shown without weather.")
    if not result["rows"]:
        st.info("We didn't find any tourist spots along this route, so the plan has no stops.")

    show_map(result)
    st.caption(f"Times are local ({home}). Numbered circles are the stops; "
               "orange ones may be wet. Map © OpenStreetMap contributors.")

    with st.container(border=True):
        st.markdown(f"**{clock_text(result['departure'], w_start, home)} · "
                    f"Leave {result['start']['address'].split(',')[0]}**")
        show_weather(w_start)

    for number, (row, weather) in enumerate(zip(result["rows"], w_stops), 1):
        stop = row["stop"]
        with st.container(border=True):
            st.markdown(f"**{clock_text(row['arrive_at'], weather, home)} · "
                        f"{number}. {stop['name']}**")
            st.markdown(SETTING_BADGES.get(stop["setting"], SETTING_BADGES["unknown"]))
            st.write(stop["description"])
            show_weather(weather)
            link_name = "Wikipedia" if "wikipedia.org" in stop["url"] else "OpenStreetMap"
            st.caption(f"Stay {MINUTES_PER_STOP} min, leave at {row['leave_at']:%H:%M} · "
                       f"{stop['distance_from_road_km']} km off the main road · "
                       f"[Read more on {link_name}]({stop['url']})")

    with st.container(border=True):
        st.markdown(f"**{clock_text(result['arrival'], w_end, home)} · "
                    f"Arrive at {result['end']['address'].split(',')[0]}**")
        show_weather(w_end)

    with st.expander("How the times are worked out"):
        st.write(f"Driving time comes from the route and is shared out by how far along "
                 f"the route each stop is. Each stop adds a short detour and "
                 f"{MINUTES_PER_STOP} minutes to look around.")
        st.write(f"{totals['drive']} min driving + {totals['detours']} min of detours + "
                 f"{totals['at_stops']} min at stops = {format_duration(totals['trip'])}. "
                 f"{result['departure']:%H:%M} + {format_duration(totals['trip'])} = "
                 f"{result['arrival']:%H:%M}.")


# ---------- The page ----------

st.set_page_config(page_title="Road Trip Planner", page_icon="🚗", layout="centered")
st.title("🚗 Australian Road Trip Planner")
st.write(f"Plan a day trip with {STOPS_PER_DAY} of the best tourist spots along the way, "
         "with arrival times and the weather at every stop.")

today = datetime.now(DEFAULT_ZONE).date()
with st.form("trip_form"):
    start_text = st.text_input("Start", placeholder="A town, address or landmark")
    end_text = st.text_input("Destination", placeholder="A town, address or landmark")
    col1, col2 = st.columns(2)
    day = col1.date_input("Date", value=today + timedelta(days=1),
                          min_value=today - timedelta(days=1), format="DD/MM/YYYY")
    clock = col2.time_input("Departure time", value=time(8, 0), step=timedelta(minutes=15))
    submitted = st.form_submit_button("Plan my trip", type="primary", width="stretch")

if submitted:
    # Only the latest plan is kept, in this visitor's session (memory only).
    st.session_state.pop("result", None)
    try:
        st.session_state["result"] = make_plan(start_text, end_text, day, clock)
    except PlanError as error:
        st.error(error)

if "result" in st.session_state:
    show_plan(st.session_state["result"])

st.divider()
st.caption(CREDITS)
