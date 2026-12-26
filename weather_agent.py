"""The weather checker: an AI agent that looks after stops with bad weather.

An agent is an AI model in a loop. The model can't look anything up itself, so
we give it tools (ordinary Python functions). For each wet stop:

1. We tell the model about the problem and which tools it has.
2. It answers with the name of one tool and what to put in.
3. Our code runs that tool and adds the result to the conversation.
4. Back to 2, until it uses the last tool, "decide": swap the stop or keep it.

The model only suggests. Our code checks every decision before anything in the
trip changes. If a check fails, the model hears why and gets one more try;
after that the original stop stays.

check_weather(plan) does this for a whole trip from trip.py. If no outdoor (or
unknown) stop is likely to get rain or storms, the model isn't used at all.

Try it:  python weather_agent.py           the test trip, with the real forecast
         python weather_agent.py --storm   3 runs with pretend storms (test data)
         python weather_agent.py --storm --stops "Big Merino" --runs 1
"""

import argparse
import json
import re
import time
from datetime import datetime, timedelta
from datetime import time as clock_time

import requests

from describe import WRITING_MODEL, find_guide_text
from guides import OLLAMA_URL, GuideError
from route import RouteServiceError, get_route
from stops import ServiceBusyError, _distance_km, say
from trip import CLOSES_AT_NIGHT, VISITING_HOURS, TripProblem, parse_time, plan_day, plan_times
from weather import WeatherServiceError, describe, get_weather, rain_likely

AGENT_MODEL = WRITING_MODEL  # the same model that writes the descriptions
MODEL_OPTIONS = {
    "num_ctx": 4096,     # room for the whole conversation about one stop
    "num_predict": 400,  # stop a model that never stops writing
    "temperature": 0.3,  # a little variety, so not every run is the same
}
MAX_STEPS = 6            # answers from the model per stop, "decide" included
MAX_DECISIONS = 2        # one decision, and one more try if a check fails
NEARBY_KM = 30           # how far away (straight line) an alternative may be
MAX_ALTERNATIVES = 6
MAX_GUIDE_WORDS = 120    # guide text shown to the model, to save room
MIN_QUOTE_WORDS = 2


# ---------- What the model is told ----------

INSTRUCTIONS = """You check the weather for a road trip. Rain or a storm is likely at one stop. \
Decide whether to swap that stop for a better indoor place nearby, or keep it.

Use one tool at a time. Look things up before you decide:
- find_alternatives lists the only places you may swap to.
- search_guides gives travel guide text about one place. Use it when a place's setting \
is "unknown", or to compare places.
- get_weather gives the forecast for a place at a time.
- decide gives your final decision.

Rules:
- Swap an outdoor stop if there is a suitable indoor place. Keep it if there isn't.
- If the stop itself is indoors, keep it: the weather doesn't matter there.
- If a setting is "unknown", judge it only from the guide text. If the text doesn't say \
whether visitors are inside or outside, answer "unsure". Never guess from the name.
- Only swap to a place that is indoor, not to one you are unsure about.
- Give the reason in one or two plain sentences for the traveller, using only facts from \
the tools."""


def _tool(name, description, required, **fields):
    """Describe one tool in the form Ollama expects."""
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": fields, "required": required}}}


def _text(description, *choices):
    return {"type": "string", "description": description, **({"enum": choices} if choices else {})}


LOOKUP_TOOLS = [
    _tool("find_alternatives", "List places near the stop that could replace it, with their "
          "setting (indoor or unknown), distance and popularity.", []),
    _tool("search_guides", "Get travel guide text about one place.", ["place"],
          place=_text("The exact name of the stop or of a place from find_alternatives")),
    _tool("get_weather", "Get the forecast for one place at one time on the day of the trip.",
          ["place", "time"],
          place=_text("The exact name of the stop or of a place from find_alternatives"),
          time=_text("Local time, such as 14:30")),
]
DECIDE_TOOL = _tool(
    "decide", "Give the final decision about the stop.",
    ["decision", "stop_setting", "reason"],
    decision=_text("swap the stop for new_place, or keep it", "swap", "keep"),
    new_place=_text("Only for swap: the exact name of a place from find_alternatives"),
    stop_setting=_text("Is the original stop indoor or outdoor?", "indoor", "outdoor", "unsure"),
    stop_quote=_text("Only if the stop's setting was unknown and you are not unsure: the exact "
                     "words from its guide text that show it"),
    new_place_setting=_text("Only for swap: is new_place indoor or outdoor?",
                            "indoor", "outdoor", "unsure"),
    new_place_quote=_text("Only if new_place's setting was unknown: the exact words from its "
                          "guide text that show it"),
    reason=_text("Why, in one or two sentences for the traveller"),
)


def _ask_model(messages, tools):
    """Send the whole conversation so far. Returns the model's next message."""
    try:
        response = requests.post(f"{OLLAMA_URL}/api/chat", timeout=300, json={
            "model": AGENT_MODEL, "think": False, "stream": False, "keep_alive": "5m",
            "options": MODEL_OPTIONS, "messages": messages, "tools": tools})
    except requests.RequestException as error:
        raise GuideError("Ollama didn't answer. Check that it is running.") from error
    if response.status_code == 404:
        raise GuideError(f"The AI model is missing. Run: ollama pull {AGENT_MODEL}")
    if not response.ok:
        raise GuideError(f"Ollama said: {response.text.strip()}")
    return response.json()["message"]


# ---------- The tools ----------

class StopHelper:
    """The tools for one stop, and what they have found so far. The checks use
    that memory: a new place must have come from find_alternatives."""

    def __init__(self, plan, position, forecast):
        self.plan = plan
        self.position = position
        self.row = plan["rows"][position]
        self.stop = self.row["stop"]
        self.forecast = forecast
        self.alternatives = {}  # name -> place, filled by find_alternatives
        self.guide_texts = {}   # name -> text ("" if there is none)
        self.has_looked = False  # has it used find_alternatives yet?
        self.used = set()       # tool calls already made

    def run(self, name, arguments):
        """Run the tool the model chose. Mistakes become an answer that the
        model can read, so it can correct itself."""
        tools = {"find_alternatives": self.find_alternatives,
                 "search_guides": self.search_guides, "get_weather": self.get_weather}
        if name not in tools:
            return {"error": f"There is no tool called {name}."}
        call = json.dumps([name, arguments], sort_keys=True).lower()
        if call in self.used:
            return {"error": "You already did this. Use the earlier result, or decide."}
        self.used.add(call)
        try:
            return tools[name](**arguments)
        except TypeError:
            return {"error": f"Wrong inputs for {name}."}

    def find_place(self, name):
        """The stop or an alternative with this name, or None."""
        known = {self.stop["name"]: self.stop, **self.alternatives}
        return next((place for known_name, place in known.items()
                     if _same_text(known_name, name)), None)

    def _unknown(self, name):
        return {"error": f'"{name}" is not known here. Use the exact name of the stop or of '
                         "a place from find_alternatives."}

    def find_alternatives(self):
        """Places from the shortlist near this stop. Leaves out places that are
        in the trip already or known to be outdoors."""
        self.has_looked = True
        in_trip = {row["stop"]["name"] for row in self.plan["rows"]}
        found = []
        for section in self.plan["shortlist"]:
            for place in section["options"]:
                km = _distance_km(self.stop["latitude"], self.stop["longitude"],
                                  place["latitude"], place["longitude"])
                if (place["name"] not in in_trip and place["setting"] != "outdoor"
                        and km <= NEARBY_KM):
                    found.append((km, place))
        found.sort(key=lambda item: item[0])
        found = found[:MAX_ALTERNATIVES]
        self.alternatives = {place["name"]: place for _, place in found}
        if not found:
            return {"places": [], "note": f"Nothing suitable within {NEARBY_KM} km."}
        return {"places": [{
            "name": place["name"], "setting": place["setting"], "about": place["description"],
            "km_from_stop": round(km), "wikipedia_views_per_month": place["page_views"],
        } for km, place in found]}

    def search_guides(self, place):
        """Guide text about exactly this place, not about one with a similar name."""
        found = self.find_place(place)
        if found is None:
            return self._unknown(place)
        source = find_guide_text(found)
        if source is None:
            self.guide_texts[found["name"]] = ""
            return {"place": found["name"], "text": "", "note": "The guides say nothing about "
                    "this place, so an unknown setting stays unsure."}
        text = " ".join(source["text"].split()[:MAX_GUIDE_WORDS])
        self.guide_texts[found["name"]] = text
        return {"place": found["name"], "text": text, "source": source["source"],
                "url": source["url"]}

    def get_weather(self, place, time):
        found = self.find_place(place)
        if found is None:
            return self._unknown(place)
        clock = parse_time(str(time))
        if clock is None:
            return {"error": "I can't read that time. Write it like 14:30."}
        moment = datetime.combine(self.row["arrive_at"].date(), clock,
                                  tzinfo=self.row["arrive_at"].tzinfo)
        weather = self.forecast([{**found, "arrival": moment}])[0]
        return {"place": found["name"], "time": f"{clock:%H:%M}", "forecast": describe(weather),
                **({"test_data": True} if weather.get("test_data") else {})}


def _same_text(a, b):
    """True if two texts have the same words, whatever the capitals and signs."""
    return _plain(a) == _plain(b)


def _plain(text):
    return " ".join(re.findall(r"[^\W_]+", re.sub(r"['’‘]", "", str(text).lower())))


# ---------- Checking a decision ----------

def _check_setting(helper, place, answer, quote, label):
    """Check what the model says about indoor/outdoor. Returns problems."""
    known = place["setting"]
    if known != "unknown":
        if answer and answer != known:  # leaving it out is fine: we know it already
            return [f"{label} is {known} according to the map data, not {answer}"]
        return []
    if answer not in ("indoor", "outdoor"):
        return []  # unsure
    text = helper.guide_texts.get(place["name"])
    if text is None:
        return [f"the setting of {place['name']} is unknown and you didn't read its guide text; "
                "use search_guides or answer unsure"]
    quote = _plain(quote or "")
    if len(quote.split()) < MIN_QUOTE_WORDS or f" {quote} " not in f" {_plain(text)} ":
        return [f"the quote for {place['name']} is not in its guide text; copy the exact words "
                "or answer unsure"]
    return []


def _rebuild(plan, position, new_stop):
    """The plan with one stop replaced, using the real drive through it.
    Returns (new plan, problems)."""
    stops = [row["stop"] for row in plan["rows"]]
    stops[position] = new_stop
    start, end = plan["start"], plan["end"]
    route = get_route(start["latitude"], start["longitude"], end["latitude"], end["longitude"],
                      [(s["latitude"], s["longitude"]) for s in stops])
    if route is None:
        return None, [f"there is no driving route through {new_stop['name']}"]
    rows, arrival, totals = plan_times(route, stops, plan["departure"])
    problems = []
    if arrival > plan["latest"]:
        problems.append(f"with {new_stop['name']} the trip ends at {arrival:%H:%M}, after the "
                        f"arrive-by time of {plan['latest']:%H:%M}")
    opens, closes = VISITING_HOURS
    for row in rows:  # a longer drive also moves every later stop
        arrive, leave = (m.hour * 60 + m.minute for m in (row["arrive_at"], row["leave_at"]))
        if row["stop"]["kind"] in CLOSES_AT_NIGHT and not (opens <= arrive and leave <= closes):
            problems.append(f"{row['stop']['name']} is probably closed at "
                            f"{row['arrive_at']:%H:%M}")
    return {**plan, "route": route, "rows": rows, "arrival": arrival, "totals": totals}, problems


def check_decision(helper, answer):
    """Check one decision. Returns (problems, new plan): no problems means it
    can be used; the new plan is None unless a stop is swapped."""
    problems = []
    decision = answer.get("decision")
    if decision not in ("swap", "keep"):
        return ["decision must be swap or keep"], None
    if not str(answer.get("reason") or "").strip():
        problems.append("the reason is missing")
    problems += _check_setting(helper, helper.stop, answer.get("stop_setting"),
                               answer.get("stop_quote"), "the original stop")
    if decision == "keep":
        if answer.get("stop_setting") != "indoor" and not helper.has_looked:
            problems.append("you didn't look for alternatives before keeping the stop")
        return problems, None

    if answer.get("stop_setting") == "indoor":
        problems.append("you say the stop is indoor, so there is no need to swap it")
    name = answer.get("new_place") or ""
    new_stop = next((p for p in helper.alternatives.values() if _same_text(p["name"], name)), None)
    if new_stop is None:
        return problems + [f'"{name}" is not one of the places from find_alternatives'], None
    if any(row["stop"]["name"] == new_stop["name"] for row in helper.plan["rows"]):
        return problems + [f"{new_stop['name']} is already in the trip"], None
    problems += _check_setting(helper, new_stop, answer.get("new_place_setting"),
                               answer.get("new_place_quote"), new_stop["name"])
    if new_stop["setting"] == "unknown" and answer.get("new_place_setting") != "indoor":
        problems.append(f"{new_stop['name']} is not known to be indoor, so it is no better "
                        "in this weather")
    if problems:
        return problems, None  # no need to bother the route server
    new_plan, problems = _rebuild(helper.plan, helper.position, new_stop)
    return problems, None if problems else new_plan


# ---------- The agent loop ----------

def look_after_stop(plan, position, weather, forecast=get_weather):
    """Let the agent decide about one stop. Returns (record, new plan). The new
    plan is None if the stop stays. The record has everything that happened."""
    helper = StopHelper(plan, position, forecast)
    stop, arrive_at = helper.stop, helper.row["arrive_at"]
    messages = [
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "user", "content":
            f"Stop: {stop['name']}\nAbout: {stop['description']} ({stop['kind']})\n"
            f"Setting: {stop['setting']}\nArrival: {arrive_at:%H:%M}\n"
            f"Forecast then: {describe(weather)}"},
    ]
    record = {"stop": stop["name"], "setting": stop["setting"], "arrive": f"{arrive_at:%H:%M}",
              "problem": rain_likely(weather), "forecast": describe(weather),
              "test_data": bool(weather.get("test_data")), "steps": []}
    decisions, problems = 0, []

    for number in range(1, MAX_STEPS + 1):
        # Near the end it can only decide, so there is always room for a second try.
        must_decide = number > MAX_STEPS - MAX_DECISIONS
        started = time.perf_counter()
        message = _ask_model(messages, [DECIDE_TOOL] if must_decide
                             else LOOKUP_TOOLS + [DECIDE_TOOL])
        calls = message.get("tool_calls") or []
        step = {"step": number, "tool": None, "input": {},
                "seconds": round(time.perf_counter() - started, 1)}
        record["steps"].append(step)

        if not calls:  # it wrote text instead of choosing a tool
            step["said"] = (message.get("content") or "").strip()
            step["result"] = {"error": "Choose one of the tools. Use decide to finish."}
            messages += [{"role": "assistant", "content": step["said"]},
                         {"role": "user", "content": step["result"]["error"]}]
            continue

        # One tool at a time: if it asks for more, only the first one is used.
        name, arguments = calls[0]["function"]["name"], calls[0]["function"]["arguments"] or {}
        step.update(tool=name, input=arguments)
        if len(calls) > 1:
            step["ignored_calls"] = len(calls) - 1
        messages.append({"role": "assistant", "content": "", "tool_calls": calls[:1]})

        if name == "decide":
            decisions += 1
            problems, new_plan = check_decision(helper, arguments)
            step["result"] = {"accepted": not problems, "problems": problems}
            if not problems:
                return {**record, "decision": arguments["decision"],
                        "new_stop": new_plan["rows"][position]["stop"]["name"] if new_plan else None,
                        "judged_setting": arguments.get("stop_setting", "unsure"),
                        "reason": arguments["reason"].strip(), "decided_by": "agent"}, new_plan
            if decisions == MAX_DECISIONS:
                break
            answer = {"rejected": problems, "note": "Correct this and decide again."}
        elif must_decide:  # it asked for a tool that wasn't offered any more
            answer = step["result"] = {"error": "No more lookups. Use decide now."}
        else:
            step["result"] = helper.run(name, arguments)
            # The label is for our log. The model should treat it as a real storm.
            answer = {k: v for k, v in step["result"].items() if k not in ("test_data", "url")}
        messages.append({"role": "tool", "tool_name": name,
                         "content": json.dumps(answer, ensure_ascii=False)})

    # Two bad decisions, or out of steps: our code decides, not the model.
    return {**record, "decision": "keep", "new_stop": None, "judged_setting": None,
            "reason": "The original stop stays, because the agent found no change that passed "
                      f"the checks ({'; '.join(problems) or 'it ran out of steps'}).",
            "decided_by": "fallback"}, None


def _forecasts(plan, forecast):
    """The weather at the start, every stop and the destination."""
    return forecast([{**plan["start"], "arrival": plan["departure"]}]
                    + [{**row["stop"], "arrival": row["arrive_at"]} for row in plan["rows"]]
                    + [{**plan["end"], "arrival": plan["arrival"]}])


def check_weather(plan, forecast=get_weather):
    """Check every stop of a plan from plan_day(). Returns (plan, records):
    the plan with any swaps made and times and weather updated ("stops_note" is
    not), and one record per stop that the agent looked at.

    forecast is the function that gives the weather; the storm test passes in
    another one. Raises GuideError if Ollama isn't running, or the errors of
    the online services.
    """
    weather = _forecasts(plan, forecast)
    records = []
    for position in range(len(plan["rows"])):
        here = weather[position + 1]  # weather[0] is the start
        if plan["rows"][position]["stop"]["setting"] == "indoor" or not rain_likely(here):
            continue
        record, new_plan = look_after_stop(plan, position, here, forecast)
        records.append(record)
        if new_plan:  # later stops may now be reached at another time
            plan = new_plan
            weather = _forecasts(plan, forecast)
    return {**plan, "weather": weather}, records


# ---------- Trying it out ----------

STORM_KM = 20  # a pretend storm covers this far around a stop
TEST_STORMS = ["Australian Botanic Garden Mount Annan", "Fitzroy Iron Works"]


def pretend_storm(places):
    """TEST DATA: a forecast function that adds a storm around these places and
    otherwise gives the real forecast. Every changed forecast is labelled."""
    def forecast(asked):
        results = get_weather(asked)
        for place, weather in zip(asked, results):
            if any(_distance_km(place["latitude"], place["longitude"],
                                p["latitude"], p["longitude"]) <= STORM_KM for p in places):
                weather.update(available=True, code=95, description="thunderstorm",
                               temperature_c=19, rain_chance_percent=90, wind_kmh=45,
                               test_data=True)
        return results
    return forecast


def show_record(record):
    label = "  [TEST DATA: pretend storm]" if record["test_data"] else ""
    print(f"\n--- {record['stop']} ({record['setting']}), {record['arrive']}{label}")
    print(f"    {record['forecast']}")
    for step in record["steps"]:
        print(f"  Step {step['step']} ({step['seconds']} s): {step['tool'] or 'no tool'} "
              f"{json.dumps(step['input'], ensure_ascii=False)}")
        if step.get("said"):
            print(f"    said: {step['said']}")
        if step.get("ignored_calls"):
            print(f"    ({step['ignored_calls']} more call(s) in the same answer ignored)")
        print(f"    -> {json.dumps(step['result'], ensure_ascii=False)}")
    print(f"  FINAL ({record['decided_by']}): {record['decision']}"
          + (f" -> {record['new_stop']}" if record["new_stop"] else ""))
    print(f"    {record['reason']}")


def _show_times(plan):
    for row in plan["rows"]:
        print(f"  {row['arrive_at']:%H:%M}  {row['stop']['name']} [{row['stop']['setting']}]")
    print(f"  {plan['arrival']:%H:%M}  arrive (by {plan['latest']:%H:%M})")


def main():
    parser = argparse.ArgumentParser(description="Try the weather agent on the test trip.")
    parser.add_argument("--storm", action="store_true", help="use pretend storms (test data)")
    parser.add_argument("--stops", nargs="+", default=TEST_STORMS, help="where the storms are")
    parser.add_argument("--runs", type=int, default=3, help="how many storm runs")
    options = parser.parse_args()

    from geocode import geocode
    start, end = geocode("Sydney Town Hall"), geocode("Parliament House, Canberra")
    tomorrow = datetime.now().date() + timedelta(days=1)
    plan = plan_day(start, end, tomorrow, clock_time(8, 0), clock_time(19, 0))
    print(f"\nTrip on {tomorrow:%A %d %B %Y}:")
    _show_times(plan)

    if not options.storm:
        print("\n=== Real forecast ===")
        plan, records = check_weather(plan)
        for row, weather in zip(plan["rows"], plan["weather"][1:]):
            print(f"  {row['stop']['name']}: {describe(weather)}")
        for record in records:
            show_record(record)
        if not records:
            print("\nNo rain or storms likely at an outdoor stop. The AI wasn't called.")
        return

    storms = [row["stop"] for row in plan["rows"] if row["stop"]["name"] in options.stops]
    if len(storms) < len(options.stops):
        raise SystemExit("Not every storm stop is in the trip. Choose names from the list above.")
    table = []
    for run in range(1, options.runs + 1):
        print(f"\n=== Run {run}: PRETEND STORMS (TEST DATA) ===")
        began = time.perf_counter()
        new_plan, records = check_weather(plan, pretend_storm(storms))
        for record in records:
            show_record(record)
            table.append((run, record))
        print(f"\n  The trip after run {run} ({time.perf_counter() - began:.0f} s):")
        _show_times(new_plan)

    print("\n=== All decisions (TEST DATA) ===")
    for run, record in table:
        print(f"  Run {run} | {record['stop']} | {record['decision']} | "
              f"{record['new_stop'] or '-'} | {len(record['steps'])} steps | "
              f"{record['decided_by']}")


if __name__ == "__main__":
    try:
        main()
    except TripProblem as problem:
        raise SystemExit(str(problem))
    except (RouteServiceError, ServiceBusyError, WeatherServiceError, GuideError) as error:
        raise SystemExit(f"{error} Please try again later.")
    except requests.RequestException as error:
        raise SystemExit(f"Could not reach an online service ({error}). Please try again later.")
