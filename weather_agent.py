"""The weather checker: an AI agent that looks after stops with bad weather.

An agent is an AI model in a loop. The model can't look anything up itself, so
we give it tools (ordinary Python functions). For each wet stop:

1. We tell the model about the problem and which tools it has.
2. It answers with the name of one tool and what to put in.
3. Our code runs that tool and adds the result to the conversation.
4. Back to 2, until it uses the last tool, "decide": swap the stop or keep it.

The model only suggests. Our code checks every decision and its reason. If a
check fails, the model hears why and gets one more try; after that our code decides.

Thunderstorms have a stricter rule, in code and not up to the model: a stop without
a known indoor part can't be kept. If no other place fits, the suggestion is to
skip it. The advice for staying at a stop in a storm is also written by our code.

Before that loop, a stop whose setting isn't on the map is judged once by
indoor.py: indoor, outdoor, both or unsure, with a quote from its guide text.

look_after_stop() gives a suggestion for one stop and changes nothing.
apply_change() makes the change. The website (server.py) only calls it after the
visitor agrees. If no outdoor (or unknown) stop is likely to get rain or storms,
needs_check() is empty and the model isn't used at all.

Try it:  python weather_agent.py           the test trip, with the real forecast
         python weather_agent.py --storm   3 runs with pretend storms (test data)
         python weather_agent.py --storm --stops "Big Merino" --runs 1
Here in the terminal, every suggestion is used straight away.
"""

import argparse
import json
import math
import re
import time
from datetime import datetime, timedelta
from datetime import time as clock_time

import requests

from describe import WRITING_MODEL, _sentences, find_guide_text
from guides import OLLAMA_URL, GuideError, closed_in_guides, prepare_guides
from indoor import judge_setting
from opening import hours_text, is_open, opens_later
from route import RouteServiceError, get_drive_minutes, get_route
from stops import ServiceBusyError, _distance_km, say
from trip import (MINUTES_PER_STOP, PARKING_MINUTES, TripProblem, parse_time, plan_day,
                  plan_times)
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
HAS_INDOOR = ("indoor", "both")  # settings with a real indoor part
STAY = timedelta(minutes=MINUTES_PER_STOP)


# ---------- What the model is told ----------

INSTRUCTIONS = """You check the weather for a road trip. Rain or a storm is likely at one stop. \
Decide whether to swap that stop for a better indoor place nearby, or keep it.

Use one tool at a time. Look things up before you decide:
- find_alternatives lists the only places you may swap to. All of them fit the trip and \
are probably open. If the list is empty, keep the stop.
- search_guides gives travel guide text about one place, to compare places.
- get_weather gives the forecast for a place at a time.
- decide gives your final decision.

Rules:
- {setting_rule}
- Give the reason in one plain sentence for the traveller, using only facts from this \
conversation. It must mention the rain or the storm.
- In a thunderstorm it is never fine to be outside. Never suggest that it is."""

# Added to the rule in a storm, if the stop has an indoor part. check_decision enforces it.
STAIRS_RULE = " Stairs or climbing are not a reason to swap it."
# Only the rule for this stop goes in the instructions. With all of them, the model
# sometimes said "we don't know" about a stop that is outdoors on the map.
OUTDOOR_RULE = ("The stop is outdoors. That is certain. Swap it if there is a suitable place. "
                "Keep it if there isn't.")
INDOOR_RULE = ("Visitors can stay dry inside the stop. That is a good reason to keep it, even if "
               "there are alternatives. Say what visitors can do inside. Only swap it for a place "
               "that is clearly better: better known, with guide text that shows why.")
SETTING_RULES = {
    "outdoor": OUTDOOR_RULE, "indoor": INDOOR_RULE, "both": INDOOR_RULE,
    "unsure": ("We don't know whether the stop has an indoor part. Swap it if there is a suitable "
               "place, and say that we don't know. Don't call it outdoor."),
}


def _tool(name, description, required, **fields):
    """Describe one tool in the form Ollama expects."""
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": fields, "required": required}}}


def _text(description, *choices):
    return {"type": "string", "description": description, **({"enum": choices} if choices else {})}


LOOKUP_TOOLS = [
    _tool("find_alternatives", "List places near the stop that could replace it: with an "
          "indoor part, fitting the trip and probably open when you'd arrive.", []),
    _tool("search_guides", "Get travel guide text about one place.", ["place"],
          place=_text("The exact name of the stop or of a place from find_alternatives")),
    _tool("get_weather", "Get the forecast for one place at one time on the day of the trip.",
          ["place", "time"],
          place=_text("The exact name of the stop or of a place from find_alternatives"),
          time=_text("Local time, such as 14:30")),
]
_NEW_PLACE = _text("Only for swap: the exact name of a place from find_alternatives")
_REASON = _text("Why, in one sentence for the traveller that mentions the rain or storm")
DECIDE_TOOL = _tool(
    "decide", "Give the final decision about the stop.", ["decision", "reason"],
    decision=_text("swap the stop for new_place, or keep it", "swap", "keep"),
    new_place=_NEW_PLACE, reason=_REASON)
# For a storm at a stop without a known indoor part: keeping it isn't offered.
MUST_SWAP_TOOL = _tool(
    "decide", "Choose the place that replaces the stop.", ["decision", "new_place", "reason"],
    decision=_text("swap the stop for new_place", "swap"), new_place=_NEW_PLACE, reason=_REASON)


class Cancelled(Exception):
    """Nobody is waiting for the answer any more."""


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

    def __init__(self, plan, position, forecast, taken=()):
        self.plan = plan
        self.position = position
        self.row = plan["rows"][position]
        self.stop = self.row["stop"]
        self.forecast = forecast
        self.taken = set(taken)  # places already suggested for another stop
        self.alternatives = {}  # name -> place, filled by find_alternatives
        self.judgements = {}    # name -> answer of indoor.py, for unknown settings
        self.setting = self.setting_of(self.stop)
        self.has_looked = False  # has it used find_alternatives yet?
        self.stairs = False     # did it want to swap because of stairs?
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

    def setting_of(self, place):
        """indoor, outdoor, both or unsure: from the map data if it says, or
        else judged from the guide text."""
        if place["setting"] != "unknown":
            return place["setting"]
        if place["name"] not in self.judgements:
            self.judgements[place["name"]] = judge_setting(place)
        return self.judgements[place["name"]]["setting"]

    def find_place(self, name):
        """The stop or an alternative with this name, or None."""
        known = {self.stop["name"]: self.stop, **self.alternatives}
        return next((place for known_name, place in known.items()
                     if _same_text(known_name, name)), None)

    def _unknown(self, name):
        return {"error": f'"{name}" is not known here. Use the exact name of the stop or of '
                         "a place from find_alternatives."}

    def find_alternatives(self):
        """Places from the shortlist near this stop that have an indoor part, fit
        the trip and are probably open when you'd arrive, nearest first."""
        self.has_looked = True
        in_trip = {row["stop"]["name"] for row in self.plan["rows"]} | self.taken
        found = []
        for section in self.plan["shortlist"]:
            for place in section["options"]:
                km = _distance_km(self.stop["latitude"], self.stop["longitude"],
                                  place["latitude"], place["longitude"])
                if (place["name"] not in in_trip and place["setting"] != "outdoor"
                        and km <= NEARBY_KM):
                    found.append((km, place))
        found.sort(key=lambda item: item[0])

        self.alternatives, listed, left_out = {}, [], {}
        times = self._times_at([place for _, place in found])
        for (km, place), (arrive_at, problem) in zip(found, times):
            if len(listed) == MAX_ALTERNATIVES:
                break
            if not problem:  # these take longer, so only for places that fit
                prepare_guides([(place["latitude"], place["longitude"])])
                if closed_in_guides([place]):
                    problem = "closed, according to the travel guide"
                elif self.setting_of(place) not in HAS_INDOOR:
                    problem = "no known indoor part"
            if problem:
                left_out[place["name"]] = problem.replace(f"{place['name']} isn't", "it isn't")
                continue
            self.alternatives[place["name"]] = place
            listed.append({
                "name": place["name"], "setting": self.setting_of(place),
                "about": place["description"], "arrive": f"{arrive_at:%H:%M}",
                "km_from_stop": round(km), "wikipedia_views_per_month": place["page_views"]})
        result = {"places": listed}
        if not listed:
            result["note"] = (f"There is no place with an indoor part within {NEARBY_KM} km that "
                              "fits the trip and is probably open then. Keep the stop.")
        return {**result, "left_out": left_out}  # left_out is only for our log

    def _times_at(self, places):
        """For each place: (when you'd arrive if it replaced this stop, and why
        that doesn't work, or None). One request to the route server for all."""
        if not places:
            return []
        rows, plan = self.plan["rows"], self.plan
        before = rows[self.position - 1] if self.position else None
        after = rows[self.position + 1:]
        came_from = before["stop"] if before else plan["start"]
        going_to = after[0]["stop"] if after else plan["end"]
        drive = get_drive_minutes([(p["latitude"], p["longitude"])
                                   for p in (came_from, going_to, *places)])
        left_at = before["leave_at"] if before else plan["departure"]
        answers = []
        for number in range(2, len(places) + 2):
            there, onwards = drive[0][number], drive[number][1]
            if there is None or onwards is None:
                answers.append((None, "no driving route"))
                continue
            arrive_at = left_at + timedelta(minutes=round(there) + PARKING_MINUTES)
            next_at = arrive_at + timedelta(minutes=MINUTES_PER_STOP + round(onwards))
            if after:
                later = next_at + timedelta(minutes=PARKING_MINUTES) - after[0]["arrive_at"]
            else:
                later = next_at - plan["arrival"]
            visits = [(places[number - 2], arrive_at)] + [
                (row["stop"], row["arrive_at"] + later) for row in after]
            problems = _time_problems(visits, plan["arrival"] + later, plan["latest"])
            answers.append((arrive_at, "; ".join(problems) or None))
        return answers

    def search_guides(self, place):
        """Guide text about exactly this place, not about one with a similar name."""
        found = self.find_place(place)
        if found is None:
            return self._unknown(place)
        source = find_guide_text(found)
        if source is None:
            return {"place": found["name"], "text": "",
                    "note": "The guides say nothing about this place."}
        text = " ".join(source["text"].split()[:MAX_GUIDE_WORDS])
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

def _time_problems(visits, arrival, latest):
    """What is wrong with these times? visits: (stop, arrival time) pairs."""
    problems = []
    if arrival > latest:
        problems.append(f"the trip would end at {arrival:%H:%M}, after the arrive-by time of "
                        f"{latest:%H:%M}")
    for stop, arrive_at in visits:
        if not is_open(stop, arrive_at, arrive_at + STAY):
            sure = "" if stop["hours"]["confirmed"] else ", hours not confirmed"
            problems.append(f"{stop['name']} isn't open for the whole visit if you arrive at "
                            f"{arrive_at:%H:%M}: {hours_text(stop).lower()}{sure}")
    return problems


def _rebuild(plan, position, new_stop):
    """The plan with one stop replaced, or left out if new_stop is None, using
    the real drive. Returns (new plan, problems)."""
    stops = [row["stop"] for row in plan["rows"]]
    stops[position:position + 1] = [new_stop] if new_stop else []
    start, end = plan["start"], plan["end"]
    route = get_route(start["latitude"], start["longitude"], end["latitude"], end["longitude"],
                      [(s["latitude"], s["longitude"]) for s in stops])
    if route is None:
        return None, ["there is no driving route for the changed trip"]
    rows, arrival, totals = plan_times(route, stops, plan["departure"])
    problems = _time_problems([(row["stop"], row["arrive_at"]) for row in rows], arrival,
                              plan["latest"])
    return {**plan, "route": route, "rows": rows, "arrival": arrival, "totals": totals}, problems


def check_decision(helper, answer):
    """Check one decision, but not its reason. Returns (problems, new place):
    no problems means it can be used; the place is None if the stop is kept."""
    decision = answer.get("decision")
    if decision not in ("swap", "keep"):
        return ["the decision must be swap or keep"], None
    if decision == "keep":
        if helper.setting not in HAS_INDOOR:
            if helper.problem == "storm":
                return ["a thunderstorm is likely and the stop has no known indoor part, so it "
                        "can't be kept"], None
            # Without an indoor part, "there is nothing better" needs a look first.
            if not helper.has_looked:
                return ["the agent didn't look for alternatives before keeping the stop"], None
        return [], None

    if helper.problem == "storm" and helper.setting in HAS_INDOOR:
        # Once stairs were the reason, another try can't hide that behind new words.
        helper.stairs = helper.stairs or bool(SAYS_STAIRS.search(str(answer.get("reason") or "")))
        if helper.stairs:
            return ["stairs are not a good enough reason to swap a stop with an indoor part, "
                    "so keep it"], None
    name = answer.get("new_place") or ""
    new_stop = next((p for p in helper.alternatives.values() if _same_text(p["name"], name)), None)
    if new_stop is None:
        return [f'"{name}" is not one of the places from find_alternatives'], None
    problems = check_swap(helper, new_stop)
    return problems, None if problems else new_stop


def check_swap(helper, new_stop):
    """What is wrong with putting this place in the trip instead of the stop?"""
    problems = []
    if helper.setting == "indoor":
        problems.append("the stop is indoor, so there is no need to swap it")
    if any(row["stop"]["name"] == new_stop["name"] for row in helper.plan["rows"]):
        problems.append(f"{new_stop['name']} is already in the trip")
    if helper.setting_of(new_stop) not in HAS_INDOOR:
        problems.append(f"{new_stop['name']} is not known to have an indoor part")
    if helper.setting in HAS_INDOOR and find_guide_text(new_stop) is None:
        problems.append(f"the stop has a real indoor part and nothing is known about "
                        f"{new_stop['name']}, so that isn't clearly better")
    if closed_in_guides([new_stop]):
        problems.append(f"{new_stop['name']} is closed, according to the travel guide")
    # No need to bother the route server if something is wrong already.
    return problems or _rebuild(helper.plan, helper.position, new_stop)[1]


# ---------- The reason ----------

SAYS_RAIN = re.compile(r"\b(rain\w*|showers?|drizzle|wet)\b", re.I)
SAYS_STORM = re.compile(r"\b(thunder\w*|storms?|stormy|lightning)\b", re.I)
# "No rain is expected" mentions the rain, but gets it wrong.
DENIES = re.compile(r"\b(no|not|without|little|isn't|won't|unlikely)\b[^,.;]{0,20}"
                    r"\b(rain\w*|showers?|drizzle|wet|thunder\w*|storms?)\b", re.I)
# Words that could make a storm sound harmless. Too strict is fine here: then
# our code writes the reason.
PLAYS_DOWN = re.compile(r"\b(fine|safe|safely|ok|okay|enjoy\w*|pleasant\w*|mild|despite|although|"
                        r"though|anyway|still|brave|face|worth|harmless|manageable)\b", re.I)

SAYS_STAIRS = re.compile(r"\b(stairs?|stairway|staircases?|steps|climb\w*)\b", re.I)
# It's a suggestion: the traveller decides.
ORDERS = re.compile(r"\b(must|have to|has to|need to)\b", re.I)
# Not allowed when we do know whether the stop is indoor or outdoor.
SAYS_UNKNOWN = re.compile(r"\b(unsure|unknown|unclear|uncertain|whether|(not|n't|n’t|cannot) (\w+ )?"
                          r"(know|known|sure|clear|certain|say|tell)|no information|"
                          r"(may|might|could) (not )?(have|be)|possibly|perhaps)\b"
                          r"|n['’]t (\w+ )?(know|sure|clear|certain|say|tell)\b", re.I)


def check_reason(reason, problem, setting="unsure"):
    """The first sentence of the model's reason that may be shown, and what is
    wrong if there is none: (sentence or None, problems). setting is the stop's."""
    problems = []
    for sentence in _sentences(" ".join(str(reason or "").split())):
        wrong = []
        if not (SAYS_STORM if problem == "storm" else SAYS_RAIN).search(sentence):
            wrong.append(f"the reason doesn't mention the {problem}")
        elif DENIES.search(sentence):
            wrong.append(f"the reason sounds as if there is no {problem}")
        if problem == "storm" and PLAYS_DOWN.search(sentence):
            wrong.append("the reason makes a thunderstorm sound harmless")
        if setting != "unsure" and SAYS_UNKNOWN.search(sentence):
            wrong.append(f"the reason sounds unsure, but we know the stop's setting ({setting})")
        if ORDERS.search(sentence):
            wrong.append("the reason tells the traveller what they must do, but it's their choice")
        if not wrong:
            return sentence, []
        problems = problems or wrong
    return None, problems or ["the reason is missing"]


def write_reason(helper, decision, new_stop=None):
    """A reason written by our code, for when the model's own can't be used."""
    name, at = helper.stop["name"], f"{helper.row['arrive_at']:%H:%M}"
    weather = "A thunderstorm" if helper.problem == "storm" else "Rain"
    inside = helper.setting in HAS_INDOOR
    no_shelter = ("it's outdoors" if helper.setting == "outdoor"
                  else "we don't know of an indoor part")
    if decision == "swap":
        return f"{weather} is likely at {name} around {at}, and {new_stop['name']} has an indoor part."
    if decision == "skip":
        return (f"{weather} is likely around {at}, {no_shelter}, and we found no indoor place "
                "nearby that fits your trip.")
    if helper.problem == "storm":
        return (f"{weather} is likely around {at}, but this stop has an indoor part: stay inside, "
                "and leave out anything outdoors.")
    if inside:
        return f"{weather} is likely around {at}, but this stop has an indoor part where you can stay dry."
    return (f"{weather} is likely around {at} and {no_shelter}, but we found no better place, so "
            "bring a raincoat.")


# ---------- The agent loop ----------

def look_after_stop(plan, position, weather, forecast=get_weather, taken=(),
                    cancelled=lambda: False):
    """Get a suggestion for one stop. Changes nothing: apply_change() does that.

    taken: names of places already suggested for other stops. cancelled: a
    function that says if we should stop working; then Cancelled is raised.

    Returns a record with everything that happened. The important parts:
    "decision" (swap, keep or skip), "new_place" (only for swap), "reason",
    "steps", and who made the decision and the reason: "agent" or "code".
    """
    if cancelled():
        raise Cancelled
    helper = StopHelper(plan, position, forecast, taken)
    helper.problem = rain_likely(weather)
    stop, arrive_at = helper.stop, helper.row["arrive_at"]
    judgement = helper.judgements.get(stop["name"])  # None if the map data says it
    record = {"stop": stop["name"], "setting": helper.setting,
              "judgement": judgement, "arrive": f"{arrive_at:%H:%M}",
              "problem": helper.problem, "forecast": describe(weather),
              "test_data": bool(weather.get("test_data")), "steps": []}

    def finish(decision, new_stop=None, reason=None, decided_by="agent"):
        # What we learned about the new place goes with it into the trip.
        new_place = {**new_stop, "setting": helper.setting_of(new_stop)} if new_stop else None
        return {**record, "decision": decision, "new_place": new_place,
                "new_stop": new_place and new_place["name"],
                "reason": reason or write_reason(helper, decision, new_stop),
                "decided_by": decided_by, "reason_by": "agent" if reason else "code"}

    setting = helper.setting
    if setting == "both":
        setting = "both (it has a real indoor part)"
    if judgement and judgement["inside_quote"]:
        setting += f'. Its travel guide says: "{judgement["inside_quote"]}"'
    rule = SETTING_RULES[helper.setting]
    if helper.problem == "storm" and helper.setting in HAS_INDOOR:
        rule += STAIRS_RULE
    messages = [
        {"role": "system", "content": INSTRUCTIONS.format(setting_rule=rule)},
        {"role": "user", "content":
            f"Stop: {stop['name']}\nAbout: {stop['description']} ({stop['kind']})\n"
            f"Setting: {setting}\nWikipedia views per month: {stop['page_views']}\nArrival: {arrive_at:%H:%M}\n"
            f"Forecast then: {describe(weather)}"},
    ]

    # Safety first: with a storm and no known indoor part, our code looks for
    # other places before the model gets a say. None? Then it's skipped.
    must_leave = helper.problem == "storm" and helper.setting not in HAS_INDOOR
    decide_tool = MUST_SWAP_TOOL if must_leave else DECIDE_TOOL
    if must_leave:
        looked = helper.run("find_alternatives", {})
        record["steps"].append({"step": 0, "by": "code", "tool": "find_alternatives",
                                "input": {}, "seconds": 0, "result": looked})
        if not helper.alternatives:
            return finish("skip", decided_by="code")
        messages[1]["content"] += "\nThis stop can't be kept in a thunderstorm. Choose the best replacement."
        messages += [
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "find_alternatives", "arguments": {}}}]},
            {"role": "tool", "tool_name": "find_alternatives",
             "content": json.dumps({"places": looked["places"]}, ensure_ascii=False)}]

    decisions = 0
    for number in range(1, MAX_STEPS + 1):
        if cancelled():
            raise Cancelled
        # Near the end it can only decide, so there is always room for a second try.
        must_decide = number > MAX_STEPS - MAX_DECISIONS
        started = time.perf_counter()
        message = _ask_model(messages, [decide_tool] if must_decide
                             else LOOKUP_TOOLS + [decide_tool])
        calls = message.get("tool_calls") or []
        step = {"step": number, "by": "agent", "tool": None, "input": {},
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
            problems, new_stop = check_decision(helper, arguments)
            reason = None
            if not problems and not (helper.problem == "storm" and not new_stop):
                reason, problems = check_reason(arguments.get("reason"), helper.problem,
                                                helper.setting)
                # The decision itself is fine: the second time, only the reason is replaced.
                if problems and decisions == MAX_DECISIONS:
                    step["result"] = {"accepted": True, "problems": [], "reason_problems": problems}
                    return finish(arguments["decision"], new_stop)
            step["result"] = {"accepted": not problems, "problems": problems}
            if not problems:
                return finish(arguments["decision"], new_stop, reason)
            if decisions == MAX_DECISIONS:
                break
            answer = {"rejected": problems, "note": "Correct this and decide again."}
        elif must_decide:  # it asked for a tool that wasn't offered any more
            answer = step["result"] = {"error": "No more lookups. Use decide now."}
        else:
            step["result"] = helper.run(name, arguments)
            # The label is for our log. The model should treat it as a real storm.
            answer = {k: v for k, v in step["result"].items() if k not in ("test_data", "url", "left_out")}
        messages.append({"role": "tool", "tool_name": name,
                         "content": json.dumps(answer, ensure_ascii=False)})

    # Two bad decisions, or out of steps: our code decides, not the model.
    if must_leave:
        for place in sorted(helper.alternatives.values(), key=lambda p: -p["page_views"]):
            if not check_swap(helper, place):
                return finish("swap", place, decided_by="code")
        return finish("skip", decided_by="code")
    return finish("keep", decided_by="code")


def _forecasts(plan, forecast):
    """The weather at the start, every stop and the destination."""
    return forecast([{**plan["start"], "arrival": plan["departure"]}]
                    + [{**row["stop"], "arrival": row["arrive_at"]} for row in plan["rows"]]
                    + [{**plan["end"], "arrival": plan["arrival"]}])


def needs_check(plan):
    """The positions of the stops that the agent should look at: rain or storms
    are likely and the map doesn't say it's indoor. Empty on a dry day."""
    return [position for position, row in enumerate(plan["rows"])
            if row["stop"]["setting"] != "indoor" and rain_likely(plan["weather"][position + 1])]


def find_change_problems(plan, record):
    """Does a suggested swap or skip (still) fit this plan? Returns (new plan
    without its weather, problems, warnings). The plan is None if it doesn't fit."""
    names = [row["stop"]["name"] for row in plan["rows"]]
    if record["stop"] not in names:
        return None, [f"{record['stop']} is not in the trip any more"], []
    if record["new_stop"] in names:
        return None, [f"{record['new_stop']} is already in the trip"], []
    new_plan, problems = _rebuild(plan, names.index(record["stop"]), record["new_place"])
    if new_plan and record["decision"] == "skip":
        return new_plan, [], problems  # safety first: skipping is always possible
    return (None if problems else new_plan), problems, []


def apply_change(plan, record, forecast=get_weather):
    """Make a suggested swap or skip. Returns (new plan, problems, warnings),
    with new times, route and weather; the plan is None if it doesn't fit."""
    new_plan, problems, warnings = find_change_problems(plan, record)
    return new_plan and add_weather(new_plan, forecast), problems, warnings


def add_weather(new_plan, forecast):
    """A changed plan with the weather for its new times."""
    # The old note was about the time left over, which is different now.
    return {**new_plan, "weather": _forecasts(new_plan, forecast),
            "weather_error": None, "stops_note": None}


# ---------- Too early for a stop ----------

def early_stops(plan):
    """The rows of stops you'd reach before they open (or open again), each with
    "opens" added."""
    found = [(row, opens_later(row["stop"], row["arrive_at"], STAY)) for row in plan["rows"]]
    return [{**row, "opens": opens} for row, opens in found if opens]


def leave_later(plan):
    """The same plan with a later departure, so that no stop is reached before it
    opens. None if that doesn't work, because you'd arrive after your arrive-by
    time or another stop would be closed by then."""
    needed = max(math.ceil((row["opens"].timestamp() - row["arrive_at"].timestamp()) / 60)
                 for row in early_stops(plan))
    rounded = needed + -(plan["departure"].minute + needed) % 5  # leave at 8:25, not 8:23
    for minutes in (rounded, needed):
        later = timedelta(minutes=minutes)
        rows = [{**row, "arrive_at": row["arrive_at"] + later, "leave_at": row["leave_at"] + later}
                for row in plan["rows"]]
        arrival = plan["arrival"] + later
        if not _time_problems([(row["stop"], row["arrive_at"]) for row in rows], arrival,
                              plan["latest"]):
            return {**plan, "departure": plan["departure"] + later, "rows": rows,
                    "arrival": arrival}
    return None


def check_weather(plan, forecast=get_weather):
    """For the terminal: check every stop of a plan from plan_day() and use every
    suggestion straight away. Returns (plan, one record per checked stop).

    forecast is the function that gives the weather; the storm test passes in
    another one. Raises GuideError if Ollama isn't running, or the errors of
    the online services.
    """
    plan = {**plan, "weather": _forecasts(plan, forecast)}
    records, done = [], set()
    while True:
        names = [row["stop"]["name"] for row in plan["rows"]]
        position = next((p for p in needs_check(plan) if names[p] not in done), None)
        if position is None:
            return plan, records
        record = look_after_stop(plan, position, plan["weather"][position + 1], forecast)
        records.append(record)
        done |= {record["stop"], record["new_stop"]}
        if record["decision"] != "keep":
            plan = apply_change(plan, record, forecast)[0] or plan


# ---------- The steps in plain English ----------

def _and(names):
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def explain_steps(record):
    """What happened, for the website: a list of {"text", "rejected"}. rejected
    marks suggestions and places that our code didn't accept."""
    lines = []

    def add(text, rejected=False):
        lines.append({"text": text, "rejected": rejected})

    judgement, stop = record["judgement"], record["stop"]
    if judgement:
        unknown = "The map doesn't say whether this stop is indoor or outdoor. "
        if judgement["source"] is None:
            add(unknown + "We found no guide text about it either, so we don't know.")
        elif record["setting"] == "unsure":
            add(unknown + f"The AI read about it in {judgement['source']}, but couldn't tell.")
        else:
            quotes = [f"“{judgement[key]}”" for key in ("inside_quote", "outside_quote") if judgement[key]]
            meaning = {"both": "partly indoor and partly outdoor"}.get(record["setting"], record["setting"])
            add(unknown + f"The AI read about it in {judgement['source']} and decided it is "
                f"{meaning}, because of the words {_and(quotes)}.")

    for step in record["steps"]:
        who, result, given = ("Our code" if step["by"] == "code" else "The AI"), step["result"], step["input"]
        place = given.get("place", "") if isinstance(given, dict) else ""
        if step["tool"] == "decide" and "accepted" in result:
            choice = (f"swapping to {given.get('new_place') or 'another place'}"
                      if given.get("decision") == "swap" else "keeping the stop")
            if result["accepted"]:
                text = f"The AI suggested {choice}. Our code checked it, and it fits."
                if result.get("reason_problems"):
                    text += (f" The AI's explanation wasn't good enough ({'; '.join(result['reason_problems'])}), "
                             "so our code wrote it.")
                add(text)
            else:
                add(f"The AI suggested {choice}. Our code rejected that: {'; '.join(result['problems'])}.", True)
        elif "error" in result:
            add("The AI asked for something that didn't work, so our code told it to try something else.")
        elif step["tool"] == "find_alternatives":
            found = [p["name"] for p in result["places"]]
            add(f"{who} looked for indoor places within {NEARBY_KM} km that fit your trip. "
                + (f"Found: {_and(found)}." if found else "There were none."))
            if result["left_out"]:
                add("Our code left out: " + "; ".join(
                    f"{name} ({problem})" for name, problem in result["left_out"].items()) + ".", True)
        elif step["tool"] == "search_guides":
            add(f"The AI looked up {place} in the travel guides."
                + ("" if result["text"] else " They say nothing about it."))
        elif step["tool"] == "get_weather":
            add(f"The AI checked the forecast for {result['place']} at {result['time']}: {result['forecast']}.")

    ending = {"swap": f"swap {stop} for {record['new_stop']}", "keep": f"keep {stop}",
              "skip": f"skip {stop}"}[record["decision"]]
    if record["decision"] == "skip":
        add(f"Final suggestion: {ending}. This is a fixed safety rule in our code, not the AI's choice.")
    elif record["decided_by"] == "code":
        add(f"The AI found no answer that passed the checks, so our code decided: {ending}.")
    else:
        add(f"Final suggestion: {ending}.")
        if record["problem"] == "storm" and record["decision"] == "keep":
            add("Our code wrote the advice to stay inside, as it always does for thunderstorms.")
    return lines


# ---------- Trying it out ----------

TEST_KM = 20  # pretend weather covers this far around a place
TEST_STORMS = ["Australian Botanic Garden Mount Annan", "Fitzroy Iron Works", "Big Merino"]
TEST_WEATHER = {
    "storm": {"code": 95, "description": "thunderstorm", "temperature_c": 19,
              "rain_chance_percent": 90, "wind_kmh": 45},
    "rain": {"code": 63, "description": "rain", "temperature_c": 16,
             "rain_chance_percent": 90, "wind_kmh": 20},
}


def pretend_weather(places, kind="storm"):
    """TEST DATA: a forecast function that adds a storm (or rain) around these
    places and otherwise gives the real forecast. Changed forecasts are labelled."""
    def forecast(asked):
        results = get_weather(asked)
        for place, weather in zip(asked, results):
            if any(_distance_km(place["latitude"], place["longitude"],
                                p["latitude"], p["longitude"]) <= TEST_KM for p in places):
                weather.update(TEST_WEATHER[kind], available=True, test_data=True)
        return results
    return forecast


def show_record(record):
    label = "  [TEST DATA: pretend storm]" if record["test_data"] else ""
    print(f"\n--- {record['stop']} ({record['setting']}), {record['arrive']}{label}")
    print(f"    {record['forecast']}")
    if record["judgement"]:
        print(f"  Before the agent: indoor or outdoor? {json.dumps(record['judgement'], ensure_ascii=False)}")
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
    print(f"    {record['reason']} (written by: {record['reason_by']})")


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
        new_plan, records = check_weather(plan, pretend_weather(storms))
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
