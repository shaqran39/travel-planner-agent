"""The stop finder: an AI agent that chooses stops with evidence from travel guides.

The planner in trip.py ranks places by how often people read their Wikipedia page.
This agent reads instead. For each section of the drive it gets the shortlist (up to
3 places) and chooses the one most worth visiting.

This is "agentic RAG". In ordinary RAG (describe.py) our code decides what to search
for, once. Here the model writes its own searches, judges the results, and searches
again with other words if they aren't good enough (at most 3 times per section).

The model only chooses. Our code checks that the place is on the shortlist, that the
quote is really in the guide and is about that place, and that the reason claims nothing
the text doesn't say. If the evidence is weak, the current planner's choice stays.

Then trip.py fits the choices into the day, exactly as it does for the current planner:
the time, the route and the opening hours are never up to the model. It isn't told any
opening hours either, because most of them are guesses.

The loop and its helpers are shared with weather_agent.py. Not on the website yet.
Try it:  python stop_agent.py            the test trip, compared with the current planner
         python stop_agent.py --runs 3
"""

import argparse
import json
import re
import time
from datetime import date, timedelta
from datetime import time as clock_time

import requests

from describe import (_is_close, _name_words, _same_name, _sentences, _shorten, _without_details,
                      find_problems)
from guides import GuideError, prepare_guides, search_guides
from route import RouteServiceError, get_drive_minutes
from stops import ServiceBusyError, _distance_km
from trip import (MAX_EXTRA_DRIVE_MINUTES, MINUTES_PER_STOP, PARKING_MINUTES, TripProblem,
                  fit_stops, parse_date, plan_day)
from weather import WeatherServiceError
from weather_agent import _and, _ask_model, _plain, _same_text, _show_times, _text, _tool

MAX_SEARCHES = 3         # per section
MAX_DECISIONS = 2        # one decision, and one more try if a check fails
MAX_STEPS = 8            # answers from the model per section
RESULTS_PER_SEARCH = 4
MAX_RESULT_WORDS = 90    # guide text shown per result
MIN_QUOTE_WORDS = 4      # not counting the place's own name
MAX_REASON_WORDS = 40
SAME_SPOT_KM = 0.5
ARTWORK_WORDS = {"sculpture", "statue", "monument", "memorial"}
# Parts of a guide that say nothing about whether a place is worth a visit.
SKIP_SECTIONS = {"get in", "get around", "eat", "drink", "sleep", "buy", "connect", "cope",
                 "stay safe", "stay healthy", "go next"}
# Opening hours in guides are often old, and ours are mostly guesses.
SAYS_HOURS = re.compile(r"\b(opening hours?|open (daily|every|from|at|until|all|on)|closed|"
                        r"\d{1,2}(:\d\d)? ?[ap]m)\b", re.I)

INSTRUCTIONS = """You choose stops for a road trip in Australia. For one section of the drive you \
get a shortlist. Find the place that is most worth visiting, using travel guides.

You work in steps, with one tool at a time:
- search_guides finds guide text. You write the search words. Name one place, or one thing to \
see, per search. You have 3 searches.
- judge_results: say what the results tell you about the shortlist, and what to do next.
- choose_stop: choose a place, with a quote that shows why it is worth a visit.

How to judge:
- Good evidence says what visitors can see or do at a place on the shortlist.
- Weak evidence only names a place, or only says where it is.
- If the results aren't good enough, search again with different words, such as another place's name.
- Compare the places that the guides do write about. Many places have no guide text at all. That is \
no reason to give up: if one place has good evidence, you can choose it.

Rules:
- Use only facts from the search results, not what you know yourself.
- Don't use opening hours as a reason."""

SEARCH_TOOL = _tool(
    "search_guides", "Search the travel guides around this section of the drive.", ["query"],
    query=_text("The search words"))
CHOOSE_TOOL = _tool(
    "choose_stop", "Choose the place that is most worth visiting.", ["place", "quote", "reason"],
    place=_text("The exact name of a place on the shortlist"),
    quote=_text("One sentence copied exactly from a result about that place, that shows what "
                "visitors can see or do there"),
    reason=_text("One sentence for the traveller: why this place is worth a visit"))
JUDGE_TOOL = _tool(
    "judge_results", "Judge the search results so far.", ["judgement", "verdict"],
    judgement=_text("At most 15 words: which places do the results say something useful "
                    "about, and what is missing?"),
    verdict=_text("choose: there is good evidence for at least one place; search_again: the results "
                  "aren't good enough yet and there are searches left; too_weak: there is no good "
                  "evidence for any place", "choose", "search_again", "too_weak"),
    next_query=_text("Only for search_again: new search words, different from before"))
# Always the same list: if it changed, the model would have to read everything again,
# which is slow. Our code says which tool comes next.
TOOLS = [SEARCH_TOOL, JUDGE_TOOL, CHOOSE_TOOL]


# ---------- What could fit ----------

def possible_options(plan):
    """The shortlist without places that can't be in this trip at all: too far out of
    the way, or closed whenever you could be there. Only confirmed hours count here.
    Returns [(section, options, {name: why it was left out})]."""
    places = [p for section in plan["shortlist"] for p in section["options"]]
    if not places:
        return []
    drive = get_drive_minutes([(p["latitude"], p["longitude"])
                               for p in (plan["start"], plan["end"], *places)])
    problems, stay = {}, timedelta(minutes=MINUTES_PER_STOP)
    for number, place in enumerate(places, 2):
        there, onwards = drive[0][number], drive[number][1]
        if there is None or onwards is None:
            problems[place["name"]] = "no driving route"
            continue
        first = plan["departure"] + timedelta(minutes=there + PARKING_MINUTES)
        last = plan["latest"] - timedelta(minutes=onwards)
        times = place["hours"]["times"] if place["hours"]["confirmed"] else None
        if there + onwards - drive[0][1] > MAX_EXTRA_DRIVE_MINUTES:
            problems[place["name"]] = "too far out of the way"
        elif last - first < stay:
            problems[place["name"]] = "no time for it"
        elif times is not None and not any(min(end, last) - max(start, first) >= stay
                                           for start, end in times):
            problems[place["name"]] = "closed when you could be there"
    return [(section, [p for p in section["options"] if p["name"] not in problems],
             {p["name"]: problems[p["name"]] for p in section["options"] if p["name"] in problems})
            for section in plan["shortlist"]]


# ---------- Searching, and what a result is about ----------

def _is_about(chunk, place):
    """Is this whole piece of guide text about the place: its own listing or page?"""
    if (_same_name(place["name"], chunk["title"])
            and _is_close(place, chunk["page_latitude"], chunk["page_longitude"])):
        return True  # also for a listing on it, such as a walk in a national park
    if not chunk["name"]:
        return False
    if chunk["latitude"] is None:
        return _same_name(place["name"], chunk["name"])
    if _same_name(place["name"], chunk["name"]):
        return _is_close(place, chunk["latitude"], chunk["longitude"])
    # "Australian Botanic Garden" for "Australian Botanic Garden Mount Annan": a
    # shorter name is fine, but only at the same spot.
    words = _name_words(chunk["name"])
    return (len(words) >= 2 and words < _name_words(place["name"])
            and _distance_km(place["latitude"], place["longitude"],
                             chunk["latitude"], chunk["longitude"]) <= SAME_SPOT_KM)


def _names(text, place):
    """Does a text mention the place by its name? "Dreamers Gate" is enough for
    "Dreamer's Gate Sculpture"."""
    name = _plain(place["name"])
    first, _, last = name.rpartition(" ")
    options = [name] + ([first] if last in ARTWORK_WORDS and " " in first else [])
    return any(f" {option} " in f" {_plain(text)} " for option in options)


def _useful_text(chunk, options):
    """The part of a result to show: if a longer text only mentions a place, start there."""
    text = _without_details(chunk["text"])
    if not any(_is_about(chunk, p) for p in options):
        sentences = _sentences(text)
        first = next((i for i, s in enumerate(sentences) if any(_names(s, p) for p in options)), 0)
        text = " ".join(sentences[first:])
    return " ".join(_shorten(text, MAX_RESULT_WORDS).split()[:2 * MAX_RESULT_WORDS])


class SectionHelper:
    """The search tool for one section, and what it has found so far."""

    def __init__(self, options):
        self.options = options
        self.near = [(p["latitude"], p["longitude"]) for p in options]
        self.queries = []
        self.results = []

    def search(self, query):
        words = " ".join(sorted(set(_plain(query).split())))
        if not words:
            return {"error": "Write some search words."}
        repeated = words in self.queries
        self.queries.append(words)
        if repeated:  # it still uses up a search, or it could go on forever
            return {"query": query, "results": [], "repeated": True}
        shown, known = [], {r["text"] for r in self.results}
        for chunk in search_guides(query, near=self.near, limit=30):
            if chunk["section"].split(" > ")[0].lower() in SKIP_SECTIONS or "Climate" in chunk["section"]:
                continue
            text = _useful_text(chunk, self.options)
            if not text or text in known:
                continue
            about = [p["name"] for p in self.options if _is_about(chunk, p) or _names(text, p)]
            result = {"about": about, "text": text,
                      "source": f"Wikivoyage: {chunk['title']}", "url": chunk["url"], "chunk": chunk}
            self.results.append(result)
            shown.append(result)
            known.add(text)
            if len(shown) == RESULTS_PER_SEARCH:
                break
        return {"query": query, "results": shown}

    def for_model(self, found):
        """What the model gets to read about a search."""
        return {"results": [{k: r[k] for k in ("about", "text")} for r in found["results"]],
                **({"note": "You searched for this before. Use different words."}
                   if found.get("repeated") else {}),
                "no_text_yet_about": self.without_text(), "searches_left": self.searches_left(), "next": "Use judge_results now."}

    def searches_left(self):
        return MAX_SEARCHES - len(self.queries)

    def without_text(self):
        """The places that no result mentions."""
        return [p["name"] for p in self.options
                if not any(p["name"] in r["about"] for r in self.results)]

    def untried(self):
        """A place without any text yet, that wasn't searched for by its name."""
        names = [n for n in self.without_text() + [p["name"] for p in self.options]
                 if " ".join(sorted(set(_plain(n).split()))) not in self.queries]
        return names[0] if names else self.options[0]["name"]

    def described(self):
        """The places with a guide text of their own, not only a mention."""
        return [p["name"] for p in self.options if any(_is_about(r["chunk"], p) for r in self.results)]

    def has_evidence(self):
        return len(self.without_text()) < len(self.options)


# ---------- Checking a choice ----------

def check_choice(helper, answer):
    """Check a chosen place and its quote. Returns (problems, place, result)."""
    place = next((p for p in helper.options if _same_text(p["name"], answer.get("place") or "")), None)
    if place is None:
        return [f'"{answer.get("place")}" is not on the shortlist'], None, None
    quote = _plain(answer.get("quote") or "")
    own_words = set(_plain(place["name"]).split())
    if len([w for w in quote.split() if w not in own_words]) < MIN_QUOTE_WORDS:
        return ["the quote is too short to show why the place is worth a visit"], None, None
    found = [r for r in helper.results if f" {quote} " in f" {_plain(r['text'])} "]
    if not found:
        return ["the quote is not copied exactly from a search result"], None, None
    for result in found:
        around = " ".join(s for s in _sentences(result["text"])
                          if _plain(s) in quote or quote in _plain(s))
        if _is_about(result["chunk"], place) or _names(around or answer["quote"], place):
            if SAYS_HOURS.search(answer["quote"]):
                return ["the quote is about opening hours, not about the place"], None, None
            return [], place, result
    return [f"the quote is not about {place['name']}"], None, None


def check_reason(helper, reason, result):
    """The first sentence of the reason, and what is wrong with it."""
    sentences = _sentences(" ".join(str(reason or "").split()))
    if not sentences:
        return None, ["the reason is missing"]
    names = " ".join(p["name"] for p in helper.options)
    problems = find_problems(sentences[0], result["text"], names, "1")
    if SAYS_HOURS.search(sentences[0]):
        problems.append("the reason is about opening hours")
    if len(sentences[0].split()) > MAX_REASON_WORDS:
        problems.append("the reason is too long")
    return sentences[0], problems


# ---------- The agent loop ----------

def choose_for_section(section, options, left_out, current):
    """Let the agent choose for one section. current: the current planner's stops here.

    Returns a record: "decision" ("choose" or "keep"), "place" (only for choose), "quote",
    "url", "source", "reason", "why" (for keep), "steps" and "decided_by"."""
    record = {"section": section["section"], "from_km": section["from_km"],
              "to_km": section["to_km"], "options": [p["name"] for p in options],
              "left_out": left_out, "current": current, "steps": []}
    began = time.perf_counter()

    def finish(decision, why=None, decided_by="agent", **more):
        return {"place": None, "quote": None, "url": None, "source": None, "reason": None,
                **record, "decision": decision, "why": why, "decided_by": decided_by,
                "seconds": round(time.perf_counter() - began, 1), **more}

    if not options:
        return finish("keep", "no place on the shortlist can fit this trip", "code")
    helper = SectionHelper(options)
    shortlist = "\n".join(f"- {p['name']} ({p['kind']}): {p['description']}" for p in options)
    messages = [{"role": "system", "content": INSTRUCTIONS},
                {"role": "user", "content": f"Shortlist for km {section['from_km']} to "
                                            f"{section['to_km']} of the drive:\n{shortlist}"}]
    decisions, wanted, fallback, looked_twice = 0, "search_guides", None, False
    for number in range(1, MAX_STEPS + 1):
        started = time.perf_counter()
        message = _ask_model(messages, TOOLS)
        calls = message.get("tool_calls") or []
        step = {"step": number, "tool": None, "input": {}, "result": {},
                "seconds": round(time.perf_counter() - started, 1)}
        record["steps"].append(step)
        if not calls or calls[0]["function"]["name"] != wanted:
            answer = step["result"] = {"error": f"Use {wanted} now."}
            messages += [{"role": "assistant", "content": message.get("content") or ""},
                         {"role": "user", "content": answer["error"]}]
            continue
        used, given = wanted, calls[0]["function"]["arguments"] or {}
        step.update(tool=used, input=given)
        messages.append({"role": "assistant", "content": "", "tool_calls": calls[:1]})

        query = None
        if used == "search_guides":
            query = str(given.get("query") or "")
        elif used == "judge_results":
            verdict, left = given.get("verdict"), helper.searches_left()
            if verdict == "choose" and helper.has_evidence():
                wanted, answer = "choose_stop", {"next": "Use choose_stop now."}
            elif verdict != "search_again" and helper.has_evidence() or not left:
                described = helper.described()
                if looked_twice or not described:
                    return finish("keep", "the evidence in the guides is weak" if verdict == "too_weak"
                                  else "the AI never clearly said that the evidence was good enough")
                # A small model sometimes gives up because one place has no text.
                looked_twice = True
                step["second_look"] = described
                answer = {"note": f"The guides do have a text about {_and(described)}. If it says what "
                                  "visitors can see or do there, that is good evidence. Judge again: "
                                  "choose or too_weak?", "next": "Use judge_results now."}
            else:  # search again, or there is no evidence at all and it hasn't tried enough
                query = str(given.get("next_query") or "") or helper.untried()
                step["query_by"] = "agent" if given.get("next_query") else "code"
        if query is not None:
            found = step["result"] = helper.search(query)
            if "error" in found:
                answer = found
            else:
                answer = helper.for_model(found)
                if not helper.searches_left() and not helper.has_evidence():
                    return finish("keep", "the guides say nothing about these places", "code")
                wanted = "judge_results"
        elif used == "choose_stop":
            decisions += 1
            problems, place, result = check_choice(helper, given)
            if not problems:
                reason, problems = check_reason(helper, given.get("reason"), result)
                choice = {"place": place, "quote": given["quote"].strip(), "url": result["url"],
                          "source": result["source"]}
                if not problems:
                    step["result"] = {"accepted": True, "problems": []}
                    return finish("choose", **choice, reason=reason, reason_by="agent")
                # The choice is fine, only its reason isn't. If the second try is no
                # better, we show the guide's own words.
                fallback = {**choice, "reason_by": "code",
                            "reason": f"The travel guide says: “{choice['quote']}”"}
            step["result"] = {"accepted": False, "problems": problems}
            if decisions == MAX_DECISIONS:
                break
            answer = {"rejected": problems, "note": "Correct this and use choose_stop again."}
        messages.append({"role": "tool", "tool_name": used,
                         "content": json.dumps(answer, ensure_ascii=False)})
    if fallback:
        return finish("choose", **fallback)
    return finish("keep", "the agent gave no answer that passed our checks", "code")


def find_stops_with_agent(plan):
    """Choose the stops of a plan from plan_day() again, with the agent. Returns (new plan
    without weather, records). The given plan isn't changed. Raises GuideError if Ollama
    isn't running, or the errors of the online services."""
    prepare_guides(plan["direct_route"]["points"])
    now = [row["stop"] for row in plan["rows"]]
    records, favourites, first = [], set(), []
    for section, options, left_out in possible_options(plan):
        current = [s["name"] for s in now if s["section"] == section["section"]]
        record = choose_for_section(section, options, left_out, current)
        records.append(record)
        if record["decision"] == "choose":
            favourites.add(record["place"]["name"])
            first.append(record["place"])
        else:
            favourites |= set(current)

    # The favourites go first; the planner's other good places can fill the time left.
    options = first + [s for s in plan["good"] if s["name"] in favourites and s not in first]
    options += [s for s in plan["good"] if s not in options]
    route, rows, arrival, totals = fit_stops(options, plan["direct_route"], plan["start"], plan["end"],
                                             plan["departure"], plan["latest"], favourites)
    names = {row["stop"]["name"] for row in rows}
    for record in records:
        record["in_trip"] = record["decision"] == "choose" and record["place"]["name"] in names
    return {**plan, "route": route, "rows": rows, "arrival": arrival, "totals": totals,
            "weather": [None] * (len(rows) + 2), "stops_note": None}, records


# ---------- The steps in plain English ----------

def explain_steps(record):
    """What happened in one section, as a list of sentences."""
    lines = []
    if record["left_out"]:
        lines.append("Our code left out: " + "; ".join(
            f"{name} ({why})" for name, why in record["left_out"].items()) + ".")
    if record["options"]:
        lines.append(f"The AI could choose from {_and(record['options'])}.")
    searches = 0
    for step in record["steps"]:
        given, result = step["input"], step["result"]
        if step["tool"] == "judge_results":
            verdict = {"choose": "good enough to choose", "search_again": "not good enough, search again",
                       "too_weak": "too weak"}.get(given.get("verdict"), "unclear")
            lines.append(f"The AI judged the results: {verdict}. “{str(given.get('judgement') or '').strip()}”")
            if step.get("second_look"):
                lines.append(f"Our code asked for a second look, because the guides do have a text about "
                             f"{_and(step['second_look'])}.")
        if "results" in result:
            searches += 1
            about = list(dict.fromkeys(n for r in result["results"] for n in r["about"]))
            who = "Our code" if step.get("query_by") == "code" else "The AI"
            lines.append(f"Search {searches}: {who} searched {'again, ' if searches > 1 else ''}for "
                         f"“{result['query']}”. "
                         + ("That was the same search as before, so it found nothing new."
                            if result.get("repeated") else
                            (f"It found {len(result['results'])} new texts" if len(result['results']) != 1 else "It found 1 new text")
                            + ", "
                            + (f"with something about {_and(about)}." if about
                               else "none about a place on the shortlist.")))
        elif step["tool"] == "choose_stop":
            text = f"The AI chose {given.get('place')}, with the quote “{given.get('quote')}”. "
            lines.append(text + ("Our code checked that the quote is in the guide and about this place."
                                 if result["accepted"] else
                                 f"Our code rejected that: {'; '.join(result['problems'])}."))
        elif "error" in result:
            lines.append("The AI gave an answer we couldn't use, so our code asked again.")
    current = _and(record["current"]) if record["current"] else "no stop in this section"
    if record.get("reason_by") == "code":
        lines.append("The choice itself is fine, so our code replaced only the reason, with the guide's words.")
    if record["decision"] == "keep":
        lines.append(f"Result: we keep the current planner's choice ({current}), because {record['why']}.")
    else:
        lines.append(f"Result: {record['place']['name']}. {record['reason']} (Source: {record['source']}, "
                     f"{record['url']}) The current planner has: {current}.")
        if not record.get("in_trip", True):
            lines.append("It didn't make it into the trip: our code found a better day without it, given "
                         "the time, the route and the opening hours"
                         + ("." if record["place"]["hours"]["confirmed"]
                            else " (its hours are a guess)."))
    return lines


# ---------- Trying it out ----------

def main():
    parser = argparse.ArgumentParser(description="Try the stop finder on the test trip.")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--date", default="tomorrow", help="such as 30/12/2026")
    options = parser.parse_args()
    day = parse_date(options.date, date.today())
    if day is None:
        raise SystemExit("I can't read that date. Try 30/12/2026.")

    from geocode import geocode
    began = time.perf_counter()
    plan = plan_day(geocode("Sydney Town Hall"), geocode("Parliament House, Canberra"), day,
                    clock_time(8, 0), clock_time(19, 0))
    print(f"\n=== The current planner, {day:%A %d %B %Y} ({time.perf_counter() - began:.0f} s) ===")
    _show_times(plan)
    before = [row["stop"]["name"] for row in plan["rows"]]
    summary = []
    for run in range(1, options.runs + 1):
        began = time.perf_counter()
        new_plan, records = find_stops_with_agent(plan)
        seconds = time.perf_counter() - began
        print(f"\n=== Run {run} with the stop finder ({seconds:.0f} s) ===")
        for record in records:
            print(f"\nSection {record['section']} (km {record['from_km']} to {record['to_km']}, "
                  f"{record['seconds']:.0f} s)")
            for line in explain_steps(record):
                print(f"  - {line}")
        print(f"\nThe trip after run {run}:")
        _show_times(new_plan)
        after = [row["stop"]["name"] for row in new_plan["rows"]]
        summary.append((run, seconds, [n for n in after if n in before],
                        [n for n in after if n not in before], [n for n in before if n not in after]))
    print("\n=== Compared with the current planner ===")
    for run, seconds, same, added, gone in summary:
        print(f"Run {run} ({seconds:.0f} s)\n  same:    {', '.join(same) or '-'}\n"
              f"  added:   {', '.join(added) or '-'}\n  removed: {', '.join(gone) or '-'}")


if __name__ == "__main__":
    try:
        main()
    except TripProblem as problem:
        raise SystemExit(str(problem))
    except (RouteServiceError, ServiceBusyError, WeatherServiceError, GuideError) as error:
        raise SystemExit(f"{error} Please try again later.")
    except requests.RequestException as error:
        raise SystemExit(f"Could not reach an online service ({error}). Please try again later.")
