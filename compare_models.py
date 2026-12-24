"""Compare small AI models on this PC, to choose one for the travel agents.

The models run on this computer through Ollama (https://ollama.com), so they
are free and need no API key. Each model gets the same two timed tests:

1. Indoor picks: read about 1,000 tokens of facts about six places on the
   Sydney to Canberra drive and pick the three indoor ones for a rainy day.
   Asked three times with the places in a different order, because small
   models tend to favour whatever comes first. All three must be right.
2. Tool call: ask for the weather tool with the right place and time.

Only one model is in memory at a time, so they don't slow each other down.
Facts about the places are summarised from Wikipedia (CC BY-SA 4.0).
"""

import json
import re
import time
import uuid

import requests

OLLAMA_URL = "http://localhost:11434"
MODELS = ["qwen3.5:4b", "qwen3:4b", "qwen3.5:2b"]

# The same settings for every model. They must not change between requests:
# a different context size would make Ollama load the model again.
OPTIONS = {
    "num_ctx": 4096,      # how many tokens fit in the model's working memory
    "num_predict": 1000,  # stop a model that never stops writing
    "temperature": 0,     # always take the likeliest word, for steadier results
}
REQUEST_TIMEOUT_S = 300
UNLOAD_TIMEOUT_S = 30

# Indoor and outdoor places are mixed, and never labelled, so the model has to
# work it out from the facts.
PLACES = [
    ("Australian Botanic Garden Mount Annan", False,
     "A 416-hectare botanic garden in a hilly area between Campbelltown and "
     "Camden, and the largest botanic garden in Australia. It specialises in "
     "native plants and has a collection of over 4,000 species. It was opened "
     "in 1988 by the Duchess of York. Visitors come for the picnic areas, more "
     "than 20 kilometres of walking tracks, a mountain bike trail and themed "
     "plantings such as the Wattle Garden and the Banksia Garden. Over 160 "
     "species of birds live here, along with wallaroos, wallabies and "
     "kangaroos. Two loop roads cross the site, and the top of Sundial Hill "
     "has wide views of the countryside and the Sydney skyline."),
    ("Campbelltown Arts Centre", True,
     "A contemporary arts centre run by Campbelltown City Council, south west "
     "of Sydney. It opened in 2005 on the traditional land of the Dharawal "
     "people. The building has exhibition spaces, a 184-seat performance "
     "studio, workshop rooms and a cafe. Its programme covers visual arts, "
     "performance, dance and music. The permanent collection contains a lot of "
     "contemporary Indigenous art, including fibre art, paintings and works on "
     "paper, by artists such as Emily Kame Kngwarreye and John Mawurndjul. It "
     "also holds 19th-century lithographs and ceramics."),
    ("Morton National Park", False,
     "A national park of 199,745 hectares in the Southern Highlands, South "
     "Coast and Illawarra regions, about 170 kilometres south south-west of "
     "Sydney. Its best-known sight is Fitzroy Falls, beside the main road "
     "between the Southern Highlands and Kangaroo Valley. The park is mostly "
     "a flat plateau cut by steep gorges, and both Fitzroy Falls and Belmore "
     "Falls plunge off the plateau into rainforest gullies. The Shoalhaven "
     "River flows through the north of the park. It opened in 1938 and is "
     "named after Mark Morton, a member of the state parliament who campaigned "
     "for it. The Yuin people attach great significance to the area."),
    ("Bradman Museum", True,
     "A museum in the town of Bowral about the game of cricket and the "
     "Australian batsman Sir Donald Bradman. It opened in 1989, and in "
     "November 2010 the International Cricket Hall of Fame opened in the same "
     "buildings, taking in all of the museum's collection. The exhibition "
     "follows Bradman's career and the story of the game. The museum is next "
     "to Bradman Oval, where he played many games in his early years and which "
     "was named after him in 1947. It attracts cricket fans from Australia and "
     "overseas, and in 2016 the Australian squad visited on the way from "
     "Canberra to Sydney."),
    ("St Saviour's Cathedral", True,
     "The Anglican cathedral of the Diocese of Canberra and Goulburn, in the "
     "city of Goulburn. It was designed by the architect Edmund Blacket, who "
     "spent much of the last nine years of his life working on it, and its "
     "foundation stone was laid in January 1874. Visitors come to see the "
     "interior: a heavily carved hammer beam roof, clustered columns, "
     "elaborately moulded arcades and large windows with stone tracery. Bricks "
     "from the earlier church on the site were reused in the floor, and a "
     "painting of that first church hangs in the narthex. It joined the State "
     "Heritage Register in 2009."),
    ("Lake George", False,
     "A lake about 40 kilometres north-east of Canberra, beside the Federal "
     "Highway. It is believed to be more than a million years old. No river "
     "flows out of it, and it is long, flat and very shallow: about 25 "
     "kilometres long and 10 kilometres wide when full, but in many areas only "
     "around a metre deep. It is known for filling and drying out again, "
     "sometimes for years, and strong winds can push the water back on itself. "
     "Pelicans, snake-necked turtles and yabbies have been recorded here. An "
     "escarpment rises along one side of the lake."),
]
# Each number is the place that comes first; the rest follow on from there.
ORDERS = [0, 2, 4]
INDOOR = {name for name, is_indoor, _ in PLACES if is_indoor}

# The shape the answer must have. It doesn't list the place names or say how
# many to pick, so the model still has to get those right.
PICKS_FORMAT = {
    "type": "object",
    "properties": {
        "picks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["name", "reason"],
            },
        },
    },
    "required": ["picks"],
}

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather forecast for one place at one time today.",
        "parameters": {
            "type": "object",
            "properties": {
                "place": {"type": "string", "description": "The name of the town"},
                "time": {"type": "string", "description": "The time of day"},
            },
            "required": ["place", "time"],
        },
    },
}


# ---------- Talking to Ollama ----------

def ollama(method, path, **kwargs):
    """Send one request to Ollama and return its JSON answer."""
    kwargs.setdefault("timeout", REQUEST_TIMEOUT_S)
    response = requests.request(method, OLLAMA_URL + path, **kwargs)
    if not response.ok:
        raise RuntimeError(f"Ollama said: {response.text.strip()}")
    return response.json()


def download(model):
    """Download a model, printing progress every 10 percent."""
    print(f"Downloading {model}...")
    shown = {}
    with requests.post(f"{OLLAMA_URL}/api/pull", json={"model": model},
                       stream=True, timeout=REQUEST_TIMEOUT_S) as response:
        for line in response.iter_lines():
            if not line:
                continue
            message = json.loads(line)
            if "error" in message:
                raise RuntimeError(f"Could not download {model}: {message['error']}")
            total = message.get("total")
            if total and total > 100_000_000:  # skip the tiny files
                part = message.get("digest")
                tenth = 10 * message.get("completed", 0) // total
                if tenth > shown.get(part, 0):
                    shown[part] = tenth
                    print(f"  {tenth * 10}% of {total / 1e9:.1f} GB")
            elif message.get("status") == "success":
                print("  Done.")
                return
    raise RuntimeError(f"The download of {model} stopped early. Run this again to resume.")


def models_in_memory():
    return ollama("GET", "/api/ps")["models"]


def unload(model):
    """Take a model out of memory, and wait until it has really gone."""
    ollama("POST", "/api/generate", json={"model": model, "keep_alive": 0})
    deadline = time.monotonic() + UNLOAD_TIMEOUT_S
    while any(m["name"] == model for m in models_in_memory()):
        if time.monotonic() > deadline:
            raise RuntimeError(f"{model} would not unload.")
        time.sleep(0.5)


def share_on_graphics_card(model):
    """How much of a loaded model is on the graphics card, in percent."""
    for loaded in models_in_memory():
        if loaded["name"] == model:
            return 100 * loaded["size_vram"] / loaded["size"]
    raise RuntimeError(f"{model} is not in memory.")


def ask(model, question, instructions, **extra):
    """Ask one question with thinking off. Returns the reply and its timings.

    Ollama remembers the start of recent prompts and skips reading it again.
    The random code at the very start makes every prompt new, so the reading
    speed is real.

    qwen3:4b ignores "think": False, because its own template always starts
    with thinking. It then thinks inside its answer, which costs it time.
    """
    messages = [
        {"role": "system", "content": f"{uuid.uuid4().hex} is this chat's code; ignore it. "
                                      + instructions},
        {"role": "user", "content": question},
    ]
    started = time.perf_counter()
    answer = ollama("POST", "/api/chat", json={
        "model": model, "messages": messages, "think": False, "stream": False,
        "options": OPTIONS, "keep_alive": "5m", **extra,
    })
    return answer["message"], {
        "seconds": time.perf_counter() - started,
        "read_tokens": answer.get("prompt_eval_count", 0),
        "read_seconds": answer.get("prompt_eval_duration", 0) / 1e9,
        "written_tokens": answer.get("eval_count", 0),
        "written_seconds": answer.get("eval_duration", 0) / 1e9,
    }


# ---------- The two tests ----------

def simplify(name):
    """Lower case letters and digits only, so small typing differences don't matter."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def check_picks(message):
    """Returns (passed, what the model answered)."""
    try:
        names = [pick["name"] for pick in json.loads(message["content"])["picks"]]
    except (ValueError, KeyError, TypeError):
        return False, f"not a usable answer: {message['content'][:150]!r}"
    passed = sorted(map(simplify, names)) == sorted(map(simplify, INDOOR))
    return passed, ", ".join(names) or "no places"


def is_two_pm(text):
    """True for '2 PM', '2:00 p.m.', '14:00', '2026-12-24T14:00:00' and so on."""
    text = str(text).lower().replace(".", "")
    return bool(re.search(r"(?<![\d:])(0?2(:00){0,2}\s*pm|14(:00){1,2})(?![\d:])", text))


def check_tool_call(message):
    """Returns (passed, what the model answered)."""
    calls = [call["function"] for call in message.get("tool_calls") or []]
    if not calls:
        return False, f"no tool call: {message['content'][:150]!r}"
    shown = "; ".join(f"{c['name']}({json.dumps(c['arguments'])})" for c in calls)
    arguments = calls[0]["arguments"]
    passed = (len(calls) == 1
              and calls[0]["name"] == "get_weather"
              and simplify(str(arguments.get("place", ""))).startswith("goulburn")
              and is_two_pm(arguments.get("time", "")))
    return passed, shown


def test_picks(model, first_place):
    places = PLACES[first_place:] + PLACES[:first_place]
    facts = "\n\n".join(f"{name}\n{text}" for name, _, text in places)
    message, timing = ask(
        model,
        f"These places are on the drive from Sydney to Canberra:\n\n{facts}\n\n"
        "It is raining all day. Pick the 3 indoor places. Use the exact place "
        "names and give a reason of at most 8 words for each. "
        'Answer as JSON: {"picks": [{"name": "...", "reason": "..."}]}',
        "You plan day trips by car in Australia.",
        format=PICKS_FORMAT)
    return check_picks(message), timing


def test_tool_call(model):
    message, timing = ask(
        model, "What will the weather be like in Goulburn at 2 PM today?",
        "You help with road trips. Use the tools you have to look things up.",
        tools=[WEATHER_TOOL])
    return check_tool_call(message), timing


# ---------- Running and reporting ----------

def test_model(model):
    """Load a model, run both tests, unload it, and return its results."""
    print(f"\n{model}: loading and warming up (not counted)...")
    timings = []
    picks_right = 0
    try:
        ask(model, "Say hello in five words.", "You are friendly.")
        for first_place in ORDERS:
            (passed, answer), timing = test_picks(model, first_place)
            print(f"  Indoor picks, {timing['read_tokens']}-token prompt: "
                  f"{'right' if passed else 'WRONG'} - {answer}")
            picks_right += passed
            timings.append(timing)
        (tool_ok, answer), timing = test_tool_call(model)
        print(f"  Tool call: {'right' if tool_ok else 'WRONG'} - {answer}")
        timings.append(timing)
        on_card = share_on_graphics_card(model)
    finally:
        unload(model)

    def total(key):
        return sum(timing[key] for timing in timings)

    return {
        "model": model,
        "reading": total("read_tokens") / total("read_seconds"),
        "writing": total("written_tokens") / total("written_seconds"),
        "seconds": total("seconds"),
        "on_card": on_card,
        "picks_right": picks_right,
        "picks_ok": picks_right == len(ORDERS),
        "tool_ok": tool_ok,
    }


def print_table(results):
    print("\nSpeeds are in tokens per second (a token is about 3/4 of a word).")
    print("Total is the time for all four questions, without loading or warming up.\n")
    row = "{:<12} {:>8} {:>8} {:>8} {:>14} {:>13} {:>10}"
    header = row.format("Model", "Reading", "Writing", "Total", "Graphics card",
                        "Indoor picks", "Tool call")
    print(header)
    print("-" * len(header))
    for r in results:
        print(row.format(
            r["model"], f"{r['reading']:.0f}", f"{r['writing']:.1f}",
            f"{r['seconds']:.1f} s", f"{r['on_card']:.0f}%",
            f"{'pass' if r['picks_ok'] else 'FAIL'} {r['picks_right']}/{len(ORDERS)}",
            "pass" if r["tool_ok"] else "FAIL"))


def recommend(results):
    """The fastest model that passed both tests."""
    passed = [r for r in results if r["picks_ok"] and r["tool_ok"]]
    if not passed:
        return "No model passed both tests, so none can be recommended."
    best = min(passed, key=lambda r: r["seconds"])
    return f"Recommended: {best['model']}, the fastest model that passed both tests."


def main():
    try:
        installed = {m["name"] for m in ollama("GET", "/api/tags")["models"]}
        for model in MODELS:
            if model not in installed:
                download(model)
        for loaded in models_in_memory():
            if loaded["name"] in MODELS:
                unload(loaded["name"])
            else:
                print(f"Note: {loaded['name']} is also in memory and may slow the tests.")
        results = [test_model(model) for model in MODELS]
    except requests.ConnectionError:
        raise SystemExit("Lost contact with Ollama. Check that it is running, then try again.")
    except (RuntimeError, requests.Timeout) as error:
        raise SystemExit(f"Stopped: {error}")
    print_table(results)
    print("\n" + recommend(results))


if __name__ == "__main__":
    main()
