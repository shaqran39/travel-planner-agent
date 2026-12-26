"""Write a short description of a stop: the "write" half of RAG.

describe_stop(stop) works in this order:
1. Look for guide text about exactly this stop, using search_guides(). The
   name and the location are both checked here, in code.
2. If Wikivoyage has nothing, use the introduction of its Wikipedia page.
3. If that has nothing either, say so. The AI model isn't asked at all.
4. Ask the model for 2 or 3 sentences based only on that text.
5. Check the answer against the text. If something isn't in the text, or the
   sentences are too long to read easily, ask once more. If it's still wrong,
   use a short quote from the text instead.

The checks catch invented numbers, names, dates and common claims such as
"free" or "oldest". They can't catch every wrong statement: a sentence can use
only words from the text and still get the meaning wrong.

describe_stops(stops) does this for a whole trip, and gets the guides near each
stop ready first. The website uses that one.
Text from Wikivoyage and Wikipedia is available under CC BY-SA 4.0, so always
show the source's name and link with the description.
"""

import re
import time
from pathlib import Path
from urllib.parse import unquote

import requests

from guides import (OLLAMA_URL, GuideError, ask_wiki, prepare_guides, search_guides)
from route import RouteServiceError, ask_for_place, get_route
from stops import ServiceBusyError, _distance_km, _load, _save, find_stops

# The AI model that writes. To try another one, change only this line.
WRITING_MODEL = "qwen3.5:4b"

MODEL_OPTIONS = {
    "num_ctx": 2048,     # room for the instructions, the text and the answer
    "num_predict": 200,  # stop a model that never stops writing
    "temperature": 0,    # always take the likeliest word: fewer surprises
}

NOT_FOUND = "No guide information found"
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
WIKIPEDIA_PAGE = "https://en.wikipedia.org/wiki/"
LICENCE = "CC BY-SA 4.0"

SAVED_FILE = Path(__file__).parent / "descriptions.json"
KEEP_DAYS = 30
WRITING_VERSION = 2      # raise this after changing the instructions or checks

MATCH_KM = 2             # text must be about a place this close to the stop...
PARK_MATCH_KM = 25       # ...or this close for national parks (they're big)
SEARCH_LIMIT = 30        # how many search results to check
MIN_SOURCE_WORDS = 5     # less than this doesn't describe anything
# With little text, asking for 2 sentences makes the model invent the second.
THIN_SOURCE_WORDS = 30   # less than this: 1 or 2 sentences
TINY_SOURCE_WORDS = 20   # less than this: 1 sentence
MAX_SOURCE_WORDS = 250
MAX_ANSWER_WORDS = 80
MAX_QUOTE_WORDS = 40
MAX_SENTENCE_WORDS = 30  # longer sentences get clumsy

# Mistakes we know about in the guides: what the page says -> what we use.
# La Perouse is a suburb of Sydney, named after a French explorer.
KNOWN_MISTAKES = {"the French town of La Perouse": "La Perouse"}

# On a guide page about the stop itself, the parts that describe it. "See" and
# "Do" are left out, because they describe smaller places inside it.
DESCRIBING_SECTIONS = ("introduction", "understand")


# ---------- Step 1: guide text about exactly this stop ----------

def _name_words(name):
    """'The Big Merino' -> {'big', 'merino'}"""
    return set(re.findall(r"[^\W_]+", re.sub(r"['’‘]", "", name.lower()))) - {"the", "and", "of"}


def _same_name(name, other):
    """True if two names have the same words. Sharing some isn't enough:
    Camden Museum is not the Camden Museum of Aviation."""
    # Wikipedia adds the town to some titles: "Collingwood, Liverpool".
    options = [_name_words(name), _name_words(re.sub(r"(,.*|\(.*\))$", "", name))]
    return bool(_name_words(other)) and _name_words(other) in options


def _is_close(stop, lat, lon):
    """True if a location is known and close enough to be the same place."""
    if lat is None or lon is None:
        return False
    limit = PARK_MATCH_KM if stop.get("kind") == "National park" else MATCH_KM
    return _distance_km(stop["latitude"], stop["longitude"], lat, lon) <= limit


def _without_details(text):
    """A listing's text without its kind, and without the address, hours and
    price at the end (those go out of date, so they shouldn't be retold)."""
    text = re.sub(r"^[A-Z][a-z ]+: ", "", text)
    return re.split(r" (?:Address|Directions|Hours|Price): ", text)[0]


def _shorten(text, max_words):
    """Keep whole sentences, up to max_words (but always at least one).
    Sentences like "The record is ." lost a number on the way, so skip them."""
    kept = []
    for sentence in _sentences(text):
        if re.search(r"\s[.,;]", sentence):
            continue
        if kept and len(" ".join(kept + [sentence]).split()) > max_words:
            break
        kept.append(sentence)
    return " ".join(kept)


def _from_wikivoyage(stop):
    """(source, searched). source is None if no text is about this stop;
    searched is False if there are no saved guides around here at all."""
    results = search_guides(stop["name"], near=(stop["latitude"], stop["longitude"]),
                            limit=SEARCH_LIMIT)
    listings, page_parts = [], []
    for chunk in results:
        if chunk["name"]:
            # A listing: its own name and its own location must both match.
            if (_same_name(stop["name"], chunk["name"])
                    and _is_close(stop, chunk["latitude"], chunk["longitude"])):
                text = _without_details(chunk["text"])
                about = text.split(". ", 1)[1] if ". " in text else ""
                if len(about.split()) >= MIN_SOURCE_WORDS:
                    listings.append((text, chunk))
        # Not a listing: the whole page must be about the stop.
        elif (_same_name(stop["name"], chunk["title"])
              and _is_close(stop, chunk["page_latitude"], chunk["page_longitude"])):
            top = chunk["section"].split(" > ")[0].lower()
            if top in DESCRIBING_SECTIONS and "climate" not in chunk["section"].lower():
                page_parts.append((DESCRIBING_SECTIONS.index(top), chunk))

    # Use one page only, so there is one clear source to name and link.
    if page_parts:
        page_parts.sort(key=lambda part: part[0])  # introduction first
        chunk = page_parts[0][1]
        text = " ".join(part["text"] for _, part in page_parts)
        url = chunk["url"].split("#")[0]
    elif listings:
        text, chunk = max(listings, key=lambda listing: len(listing[0]))
        url = chunk["url"]
    else:
        return None, bool(results)
    return {"source": f"Wikivoyage: {chunk['title']}", "url": url,
            "text": _shorten(text, MAX_SOURCE_WORDS)}, True


# ---------- Step 2: or its Wikipedia introduction ----------

def _wikidata_location(wikidata_id):
    """Some Wikipedia pages have no coordinates; Wikidata often does."""
    data = ask_wiki({"action": "wbgetentities", "ids": wikidata_id, "props": "claims"},
                    api=WIKIDATA_API)
    for claim in data["entities"][wikidata_id]["claims"].get("P625", []):  # P625 = location
        value = claim["mainsnak"].get("datavalue", {}).get("value")
        if value:
            return {"lat": value["latitude"], "lon": value["longitude"]}
    return {}


def _from_wikipedia(stop):
    """The introduction of the stop's Wikipedia page, or None."""
    if not (stop.get("url") or "").startswith(WIKIPEDIA_PAGE):
        return None  # stops.py found no Wikipedia page for this stop
    title = unquote(stop["url"][len(WIKIPEDIA_PAGE):]).replace("_", " ")
    data = ask_wiki({
        "titles": title, "redirects": 1, "prop": "extracts|coordinates|info|pageprops",
        "exintro": 1, "explaintext": 1, "inprop": "url",
    }, api=WIKIPEDIA_API)
    page = data["query"]["pages"][0]
    place = (page.get("coordinates") or [{}])[0]
    wikidata_id = page.get("pageprops", {}).get("wikibase_item")
    if not place and wikidata_id:
        place = _wikidata_location(wikidata_id)
    text = re.sub(r"\s+", " ", page.get("extract") or "").strip()
    if (not _same_name(stop["name"], page["title"])
            or not _is_close(stop, place.get("lat"), place.get("lon"))
            or len(text.split()) < MIN_SOURCE_WORDS):
        return None
    return {"source": f"Wikipedia: {page['title']}", "url": page["fullurl"],
            "text": _shorten(text, MAX_SOURCE_WORDS)}


_found_texts = {}  # stop -> its text


def find_guide_text(stop):
    """The text about exactly this stop from Wikivoyage, or else Wikipedia: a
    dict with source, url and text, or None. Used by weather_agent.py."""
    # Remember it while the program runs: searching again would load the
    # embedding model, which can push the bigger model off the graphics card.
    if _key(stop) not in _found_texts:
        prepare_guides([(stop["latitude"], stop["longitude"])])
        _found_texts[_key(stop)] = _from_wikivoyage(stop)[0] or _from_wikipedia(stop)
    return _found_texts[_key(stop)]


# ---------- Step 3: ask the model ----------

INSTRUCTIONS = (
    "You write short descriptions for a road trip website. Use only facts "
    "stated in the source text you are given. Do not add anything you know "
    "or guess, such as numbers, dates, names, facilities, scenery or who a "
    "place suits. If the text doesn't mention something, leave it out and "
    "don't say that it's missing. Repeat numbers exactly as written. If the "
    "text is unsure (possibly, claims to be, is said to be), be just as unsure. "
    "Stay close to the wording of the text, so that no detail changes, such as "
    "where something is or whether it has moved. Each sentence should have one "
    "main idea and read smoothly aloud."
)


def _ask_model(stop, text, how_many, rejected=None):
    question = (
        f"Place: {stop['name']}\n\nSource text:\n\"\"\"\n{text}\n\"\"\"\n\n"
        f"Describe this place for a traveller in {how_many} short, friendly "
        f"{'sentence' if how_many == '1' else 'sentences'} in plain words. "
        "Answer with the description only."
    )
    if rejected:
        question += (f"\n\nYour earlier answer was: {rejected['answer']}\n"
                     f"Problems: {'; '.join(rejected['problems'])}.\n"
                     "Write it again without these problems, using the words of the text.")
    try:
        response = requests.post(f"{OLLAMA_URL}/api/chat", timeout=300, json={
            "model": WRITING_MODEL, "think": False, "stream": False,
            "keep_alive": "5m", "options": MODEL_OPTIONS,
            "messages": [{"role": "system", "content": INSTRUCTIONS},
                         {"role": "user", "content": question}],
        })
    except requests.RequestException as error:
        raise GuideError("Ollama didn't answer. Check that it is running.") from error
    if response.status_code == 404:
        raise GuideError(f"The writing model is missing. Run: ollama pull {WRITING_MODEL}")
    if not response.ok:
        raise GuideError(f"Ollama said: {response.text.strip()}")
    return re.sub(r"\s+", " ", response.json()["message"]["content"]).strip()


# ---------- Step 4: check the answer ----------

NUMBER_WORDS = {word: str(number) for number, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
NUMBER_WORDS.update(thirty="30", forty="40", fifty="50", sixty="60", seventy="70",
                    eighty="80", ninety="90", hundred="100", thousand="1000",
                    million="1000000", dozen="12")
del NUMBER_WORDS["one"]  # "one of the best" isn't a number to check

UNITS = {"m": "m", "metre": "m", "metres": "m", "meter": "m", "meters": "m",
         "km": "km", "kilometre": "km", "kilometres": "km", "kilometer": "km",
         "kilometers": "km", "ft": "ft", "feet": "ft", "foot": "ft",
         "mi": "mi", "mile": "mi", "miles": "mi", "ha": "ha", "hectare": "ha",
         "hectares": "ha", "acre": "acre", "acres": "acre", "tonne": "t",
         "tonnes": "t", "year": "year", "years": "year"}

# Words that make a claim a traveller might rely on. If the model uses one,
# the text must use it too.
CLAIM_WORDS = set(
    "free parking cafe restaurant toilets playground picnic picnics barbecue shop "
    "souvenir guided tour tours daily weekend weekends open closed booking family "
    "families kids children dogs wheelchair accessible indoor indoors outdoor "
    "outdoors swimming hiking walking camping fishing cycling "
    "oldest largest biggest tallest longest highest smallest first only best most "
    "famous popular rare unique ancient historic century centuries nearby "
    "january february march april may june july august september october november "
    "december monday tuesday wednesday thursday friday saturday sunday "
    "spring summer autumn winter "
    # Opinions count too: "a great spot for families" is a claim.
    "great perfect ideal amazing stunning beautiful lovely wonderful charming scenic "
    "fascinating spectacular breathtaking impressive peaceful quiet exciting fun "
    "delightful picturesque".split()) - {"may", "march"}

# If the text starts by saying one of these, leaving it out would mislead.
KEEP_WORDS = ("miniature", "replica", "closed", "demolished", "abandoned")

# "oldest", "largest", "most well-known": claims that can be too strong...
SUPERLATIVE = re.compile(r"\b(\w{3,}est|first|only|most)\b", re.I)
# ...when the text itself isn't sure.
UNSURE = re.compile(r"\b(possibly|perhaps|probably|may|might|claim(s|ed|ing)?|reportedly|"
                    r"allegedly|considered|believed|thought|suggested|said to)\b", re.I)

# Capitals at the start of a sentence don't have to be a name.
STARTERS = set(
    "a an the this that these those it its it's you you'll you'd your here there "
    "visit visitors explore discover see step stop enjoy come take find learn head "
    "built once now today located set situated and but with at in on from for as "
    "while although though inside outside while during after before if when where "
    "whether look don't be get travel travellers travelers experience wander "
    "stroll walk originally known named also they their its he she we as".split())


def _sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[\"'“‘]?[A-Z0-9])", text.strip()) if s]


def _tokens(text):
    """Words in the order they come, with 'Sydney's' as 'Sydney'."""
    text = text.replace("’", "'")
    return [re.sub(r"'s?$", "", w) for w in re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)*'?", text)]


def _numbers(text):
    """Every number in a text, with its unit if it has one: {('15', 'm')}."""
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text.lower())  # 2,000 -> 2000
    found = set()
    # A minus sign counts, but not the dash in a range such as 10-40.
    for number, unit in re.findall(r"((?:(?<![\w°])-)?\d+(?:\.\d+)?)(?:[\s-]*([a-z]+))?", text):
        found.add((number, UNITS.get(unit, "")))
    for word, unit in re.findall(r"\b([a-z]+)(?:[\s-]+([a-z]+))?", text):
        if word in NUMBER_WORDS:
            found.add((NUMBER_WORDS[word], UNITS.get(unit, "")))
    # The pattern above skips every second word, so look at each word too.
    for word in re.findall(r"[a-z]+", text):
        if word in NUMBER_WORDS and not any(n == NUMBER_WORDS[word] for n, _ in found):
            found.add((NUMBER_WORDS[word], ""))
    return found


def find_problems(answer, text, stop_name, how_many="2 or 3"):
    """Compare an answer with its source text. Returns a list of problems,
    empty if nothing suspicious was found."""
    if not answer:
        return ["the answer was empty"]
    problems = []

    source_numbers = _numbers(text + " " + stop_name)
    plain_numbers = {number for number, _ in source_numbers}
    for number, unit in sorted(_numbers(answer)):
        if number not in plain_numbers:
            problems.append(f"the number {number} is not in the text")
        elif unit and (number, unit) not in source_numbers:
            problems.append(f"{number} {unit} is not in the text")

    source_words = {w.lower() for w in _tokens(text + " " + stop_name)}
    for sentence in _sentences(answer):
        for position, word in enumerate(_tokens(sentence)):
            lower = word.lower()
            if lower in source_words:
                continue
            is_name = word[0].isupper() and not (position == 0 and lower in STARTERS)
            if is_name and lower != "i":
                problems.append(f'the name "{word}" is not in the text')
            # "historically" in the text is enough for "historic" in the answer.
            elif lower in CLAIM_WORDS and not (
                    {lower + end for end in ("s", "al", "ally", "ly")} & source_words
                    or lower.removesuffix("s") in source_words):
                problems.append(f'the text doesn\'t say "{word}"')

    opening = " ".join(_sentences(text)[:2]).lower()
    for word in KEEP_WORDS:
        if re.search(rf"\b{word}\b", opening) and word not in answer.lower():
            problems.append(f'it must use the word "{word}"')

    if not UNSURE.search(answer):
        for sentence in _sentences(text):
            unsure = UNSURE.search(sentence)
            strong = ({w.lower() for w in SUPERLATIVE.findall(sentence)}
                      & {w.lower() for w in SUPERLATIVE.findall(answer)})
            if unsure and strong:
                problems.append(f'the text only says "{unsure[0]}" about "{sorted(strong)[0]}"')

    count = len(_sentences(answer))
    if count > 3 or (count < 2 and how_many == "2 or 3"):
        problems.append(f"it has {count} sentences instead of {how_many}")
    if len(answer.split()) > MAX_ANSWER_WORDS:
        problems.append("it is too long")
    if not re.search(r"[.!?][\"'”’]?$", answer):
        problems.append("it stops in the middle of a sentence")
    return list(dict.fromkeys(problems))


def find_clumsy_sentences(answer):
    """Problems with the writing, not the facts. Worth asking again for, but
    not worth throwing a correct answer away."""
    longest = max((len(s.split()) for s in _sentences(answer)), default=0)
    if longest > MAX_SENTENCE_WORDS:
        return [f"a sentence has {longest} words, use shorter sentences"]
    return []


def _quote(text):
    """The start of the source text, in quotation marks."""
    quote = _shorten(text, MAX_QUOTE_WORDS)
    words = quote.split()
    if len(words) > MAX_QUOTE_WORDS:
        quote = " ".join(words[:MAX_QUOTE_WORDS]) + "..."
    return f"“{quote}”"


# ---------- Putting it together ----------

def _key(stop):
    return f"{stop['name']}|{stop['latitude']:.4f},{stop['longitude']:.4f}"


def saved_description(stop):
    """The finished description of a stop if it's saved, otherwise None."""
    saved = _load(SAVED_FILE).get(_key(stop))
    if (saved and saved["model"] == WRITING_MODEL and saved["version"] == WRITING_VERSION
            and time.time() - saved["saved_at"] < KEEP_DAYS * 24 * 3600):
        return saved["result"]
    return None


def _save_description(stop, result):
    descriptions = _load(SAVED_FILE)
    descriptions[_key(stop)] = {"saved_at": time.time(), "model": WRITING_MODEL,
                                "version": WRITING_VERSION, "result": result}
    _save(SAVED_FILE, descriptions)


def describe_stop(stop):
    """Describe one stop (a dict from stops.py, with at least name, latitude
    and longitude). Returns a dict:

      description: the text to show
      source, url, licence: where it came from (None if nothing was found)
      made_by: "model", "quote" (the model's answers failed the checks) or None
      source_text: the text it is based on (None if nothing was found)
      problems: what was wrong with each rejected answer
    """
    saved = saved_description(stop)
    if saved:
        return saved

    source, guides_ready = _from_wikivoyage(stop)
    source = source or _from_wikipedia(stop)
    if source is None:
        result = {"description": NOT_FOUND, "source": None, "url": None, "licence": None,
                  "made_by": None, "source_text": None, "problems": []}
        if guides_ready:
            _save_description(stop, result)
        return result

    text = source["text"]
    for mistake, correction in KNOWN_MISTAKES.items():
        text = text.replace(mistake, correction)
    words = len(text.split())
    how_many = ("1" if words < TINY_SOURCE_WORDS
                else "1 or 2" if words < THIN_SOURCE_WORDS else "2 or 3")
    description, made_by, rejected = _quote(text), "quote", []
    for _ in range(2):  # one try, and one more if the checks find a problem
        answer = _ask_model(stop, text, how_many, rejected[-1] if rejected else None)
        problems = find_problems(answer, text, stop["name"], how_many)
        clumsy = find_clumsy_sentences(answer)
        if not problems:  # the facts are fine, so this one can be used
            description, made_by = answer, "model"
            if not clumsy:
                break
        rejected.append({"answer": answer, "problems": problems + clumsy})

    result = {"description": description, "source": source["source"], "url": source["url"],
              "licence": LICENCE, "made_by": made_by, "source_text": text,
              "problems": rejected}
    if guides_ready:  # otherwise a Wikivoyage text may still turn up
        _save_description(stop, result)
    return result


def describe_stops(stops):
    """Describe every stop of a trip. Gives back (position in the list, result)
    pairs, each as soon as it's ready: saved ones first, then the new ones."""
    waiting = []
    for position, stop in enumerate(stops):
        saved = saved_description(stop)
        if saved:
            yield position, saved
        else:
            waiting.append((position, stop))
    for position, stop in waiting:
        # Only the guides around this stop, so a new route doesn't have to
        # wait until the guides for the whole drive are ready.
        prepare_guides([(stop["latitude"], stop["longitude"])])
        yield position, describe_stop(stop)


if __name__ == "__main__":
    try:
        start = ask_for_place("Start")
        end = ask_for_place("Destination") if start else None
        if not (start and end):
            raise SystemExit(1)
        route = get_route(start["latitude"], start["longitude"], end["latitude"], end["longitude"])
        if route is None:
            print("Sorry, there is no driving route between those places.")
            raise SystemExit(1)
        stops = find_stops(route["points"])["best"]
        started = time.perf_counter()
        for position, result in describe_stops(stops):
            stop = stops[position]
            print(f"\n=== {stop['name']} ({time.perf_counter() - started:.1f} s)")
            print(result["description"])
            if result["source"]:
                print(f"Source: {result['source']} ({result['licence']}) {result['url']}")
                print(f"Based on: {result['source_text']}")
            started = time.perf_counter()
    except (RouteServiceError, ServiceBusyError, GuideError) as error:
        print(error)
        raise SystemExit(1)
    except requests.RequestException as error:
        print(f"Could not reach an online service ({error}). Please try again later.")
        raise SystemExit(1)
