"""Find travel guide text for places along a route: the "find" half of RAG.

RAG (retrieval-augmented generation) means: first find trustworthy text, then
let an AI model write its answer from that text. This file does the finding.

prepare_guides(points) gets the guides for a route ready:
1. Find English Wikivoyage pages about places near the route.
2. Split each page into chunks: one per listing (a museum, a cafe...) or a
   few paragraphs of one section.
3. Turn each chunk into an embedding: a list of numbers that stands for its
   meaning. A small model does this on this PC, through Ollama.
4. Save it all in the guides_data folder.

search_guides(question) turns the question into numbers in the same way, and
returns the chunks whose numbers are most alike.

Wikivoyage text is available under CC BY-SA 4.0, so anything that shows it
must link to the page and name the licence.
Usage rules we follow: https://www.mediawiki.org/wiki/API:Etiquette
"""

import json
import re
import time
from pathlib import Path
from urllib.parse import quote

import mwparserfromhell
import numpy as np
import requests

from closures import closed_sentence
from route import RouteServiceError, ask_for_place, get_route
from stops import ServiceBusyError, _distance_km, _words, say

WIKIVOYAGE_API = "https://en.wikivoyage.org/w/api.php"
WIKIVOYAGE_PAGE = "https://en.wikivoyage.org/wiki/"

# Names the app but nobody in person. The other files use a User-Agent with the
# project's GitHub page. Wikimedia would like a contact like that, and allows
# fewer requests without one (about 10 a minute), so we go slowly: one request
# at a time, at least 6 seconds apart.
USER_AGENT = f"AustralianRoadTripPlanner/0.1 python-requests/{requests.__version__}"
SECONDS_BETWEEN_REQUESTS = 6
MAX_TRIES = 4
PAGES_PER_REQUEST = 50

# We search in circles along the road. Circles of 25 km placed every 38 km
# overlap enough to cover everything within 15 km of the road.
CIRCLE_KM = 25
CIRCLE_EVERY_KM = 38
MAX_KM_FROM_ROAD = 15

# Not "localhost": on Windows that can waste 2 seconds on every request.
OLLAMA_URL = "http://127.0.0.1:11434"
EMBEDDING_MODEL = "embeddinggemma:300m"
EMBEDDING_BATCH = 32

DATA_FOLDER = Path(__file__).parent / "guides_data"
KEEP_DAYS = 30        # after this, fetch a page again in case it has changed
CHUNK_VERSION = 1     # raise this after changing how pages are split
MAX_CHUNK_WORDS = 150
MIN_CHUNK_WORDS = 5
NEAR_KM = 15          # what search_guides counts as "near"
SAME_PLACE_KM = 2     # a listing this close with the same name is the same place

# Wikivoyage's listing templates, and what we call each kind.
LISTING_KINDS = {
    "see": "Sight", "do": "Activity", "buy": "Shop", "eat": "Place to eat",
    "drink": "Place to drink", "sleep": "Place to stay", "event": "Event",
    "go": "Transport", "listing": "Listing",
}
# In these sections, a plain bullet point is usually one place too.
PLACE_SECTIONS = {"see", "do", "buy", "eat", "drink", "sleep"}
SKIP_SECTIONS = {"go next"}  # only links to other pages


class GuideError(Exception):
    """Ollama or the embedding model isn't ready."""


# ---------- Step 1: get pages from Wikivoyage ----------

_last_request_time = 0.0


def ask_wiki(params, api=WIKIVOYAGE_API):
    """Send one polite request to Wikivoyage, or to its sister sites Wikipedia
    and Wikidata. If the server is busy, wait and try again."""
    global _last_request_time
    site = api.split("/")[2]
    problem = ""
    for attempt in range(MAX_TRIES):
        wait = SECONDS_BETWEEN_REQUESTS - (time.monotonic() - _last_request_time)
        if wait > 0:
            time.sleep(wait)

        retry_after = ""
        try:
            response = requests.get(
                api, headers={"User-Agent": USER_AGENT}, timeout=60,
                params={"action": "query", "format": "json", "formatversion": 2, **params})
        except (requests.ConnectionError, requests.Timeout) as error:
            problem = type(error).__name__
        else:
            retry_after = response.headers.get("Retry-After", "")
            if response.status_code in (429, 502, 503, 504):
                problem = f"HTTP {response.status_code}"
            else:
                response.raise_for_status()
                data = response.json()
                # "Too busy" can also come inside a normal reply.
                error = data.get("error")
                if not error:
                    return data
                problem = error.get("info", "unknown error")
                if "busy" not in error.get("code", "") and "limit" not in error.get("code", ""):
                    raise ServiceBusyError(f"{site} refused the request: {problem}")
        finally:
            _last_request_time = time.monotonic()

        if attempt < MAX_TRIES - 1:
            delay = int(retry_after) if retry_after.isdigit() else 10 * 2 ** attempt
            say(f"  {site} is busy ({problem}). Waiting {delay} s...")
            time.sleep(delay)
    raise ServiceBusyError(f"{site} is busy or down ({problem}).")


def _ask_for_pages(params):
    """Like ask_wiki, but collects answers that come in several parts.
    Returns {title: page}."""
    pages, more = {}, {}
    while True:
        data = ask_wiki({**params, **more})
        for page in data.get("query", {}).get("pages", []):
            pages.setdefault(page["title"], {}).update(page)
        if "continue" not in data:
            return pages
        more = data["continue"]


def _is_fresh(saved):
    return time.time() - saved["saved_at"] < KEEP_DAYS * 24 * 3600


def _circle_centres(points):
    """Points along the route, CIRCLE_EVERY_KM apart, plus the destination."""
    centres, since_last = [points[0]], 0.0
    for a, b in zip(points, points[1:]):
        since_last += _distance_km(*a, *b)
        if since_last >= CIRCLE_EVERY_KM:
            centres.append(b)
            since_last = 0.0
    return centres + [points[-1]]


def _find_pages(points):
    """Wikivoyage pages within MAX_KM_FROM_ROAD of the route:
    {title: (latitude, longitude)}."""
    file = DATA_FOLDER / "searches.json"
    searches = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    keys = list(dict.fromkeys(f"{lat:.2f},{lon:.2f}" for lat, lon in _circle_centres(points)))
    missing = [k for k in keys if k not in searches or not _is_fresh(searches[k])]
    say(f"Wikivoyage searches: {len(keys) - len(missing)} saved, {len(missing)} to do.")
    for number, key in enumerate(missing, 1):
        say(f"  Search {number} of {len(missing)}...")
        pages = _ask_for_pages({
            "generator": "search", "gsrsearch": f"nearcoord:{CIRCLE_KM}km,{key}",
            "gsrnamespace": 0, "gsrlimit": 50, "prop": "coordinates", "colimit": "max",
        })
        searches[key] = {
            "saved_at": time.time(),
            "pages": {title: [page["coordinates"][0]["lat"], page["coordinates"][0]["lon"]]
                      for title, page in pages.items() if page.get("coordinates")},
        }
        file.write_text(json.dumps(searches, indent=1, ensure_ascii=False), encoding="utf-8")

    found = {}
    for key in keys:
        found.update(searches[key]["pages"])
    titles = list(found)
    if not titles:
        return {}
    distances = _km_to_nearest(np.array([found[t] for t in titles]), points)
    return {t: found[t] for t, km in zip(titles, distances) if km <= MAX_KM_FROM_ROAD}


# ---------- Step 2: split a page into chunks ----------

def _name(template):
    return str(template.name).strip().lower()


def _value(template, *names):
    """The first of these template fields that is filled in, as plain text."""
    for name in names:
        if template.has(name, ignore_empty=True):
            text = _plain(str(template.get(name).value))
            if text:
                return text
    return ""


def _template_text(template):
    """What a small template shows on the page, or "" if it's only decoration."""
    name = _name(template)
    values = [_plain(str(p.value)) for p in template.params if not p.showkey]
    if name == "marker":
        return _value(template, "name")
    if not values:
        return ""
    if name == "aud":
        return "$" + values[0]
    if name == "time":
        return "-".join(values[:2])
    if name == "km":
        return values[0] + " km"
    if name == "c":
        return values[0] + "°C"
    if name in ("infobox", "cautionbox", "warningbox"):
        return ": ".join(values[:2])
    if name in ("aur", "iata", "quote"):
        return values[0]
    return ""


def _plain(wikitext):
    """Wikitext -> plain text."""
    code = mwparserfromhell.parse(wikitext)
    for link in code.filter_wikilinks(recursive=False):
        if re.match(r"\s*(file|image|category):", str(link.title), re.I):
            code.remove(link)  # pictures and page categories
    for tag in code.filter_tags(recursive=False):
        if str(tag.tag).lower() in ("ref", "gallery", "table"):
            code.remove(tag)
    for template in code.filter_templates(recursive=False):
        try:
            code.replace(template, _template_text(template))
        except ValueError:
            pass  # it was inside something already removed
    text = code.strip_code(normalize=True, collapse=False).replace("\xa0", " ")
    return re.sub(r"[ \t]+", " ", text).strip()


def _number(text):
    try:
        return float(text)
    except ValueError:
        return None


def _listing_chunk(template, extra):
    """One listing (a museum, a cafe...) as a chunk. `extra` is any text that
    follows the listing on the same line."""
    name = _value(template, "name")
    if not name:
        return None
    kind = LISTING_KINDS[_name(template)]
    other_name = _value(template, "alt")
    parts = [f"{kind}: {name}" + (f" ({other_name})" if other_name else "") + "."]
    parts += [_value(template, "content", "description"), extra]
    for label, field in [("Address", "address"), ("Directions", "directions"),
                         ("Hours", "hours"), ("Price", "price")]:
        value = _value(template, field)
        if value:
            parts.append(f"{label}: {value}.")
    lat = _number(_value(template, "lat"))
    lon = _number(_value(template, "long", "lon"))
    if lat is None or lon is None:
        lat = lon = None
    text = re.sub(r"\s+", " ", " ".join(p for p in parts if p))
    return {"name": name, "text": text, "latitude": lat, "longitude": lon}


def _section_chunks(wikitext, is_place_section):
    """Split one section's wikitext into listings and groups of paragraphs."""
    code = mwparserfromhell.parse(wikitext)
    for template in code.filter_templates(recursive=False):
        if _name(template) == "embassy":  # long lists, no use on a day trip
            code.remove(template)
    # Swap each listing for a marker like <<3>>, so that what's left can be
    # read line by line (a listing often covers many lines).
    listings = []
    for template in code.filter_templates(recursive=False):
        if _name(template) in LISTING_KINDS:
            code.replace(template, f"<<{len(listings)}>>")
            listings.append(template)

    chunks, paragraphs = [], []

    def plain_chunk(text):
        if len(text.split()) >= MIN_CHUNK_WORDS:
            chunks.append({"name": "", "text": text, "latitude": None, "longitude": None})

    def finish_paragraphs():
        """Join waiting paragraphs into chunks of up to MAX_CHUNK_WORDS."""
        group = []
        for paragraph in paragraphs:
            if group and len(" ".join(group + [paragraph]).split()) > MAX_CHUNK_WORDS:
                plain_chunk(" ".join(group))
                group = []
            group.append(paragraph)
        plain_chunk(" ".join(group))
        paragraphs.clear()

    for line in _plain_lines(str(code)):
        is_bullet = line.startswith("*")
        # "text <<0>> more text <<1>> ..." -> [text, "0", more text, "1", ...]
        before, *rest = re.split(r"<<(\d+)>>", line)
        before = before.strip("*#:; ")
        if rest:
            if len(before.split()) >= MIN_CHUNK_WORDS:
                paragraphs.append(before)
            for number, after in zip(rest[::2], rest[1::2]):
                chunk = _listing_chunk(listings[int(number)], after.strip(" .,;"))
                if chunk:
                    chunks.append(chunk)
        elif is_bullet and is_place_section:
            plain_chunk(before)
        else:
            paragraphs += _split_long(before)
    finish_paragraphs()
    return chunks


def _plain_lines(wikitext):
    """Plain text, line by line, keeping the * in front of bullet points."""
    # Hide the list marks from the parser, which would remove them.
    marked = re.sub(r"^([*#:;]+)", lambda m: "@@" + ("*" if "*" in m[1] else "") + " ",
                    wikitext, flags=re.M)
    lines = (line.strip().replace("@@", "", 1) for line in _plain(marked).split("\n"))
    return [line for line in lines if line.strip("* ")]


def _split_long(paragraph):
    """Split a very long paragraph between sentences."""
    pieces, current = [], []
    for sentence in re.split(r"(?<=[.!?]) +", paragraph):
        if current and len(" ".join(current + [sentence]).split()) > MAX_CHUNK_WORDS:
            pieces.append(" ".join(current))
            current = []
        current.append(sentence)
    return pieces + [" ".join(current)] if any(current) else pieces


def split_page(title, wikitext):
    """Split a page into chunks. Each one has the page title, section, link,
    text and, if it's a listing with a location, its latitude and longitude."""
    wikitext = re.sub(r"<!--.*?-->", "", wikitext, flags=re.S)
    page_url = WIKIVOYAGE_PAGE + quote(title.replace(" ", "_"), safe="/,()'")
    # Cut at every heading: [introduction, "==", "See", text, "===", ...]
    pieces = re.split(r"^(={2,6})[ \t]*(.+?)[ \t]*\1[ \t]*$", wikitext, flags=re.M)
    sections = [([], pieces[0])]
    path = []
    for marks, heading, text in zip(pieces[1::3], pieces[2::3], pieces[3::3]):
        path = [p for p in path if p[0] < len(marks)] + [(len(marks), _plain(heading))]
        sections.append(([name for _, name in path], text))

    chunks, times_seen = [], {}
    for headings, text in sections:
        url = page_url
        if headings:
            # A heading used twice on a page gets _2, _3... in its link.
            anchor = headings[-1].replace(" ", "_")
            count = times_seen[anchor.lower()] = times_seen.get(anchor.lower(), 0) + 1
            url += "#" + quote(anchor + (f"_{count}" if count > 1 else ""), safe="/,()'")
        top = headings[0].lower() if headings else ""
        if top in SKIP_SECTIONS:
            continue
        for chunk in _section_chunks(text, top in PLACE_SECTIONS):
            chunks.append({"title": title, "section": " > ".join(headings) or "Introduction",
                           "url": url, **chunk})
    return chunks


# ---------- Step 3: embeddings ----------

def _embed(texts, keep_alive="1m"):
    """Turn texts into embeddings: one row of numbers per text."""
    try:
        response = requests.post(f"{OLLAMA_URL}/api/embed", timeout=300, json={
            "model": EMBEDDING_MODEL, "input": texts, "keep_alive": keep_alive})
    except requests.RequestException as error:
        raise GuideError("Can't reach Ollama. Check that it is running.") from error
    if response.status_code == 404:
        raise GuideError(f"The embedding model is missing. Run: ollama pull {EMBEDDING_MODEL}")
    if not response.ok:
        raise GuideError(f"Ollama said: {response.text.strip()}")
    return np.array(response.json()["embeddings"], dtype=np.float32)


# EmbeddingGemma was trained with these exact wordings for texts and questions.
def _document_prompt(chunk):
    return f"title: {chunk['title']}, {chunk['section']} | text: {chunk['text']}"


def _question_prompt(question):
    return f"task: search result | query: {question}"


# ---------- Step 4: save and load ----------
# Each page has two files: Goulburn.json (the chunks, readable) and
# Goulburn.npy (their embeddings: row 1 belongs to chunk 1, and so on).

def _page_file(title):
    return DATA_FOLDER / "pages" / (quote(title, safe=" (),'") + ".json")


def _load_page(file):
    """A saved page, or None if it's missing or was made with other settings."""
    if not file.exists():
        return None
    page = json.loads(file.read_text(encoding="utf-8"))
    if page["model"] != EMBEDDING_MODEL or page["chunk_version"] != CHUNK_VERSION:
        return None
    return page


def _save_page(title, location, chunks, embeddings):
    file = _page_file(title)
    # The .json goes last: if we're interrupted, the page counts as not saved.
    file.unlink(missing_ok=True)
    np.save(file.with_suffix(".npy"), embeddings)
    file.write_text(json.dumps({
        "title": title,
        "latitude": location[0], "longitude": location[1],
        "licence": "CC BY-SA 4.0, Wikivoyage contributors",
        "saved_at": time.time(),
        "model": EMBEDDING_MODEL, "chunk_version": CHUNK_VERSION,
        "chunks": chunks,
    }, indent=1, ensure_ascii=False), encoding="utf-8")


def prepare_guides(points):
    """Get the guides for a route (a list of (lat, lon) points) ready to
    search. Only does the work that isn't saved yet. Returns the page titles."""
    (DATA_FOLDER / "pages").mkdir(parents=True, exist_ok=True)
    pages = _find_pages(points)
    missing = []
    for title in sorted(pages):
        saved = _load_page(_page_file(title))
        if saved is None or not _is_fresh(saved):
            missing.append(title)
    say(f"Wikivoyage pages near the route: {len(pages)} "
        f"({len(pages) - len(missing)} saved, {len(missing)} to fetch).")

    for i in range(0, len(missing), PAGES_PER_REQUEST):
        batch = missing[i:i + PAGES_PER_REQUEST]
        fetched = _ask_for_pages({"titles": "|".join(batch), "prop": "revisions",
                                  "rvprop": "content", "rvslots": "main"})
        for number, title in enumerate(batch, i + 1):
            revisions = fetched.get(title, {}).get("revisions")
            if not revisions:  # the page was deleted or renamed since the search
                continue
            chunks = split_page(title, revisions[0]["slots"]["main"]["content"])
            if not chunks:
                continue
            say(f"  {number} of {len(missing)}: {title}, {len(chunks)} chunks")
            prompts = [_document_prompt(c) for c in chunks]
            rows = [_embed(prompts[j:j + EMBEDDING_BATCH])
                    for j in range(0, len(prompts), EMBEDDING_BATCH)]
            _save_page(title, pages[title], chunks, np.concatenate(rows))
    return sorted(pages)


def closed_in_guides(places):
    """Which of these places (dicts from stops.py) the saved guides say are closed
    for good or not open to visitors: {name: the sentence}. Only looks at guides
    that are saved already, and doesn't need Ollama."""
    closed = {}
    wanted = [(place, _words(place["name"])) for place in places]
    for file in (DATA_FOLDER / "pages").glob("*.json"):
        page = _load_page(file)
        for chunk in page["chunks"] if page else []:
            if chunk["latitude"] is None:
                continue
            words = _words(chunk["name"])
            for place, place_words in wanted:
                if (words == place_words
                        and _distance_km(place["latitude"], place["longitude"],
                                         chunk["latitude"], chunk["longitude"]) <= SAME_PLACE_KM):
                    sentence = closed_sentence(chunk["text"], chunk["name"], place["kind"])
                    if sentence:
                        closed[place["name"]] = f"Wikivoyage: {sentence}"
    return closed


# ---------- Step 5: search ----------

def _km_to_nearest(places, points):
    """For each place, the distance (km) to the nearest of the points."""
    places, points = np.radians(places), np.radians(np.array(points, dtype=float))
    lat1, lon1 = places[:, :1], places[:, 1:]
    lat2, lon2 = points[:, 0], points[:, 1]
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return (2 * 6371 * np.arcsin(np.sqrt(a))).min(axis=1)


def search_guides(question, near=None, limit=3):
    """The saved chunks that best match a question, best first.

    near: only look within NEAR_KM of here. Either one (lat, lon) point, or a
          list of them, such as a route's points. Without it, every saved
          page is searched, including pages saved for other trips.

    Returns a list of dicts: title, section, url, name, text, latitude and
    longitude (None if the chunk has no location of its own), page_latitude,
    page_longitude and score.
    A score near 1 means very alike. There are always results if anything is
    saved nearby, even when nothing really answers the question.
    """
    chunks, embeddings, places = [], [], []
    for file in sorted((DATA_FOLDER / "pages").glob("*.json")):
        page = _load_page(file)
        if page is None:
            continue
        chunks += [{**c, "page_latitude": page["latitude"], "page_longitude": page["longitude"]}
                   for c in page["chunks"]]
        embeddings.append(np.load(file.with_suffix(".npy")))
        # A chunk without its own location counts as being where its page is.
        places += [(page["latitude"], page["longitude"]) if c["latitude"] is None
                   else (c["latitude"], c["longitude"]) for c in page["chunks"]]
    if not chunks:
        return []

    # The embeddings all have length 1, so multiplying two of them and adding
    # up gives how alike they are (called cosine similarity).
    scores = np.concatenate(embeddings) @ _embed([_question_prompt(question)])[0]
    if near is not None:
        points = [near] if np.ndim(near) == 1 else near
        scores[_km_to_nearest(np.array(places), points) > NEAR_KM] = -np.inf
    best = np.argsort(-scores)[:limit]
    return [{**chunks[i], "score": round(float(scores[i]), 3)}
            for i in best if np.isfinite(scores[i])]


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
        prepare_guides(route["points"])
        while True:
            question = input("\nQuestion (or just Enter to stop): ").strip()
            if not question:
                break
            for number, result in enumerate(search_guides(question, near=route["points"]), 1):
                print(f"\n{number}. {result['title']}, {result['section']}  (score {result['score']})")
                print(f"   {result['text']}")
                print(f"   {result['url']}")
    except EOFError:
        pass
    except (RouteServiceError, ServiceBusyError, GuideError) as error:
        print(error)
        raise SystemExit(1)
    except requests.RequestException as error:
        print(f"Could not reach an online service ({error}). Please try again later.")
        raise SystemExit(1)
