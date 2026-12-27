"""Find tourist spots along a driving route.

1. OpenStreetMap (through the Overpass API) gives the candidate places.
2. Wikipedia gives page views (popularity) and a short description. Places
   without a Wikipedia link are looked up by name, and a page is only
   accepted if its coordinates are close to the place.
3. Places that are closed for good or not open to visitors are left out. The
   rules for that are in closures.py.

Usage rules we follow:
- Overpass: https://dev.overpass-api.de/overpass-doc/en/preface/commons.html
- Wikimedia: https://www.mediawiki.org/wiki/API:Etiquette
"""

import hashlib
import json
import math
import re
import time
from contextvars import ContextVar
from pathlib import Path

import requests

from closures import closed_in_wikidata, closed_in_wikipedia
from geocode import USER_AGENT
from route import RouteServiceError, ask_for_place, get_route

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"

OVERPASS_CACHE = Path(__file__).parent / "overpass_cache.json"
WIKI_CACHE = Path(__file__).parent / "wiki_cache.json"

SEARCH_RADIUS_KM = 10        # look about 10 km either side of the road...
SHORT_TRIP_RADIUS_SHARE = 1 / 4  # ...or a quarter of the drive, if that's less
SIMPLIFY_TOLERANCE_KM = 0.5  # simplified route stays within 0.5 km of the real one
NUMBER_OF_STOPS = 8          # sections of the drive, and stops in the best plan
SHORTLIST_PER_SECTION = 3    # options per section for the AI agents later
SKIP_NEAR_ENDS_KM = 10       # don't suggest places this close to the start or end...
START_PROGRESS_SHARE = 0.08  # a stop must also bring you this share of the way closer...
START_PROGRESS_MAX_KM = 30   # ...to the destination, but never more than this
SHORT_TRIP_KM = 60           # ...but on trips shorter than this,
SHORT_TRIP_SKIP_SHARE = 1 / 6  # skip only this share of the trip at each end
# How many Wikipedia page views in 30 days make a stop worth a detour. Museums
# and parks are made for visitors, so they need fewer than an old building.
GOOD_VIEWS = {3: 30, 2: 60, 1: 200}  # promise (see _type_info) -> views
# "Attractions" that are mostly something to drive past count as promise 1.
PASS_BY_WORDS = {"bridge", "viaduct", "dam", "building", "station", "cemetery"}
DETOUR_HALF_KM = 5           # a place this far off the road counts half as much
NAME_LOOKUPS_PER_SECTION = 3  # unlinked places per section to look up by name
NAME_MATCH_MAX_KM = 2        # a found page must be this close to the place...
PARK_MATCH_MAX_KM = 25       # ...or this close for national parks (they're big)
CLOSED_VERSION = 1           # raise this after changing the rules in closures.py
BATCH_SIZE = 50              # Wikipedia and Wikidata accept 50 pages per request

SECONDS_BETWEEN_REQUESTS = 1.0  # one request at a time, at most one per second
MAX_RETRIES = 4                 # when a server is busy, wait and try again
BUSY_STATUS_CODES = (429, 502, 503, 504)

# OpenStreetMap tags we ask for. Historic sites, parks and gardens only count
# as "notable" when they link to Wikipedia or Wikidata.
PLACE_FILTERS = [
    '["tourism"~"^(attraction|museum|gallery|viewpoint|zoo|theme_park)$"]',
    '["natural"="beach"]',
    '["historic"]["wikidata"]',
    '["historic"]["wikipedia"]',
    '["leisure"~"^(park|garden)$"]["wikidata"]',
]
PARK_FILTERS = [
    '["boundary"="national_park"]',
    '["boundary"="protected_area"]["protect_class"="2"]',  # 2 = national park
]

# Tag key starts that mean a place no longer works as an attraction.
CLOSED_PREFIXES = ("disused:", "abandoned:", "removed:", "demolished:", "was:", "razed:")

# Historic site types you visit outside.
OUTDOOR_HISTORIC = {
    "monument", "memorial", "ruins", "archaeological_site", "battlefield", "fort",
    "milestone", "boundary_stone", "cannon", "tomb", "wayside_cross", "wayside_shrine",
}

# Small words to ignore when comparing a place's name with a page title.
STOP_WORDS = {"the", "of", "and", "a", "at", "in", "on", "nsw", "act"}


class ServiceBusyError(Exception):
    """A server stayed busy or unreachable after several tries."""


def _print_now(message):
    print(message, flush=True)


# Where progress messages go: the terminal, unless someone sets another
# function (the webpage shows them in its progress box). A ContextVar keeps
# this setting separate for each visitor's run.
progress_reporter = ContextVar("progress_reporter", default=_print_now)


def say(message):
    """Report progress."""
    progress_reporter.get()(message)


# ---------- Small helpers ----------

def _distance_km(lat1, lon1, lat2, lon2):
    """Straight-line distance between two points on Earth (haversine formula)."""
    r = 6371  # Earth's radius in km
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _flat(lat, lon, lat0):
    """Lat/lon -> flat x/y kilometres. Accurate enough over a few hundred km."""
    return lon * 111.32 * math.cos(lat0), lat * 110.57


def _gap_km(p, a, b):
    """Distance (km) from flat point p to the straight segment from a to b."""
    (px, py), (ax, ay), (bx, by) = p, a, b
    dx, dy = bx - ax, by - ay
    if dx == dy == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0, min(1, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOP_WORDS


def _load(cache_file):
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    return {}


def _save(cache_file, cache):
    cache_file.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")


_last_request_time = {}


def _request(method, url, **kwargs):
    """Send one request politely: one per second per server, and if the
    server is busy, wait (as long as it asks, or longer each time) and retry."""
    host = url.split("/")[2]
    problem = ""
    for attempt in range(MAX_RETRIES + 1):
        wait = SECONDS_BETWEEN_REQUESTS - (time.monotonic() - _last_request_time.get(host, 0))
        if wait > 0:
            time.sleep(wait)

        retry_after = ""
        try:
            response = requests.request(
                method, url, headers={"User-Agent": USER_AGENT}, **kwargs
            )
        except (requests.ConnectionError, requests.Timeout) as error:
            problem = f"no answer ({type(error).__name__})"
        else:
            if response.status_code not in BUSY_STATUS_CODES:
                response.raise_for_status()
                return response
            problem = f"HTTP {response.status_code}"
            retry_after = response.headers.get("Retry-After", "")
        finally:
            _last_request_time[host] = time.monotonic()

        if attempt < MAX_RETRIES:
            delay = int(retry_after) if retry_after.isdigit() else 10 * 2 ** attempt
            say(f"  {host} is busy ({problem}). Waiting {delay} s, then trying again...")
            time.sleep(delay)

    raise ServiceBusyError(f"{host} is busy or down ({problem}).")


def _lookup_many(cache_file, prefix, keys, fetch_batch, label, batch_size=BATCH_SIZE):
    """Look up many keys in batches, asking only for ones not yet saved."""
    cache = _load(cache_file)
    missing = [k for k in keys if prefix + k not in cache]
    batches = range(0, len(missing), batch_size)
    if keys:
        say(f"{label}: {len(keys) - len(missing)} saved, "
            f"{len(missing)} to fetch in {len(batches)} request(s).")
    for number, i in enumerate(batches, 1):
        batch = missing[i:i + batch_size]
        say(f"  {label} request {number} of {len(batches)}...")
        found = fetch_batch(batch)
        for k in batch:
            cache[prefix + k] = found.get(k)  # None means "nothing found"
        _save(cache_file, cache)
    return {k: cache[prefix + k] for k in keys if cache.get(prefix + k) is not None}


# ---------- Step 1: simplify the route ----------

def simplify(points, tolerance_km=SIMPLIFY_TOLERANCE_KM):
    """Keep only the route points needed to stay within tolerance_km of the
    full route (the Douglas-Peucker method)."""
    if len(points) < 3:
        return list(points)
    lat0 = math.radians(sum(lat for lat, _ in points) / len(points))
    xy = [_flat(lat, lon, lat0) for lat, lon in points]

    keep = [False] * len(points)
    keep[0] = keep[-1] = True
    todo = [(0, len(points) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        far = max(range(a + 1, b), key=lambda i: _gap_km(xy[i], xy[a], xy[b]))
        if _gap_km(xy[far], xy[a], xy[b]) > tolerance_km:
            keep[far] = True
            todo += [(a, far), (far, b)]
    return [p for p, k in zip(points, keep) if k]


# ---------- Step 2: candidates from OpenStreetMap ----------

def _overpass_places(simple, radius_km=SEARCH_RADIUS_KM):
    """One Overpass request for every matching place near the whole route.
    Places come back as one point; national parks with their outline."""
    # "around" with a list of points means "near the line through them".
    coords = ",".join(f"{lat:.5f},{lon:.5f}" for lat, lon in simple)
    around = f"(around:{round(radius_km * 1000)},{coords})"
    places = "".join(f"nwr{f}{around};" for f in PLACE_FILTERS)
    parks = "".join(f"nwr{f}{around};" for f in PARK_FILTERS)
    query = (
        f"[out:json][timeout:180];"
        f"({places})->.places;({parks})->.parks;"
        f"(.places; - .parks;)->.places;"  # a park is only listed once, as a park
        f".places out center tags;.parks out geom;"  # outlines need the full output
    )

    key = hashlib.sha256(query.encode()).hexdigest()
    cache = _load(OVERPASS_CACHE)
    if key in cache:
        say("OpenStreetMap: using saved results.")
        return cache[key]

    say("OpenStreetMap: asking Overpass for places near the route "
        "(this can take a minute)...")
    data = _request("POST", OVERPASS_URL, data={"data": query}, timeout=240).json()
    # Overpass reports some problems (like a timeout) inside a normal reply.
    if "runtime error" in data.get("remark", ""):
        raise ServiceBusyError(f"Overpass could not finish the search: {data['remark']}")

    # Keep only what we need, so the cache file stays small.
    elements = []
    for e in data["elements"]:
        item = {"type": e["type"], "id": e["id"], "tags": e.get("tags", {})}
        if "geometry" in e or "members" in e:  # a park outline
            lines = [e.get("geometry")] + [m.get("geometry") for m in e.get("members", [])]
            item["edge"] = [[round(g["lat"], 5), round(g["lon"], 5)]
                            for line in lines if line for g in line if g]
        else:
            position = e.get("center", e)
            if "lat" not in position:  # rare: an entry without any location
                continue
            item["lat"], item["lon"] = position["lat"], position["lon"]
        elements.append(item)

    cache[key] = elements
    _save(OVERPASS_CACHE, cache)
    return elements


def _is_closed_or_private(tags):
    if any(key.startswith(CLOSED_PREFIXES) for key in tags):
        return True
    if tags.get("disused") == "yes" or tags.get("abandoned") == "yes":
        return True
    if tags.get("access") in ("private", "no"):
        return True
    return tags.get("opening_hours", "").strip().lower() in ("closed", "off")


def _type_info(tags):
    """(label, indoor/outdoor/unknown, promise) for a place, from its tags.
    Promise (1-3) says how likely it is to be worth a stop."""
    tourism = tags.get("tourism")
    if tourism == "museum":
        return "Museum", "indoor", 3
    if tourism == "gallery":
        return "Art gallery", "indoor", 3
    if tourism == "zoo":
        return "Zoo", "outdoor", 3
    if tourism == "theme_park":
        return "Theme park", "outdoor", 3
    if tourism == "viewpoint":
        return "Lookout", "outdoor", 2
    if tourism == "attraction":
        return "Tourist attraction", "unknown", 2
    if tags.get("boundary") in ("national_park", "protected_area"):
        return "National park", "outdoor", 3
    if tags.get("natural") == "beach":
        return "Beach", "outdoor", 2
    if tags.get("leisure") in ("park", "garden"):
        return "Park or garden", "outdoor", 1
    historic = tags.get("historic", "")
    setting = "outdoor" if historic in OUTDOOR_HISTORIC else "unknown"
    return f"Historic site ({historic.replace('_', ' ')})", setting, 1


def _nearest_edge_point(edge, simple_xy, lat0):
    """The point on a park's outline that is closest to the route."""
    def gap(vertex):
        p = _flat(*vertex, lat0)
        return min(_gap_km(p, a, b) for a, b in zip(simple_xy, simple_xy[1:]))
    return min(edge, key=gap)


# ---------- Step 3: Wikipedia details ----------

def _fetch_wikidata_titles(qids):
    """Wikidata IDs (like Q42) -> English Wikipedia titles."""
    data = _request("GET", WIKIDATA_API, timeout=30, params={
        "action": "wbgetentities", "format": "json", "ids": "|".join(qids),
        "props": "sitelinks", "sitefilter": "enwiki",
    }).json()
    titles = {}
    for qid, entity in data.get("entities", {}).items():
        title = entity.get("sitelinks", {}).get("enwiki", {}).get("title")
        if title:
            titles[qid] = title
    return titles


def _fetch_wikipedia_pages(titles):
    """Wikipedia titles -> page title, short description, link, coordinates
    and 30-day page views."""
    params = {
        "action": "query", "format": "json", "formatversion": 2,
        "titles": "|".join(titles), "redirects": 1,
        "prop": "description|info|pageviews|coordinates",
        "inprop": "url", "pvipdays": 30, "colimit": "max",
    }
    pages, renamed = {}, {}
    request_params = dict(params)
    while True:
        data = _request("GET", WIKIPEDIA_API, params=request_params, timeout=30).json()
        query = data.get("query", {})
        for item in query.get("normalized", []) + query.get("redirects", []):
            renamed[item["from"]] = item["to"]
        # Big answers come in parts; merge the parts for each page.
        for page in query.get("pages", []):
            pages.setdefault(page["title"], {}).update(page)
        if "continue" not in data:
            break
        request_params = {**params, **data["continue"]}

    result = {}
    for title in titles:
        final = title
        for _ in range(3):  # follow spelling fixes, then redirects
            final = renamed.get(final, final)
        page = pages.get(final)
        if page and not page.get("missing"):
            coords = (page.get("coordinates") or [{}])[0]
            result[title] = {
                "title": page["title"],
                "description": page.get("description", ""),
                "url": page.get("fullurl", ""),
                "views": sum(v or 0 for v in page.get("pageviews", {}).values()),
                "lat": coords.get("lat"),
                "lon": coords.get("lon"),
            }
    return result


def _fetch_search(names):
    """Search Wikipedia for each name. One request per name, so we only do
    this for a few places. Returns name -> [[title, title it redirected from]]."""
    results = {}
    for name in names:
        data = _request("GET", WIKIPEDIA_API, timeout=30, params={
            "action": "query", "format": "json", "formatversion": 2,
            "list": "search", "srsearch": name, "srlimit": 5,
            "srnamespace": 0, "srprop": "redirecttitle",
        }).json()
        results[name] = [[hit["title"], hit.get("redirecttitle", "")]
                         for hit in data.get("query", {}).get("search", [])]
    return results


def _pages(titles):
    return _lookup_many(WIKI_CACHE, "page:", sorted(set(titles)), _fetch_wikipedia_pages,
                        "Wikipedia pages")


def _close_enough(page, place):
    limit = PARK_MATCH_MAX_KM if place["kind"] == "National park" else NAME_MATCH_MAX_KM
    return (page.get("lat") is not None
            and _distance_km(page["lat"], page["lon"], place["latitude"], place["longitude"]) <= limit)


def _find_exact_titles(places):
    """Cheap first try for places with no link in OpenStreetMap: a Wikipedia
    page titled exactly like the place (50 names per request)."""
    if not places:
        return
    say(f"Checking {len(places)} unlinked places for a Wikipedia page "
        f"with the same name...")
    exact = _pages([p["name"] for p in places])
    for p in places:
        page = exact.get(p["name"])
        if page and _close_enough(page, p):
            p["title"] = p["name"]
    found = sum(1 for p in places if p["title"])
    say(f"  Found {found}.")


def _search_by_name(places):
    """Second try, one request per place: a Wikipedia search. A result is only
    accepted if its title shares most of the place's name (so a nearby town's
    page isn't taken by mistake) and its coordinates are close to the place."""
    if not places:
        return
    say(f"Searching Wikipedia for the {len(places)} most promising "
        f"places still without a page...")
    hits = _lookup_many(WIKI_CACHE, "search:", sorted({p["name"] for p in places}),
                        _fetch_search, "Wikipedia search", batch_size=1)
    options = {}
    for p in places:
        name_words = _words(p["name"])
        for title, redirected_from in hits.get(p["name"], []):
            shared = max(len(name_words & _words(title)), len(name_words & _words(redirected_from)))
            if name_words and shared * 2 >= len(name_words):
                options.setdefault(p["name"], []).append(title)
    pages = _pages([t for titles in options.values() for t in titles])
    for p in places:
        for title in options.get(p["name"], []):
            if title in pages and _close_enough(pages[title], p):
                p["title"] = title
                break

    found = sum(1 for p in places if p["title"])
    say(f"  Found a matching page for {found} of {len(places)}.")


# ---------- Step 4: leave out places that are closed ----------

def _fetch_closed(keys):
    """Read the full Wikipedia pages and Wikidata facts of places, and note why
    each is closed for good or not open to visitors ("" if it isn't).
    A key is "kind|title", because a ruin may be closed and a museum may not."""
    titles = sorted({key.split("|", 1)[1] for key in keys})
    params = {"action": "query", "format": "json", "formatversion": 2,
              "titles": "|".join(titles), "prop": "revisions|pageprops",
              "rvprop": "content", "rvslots": "main", "ppprop": "wikibase_item"}
    texts, ids, request_params = {}, {}, dict(params)
    while True:
        data = _request("GET", WIKIPEDIA_API, params=request_params, timeout=60).json()
        for page in data.get("query", {}).get("pages", []):
            if page.get("revisions"):
                texts[page["title"]] = page["revisions"][0]["slots"]["main"]["content"]
            if page.get("pageprops"):
                ids[page["title"]] = page["pageprops"].get("wikibase_item")
        if "continue" not in data:
            break
        request_params = {**params, **data["continue"]}

    facts = {}
    if ids:
        data = _request("GET", WIKIDATA_API, timeout=60, params={
            "action": "wbgetentities", "format": "json", "ids": "|".join(ids.values()),
            "props": "claims"}).json()
        facts = {qid: entity.get("claims") or {} for qid, entity in data["entities"].items()}

    result = {}
    for key in keys:
        kind, title = key.split("|", 1)
        result[key] = (closed_in_wikipedia(texts.get(title, ""), title, kind)
                       or closed_in_wikidata(facts.get(ids.get(title), {}), kind) or "")
    return result


def _find_closed(stops):
    """{name: reason} for the stops that are closed, according to Wikipedia,
    Wikidata and the travel guides saved on this PC."""
    from guides import closed_in_guides  # here, because guides.py imports this file
    keys = {s["name"]: f"{s['kind']}|{s['name']}" for s in stops if "wikipedia.org" in s["url"]}
    reasons = _lookup_many(WIKI_CACHE, f"closed{CLOSED_VERSION}:", sorted(keys.values()),
                           _fetch_closed, "Checking for closed places")
    closed = {name: reasons[key] for name, key in keys.items() if reasons.get(key)}
    return {**closed_in_guides(stops), **closed}


# ---------- Putting it together ----------

def _is_good(kind, promise, description, views):
    """True if a stop is worth a detour, judging by its kind and popularity."""
    if kind == "Art gallery":  # many are shops, so they must be a bit better known
        promise = 2
    if promise == 2 and _words(description) & PASS_BY_WORDS:
        promise = 1
    return views >= GOOD_VIEWS[promise]


def find_stops(points, number_of_stops=NUMBER_OF_STOPS):
    """Find tourist spots along a route (a list of (lat, lon) points).

    Returns a dict:
      "best":      the top stop of each section (filled up to number_of_stops),
                   in driving order
      "shortlist": one entry per section, each with up to 3 options, best first
      "good":      every stop that is worth a detour, best first
    """
    along = [0.0]
    for (lat1, lon1), (lat2, lon2) in zip(points, points[1:]):
        along.append(along[-1] + _distance_km(lat1, lon1, lat2, lon2))
    total_km = along[-1]
    skip_km = SKIP_NEAR_ENDS_KM if total_km >= SHORT_TRIP_KM else total_km * SHORT_TRIP_SKIP_SHARE
    section_km = total_km / number_of_stops

    simple = simplify(points)
    say(f"Simplified the route from {len(points)} to {len(simple)} points.")
    lat0 = math.radians(sum(lat for lat, _ in simple) / len(simple))
    simple_xy = [_flat(lat, lon, lat0) for lat, lon in simple]

    # Candidates from OpenStreetMap, without closed or private places.
    radius_km = min(SEARCH_RADIUS_KM, max(1, total_km * SHORT_TRIP_RADIUS_SHARE))
    elements = _overpass_places(simple, radius_km)
    candidates, skipped_closed, skipped_ends = [], 0, 0
    start, end = points[0], points[-1]
    start_to_end = _distance_km(*start, *end)
    # How much closer to the destination a stop must bring you. This leaves out
    # stops that go sideways or backwards from the start.
    progress_km = max(skip_km, min(START_PROGRESS_MAX_KM, total_km * START_PROGRESS_SHARE))
    progress_km = min(progress_km, start_to_end / 2)  # for roads with a big loop
    for e in elements:
        tags = e["tags"]
        name = tags.get("name:en") or tags.get("name")
        if not name:
            continue
        if _is_closed_or_private(tags):
            skipped_closed += 1
            continue
        if "edge" in e:  # national park: use the edge nearest the road
            if not e["edge"]:
                continue
            lat, lon = _nearest_edge_point(e["edge"], simple_xy, lat0)
        else:
            lat, lon = e["lat"], e["lon"]
        # Skip places close to the start or end: in a straight line, or
        # nearest to the first or last skip_km of the drive.
        nearest = min(range(len(points)), key=lambda i: _distance_km(lat, lon, *points[i]))
        if (_distance_km(lat, lon, *start) < skip_km or _distance_km(lat, lon, *end) < skip_km
                or along[nearest] < skip_km or along[nearest] > total_km - skip_km
                or start_to_end - _distance_km(lat, lon, *end) < progress_km  # no progress
                or _distance_km(lat, lon, *start) > start_to_end + skip_km):  # past the end
            skipped_ends += 1
            continue

        kind, setting, promise = _type_info(tags)
        wikipedia = tags.get("wikipedia", "")
        candidates.append({
            "name": name,
            "latitude": lat,
            "longitude": lon,
            "kind": kind,
            "setting": setting,
            "promise": promise,
            "osm_url": f"https://www.openstreetmap.org/{e['type']}/{e['id']}",
            "title": wikipedia[3:] if wikipedia.startswith("en:") else None,
            "wikidata": tags.get("wikidata"),
            "opening_hours": tags.get("opening_hours"),  # as text, read by opening.py
            "distance_from_road_km": _distance_km(lat, lon, *points[nearest]),
            "km_along": along[nearest],
        })
    say(f"OpenStreetMap: {len(candidates)} named places kept "
        f"({skipped_closed} closed, disused or private; "
        f"{skipped_ends} too close to the start or destination, or the wrong way).")

    # Wikidata-only links -> English Wikipedia titles.
    qids = sorted({c["wikidata"] for c in candidates if not c["title"] and c["wikidata"]})
    qid_titles = _lookup_many(WIKI_CACHE, "wikidata:", qids, _fetch_wikidata_titles, "Wikidata")
    for c in candidates:
        if not c["title"] and c["wikidata"] in qid_titles:
            c["title"] = qid_titles[c["wikidata"]]

    # Places without a link: try the exact name for all of them (cheap), then
    # a search for only the most promising few in each section.
    _find_exact_titles([c for c in candidates if not c["title"]])

    def section_of(c):
        return min(int(c["km_along"] // section_km), number_of_stops - 1)

    to_search = []
    for section in range(number_of_stops):
        unlinked = [c for c in candidates if not c["title"] and section_of(c) == section]
        unlinked.sort(key=lambda c: (-c["promise"], c["distance_from_road_km"]))
        to_search += unlinked[:NAME_LOOKUPS_PER_SECTION]
    _search_by_name(to_search)

    # Page views and descriptions for every linked place.
    pages = _pages([c["title"] for c in candidates if c["title"]])

    # Combine, keep one entry per place, and score it: page views, reduced
    # for places further off the road.
    stops = {}
    for c in candidates:
        page = pages.get(c["title"])
        key = page["title"] if page else c["name"].lower()
        if key in stops:
            # Mapped twice, with the same Wikipedia page: maybe only one has the hours.
            if page and not stops[key]["opening_hours"]:
                stops[key]["opening_hours"] = c["opening_hours"]
            continue
        views = page["views"] if page else 0
        stops[key] = {
            "name": page["title"] if page else c["name"],
            "latitude": c["latitude"],
            "longitude": c["longitude"],
            "description": (page["description"] if page else "") or c["kind"],
            "kind": c["kind"],
            "setting": c["setting"],
            "opening_hours": c["opening_hours"],
            "url": page["url"] if page else c["osm_url"],
            "distance_from_road_km": round(c["distance_from_road_km"], 1),
            "km_along": round(c["km_along"], 1),
            "page_views": views,
            "section": section_of(c) + 1,
            "good": _is_good(c["kind"], c["promise"], (page["description"] if page else ""), views),
            "_rank": (views / (1 + c["distance_from_road_km"] / DETOUR_HALF_KM),
                      c["promise"], -c["distance_from_road_km"]),
        }

    closed = _find_closed(list(stops.values()))
    for name, reason in closed.items():
        say(f"  Left out {name}. {reason}")

    ranked = sorted((s for s in stops.values() if s["name"] not in closed),
                    key=lambda s: s["_rank"], reverse=True)
    for s in ranked:
        del s["_rank"]

    # Shortlist: the best few in each section, so a big city can't take over.
    shortlist = []
    for section in range(1, number_of_stops + 1):
        options = [s for s in ranked if s["section"] == section][:SHORTLIST_PER_SECTION]
        shortlist.append({
            "section": section,
            "from_km": round((section - 1) * section_km),
            "to_km": round(section * section_km),
            "options": options,
        })

    # Best plan: the top option of each section; empty sections are filled
    # with the next best places overall.
    best = [entry["options"][0] for entry in shortlist if entry["options"]]
    for s in ranked:
        if len(best) >= number_of_stops:
            break
        if s not in best:
            best.append(s)

    return {"best": sorted(best, key=lambda s: s["km_along"]), "shortlist": shortlist,
            "good": [s for s in ranked if s["good"]]}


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
        print(f"\nRoute: {route['distance_km']:.0f} km.", flush=True)
        result = find_stops(route["points"])
    except (RouteServiceError, ServiceBusyError) as error:
        print(error, "Please try again later.")
        raise SystemExit(1)
    except requests.RequestException as error:
        print(f"Could not reach an online service ({error}). Please try again later.")
        raise SystemExit(1)

    if not result["best"]:
        print("No tourist spots found along this route.")
        raise SystemExit(0)

    print(f"\n=== Best {len(result['best'])} stops ===")
    for number, stop in enumerate(result["best"], 1):
        print(f"\n{number}. {stop['name']}  [{stop['setting']}]  (km {stop['km_along']:.0f}, "
              f"{stop['distance_from_road_km']} km from the road, "
              f"{stop['page_views']:,} views in 30 days)")
        print(f"   {stop['description']}")
        print(f"   {stop['latitude']:.4f}, {stop['longitude']:.4f}  {stop['url']}")

    print("\n=== Shortlist by section ===")
    for entry in result["shortlist"]:
        print(f"\nSection {entry['section']} (km {entry['from_km']}-{entry['to_km']}):")
        if not entry["options"]:
            print("   (nothing found)")
        for stop in entry["options"]:
            print(f"   - {stop['name']}  [{stop['setting']}, {stop['kind']}]  "
                  f"{stop['distance_from_road_km']} km off, {stop['page_views']:,} views")
