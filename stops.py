"""Find tourist spots along a driving route.

1. OpenStreetMap (through the Overpass API) gives the candidate places.
2. Wikipedia gives page views (popularity) and a short description, for the
   places that link to a Wikipedia or Wikidata page.

Usage rules we follow:
- Overpass: https://dev.overpass-api.de/overpass-doc/en/preface/commons.html
- Wikimedia: https://www.mediawiki.org/wiki/API:Etiquette
"""

import hashlib
import json
import math
import time
from pathlib import Path

import requests

from geocode import USER_AGENT
from route import RouteServiceError, ask_for_place, get_route

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"

OVERPASS_CACHE = Path(__file__).parent / "overpass_cache.json"
WIKI_CACHE = Path(__file__).parent / "wiki_cache.json"

SEARCH_RADIUS_M = 10000      # look about 10 km either side of the road
SIMPLIFY_TOLERANCE_KM = 0.5  # simplified route stays within 0.5 km of the real one
NUMBER_OF_STOPS = 8
SKIP_NEAR_ENDS_KM = 1        # don't suggest the start or destination itself
BATCH_SIZE = 50              # Wikipedia and Wikidata accept 50 pages per request

SECONDS_BETWEEN_REQUESTS = 1.0  # one request at a time, at most one per second
MAX_RETRIES = 4                 # when a server is busy, wait and try again
BUSY_STATUS_CODES = (429, 502, 503, 504)

# The OpenStreetMap tags we ask for. Historic sites only count as "notable"
# when they link to Wikipedia or Wikidata.
OSM_FILTERS = [
    '["tourism"~"^(attraction|museum|gallery|viewpoint|zoo|theme_park)$"]',
    '["boundary"="national_park"]',
    '["boundary"="protected_area"]["protect_class"="2"]',  # 2 = national park
    '["natural"="beach"]',
    '["historic"]["wikidata"]',
    '["historic"]["wikipedia"]',
]

# Tag key starts that mean a place no longer works as an attraction.
CLOSED_PREFIXES = ("disused:", "abandoned:", "removed:", "demolished:", "was:", "razed:")

TOURISM_LABELS = {
    "attraction": "Tourist attraction",
    "museum": "Museum",
    "gallery": "Art gallery",
    "viewpoint": "Lookout",
    "zoo": "Zoo",
    "theme_park": "Theme park",
}


class ServiceBusyError(Exception):
    """A server stayed busy or unreachable after several tries."""


# ---------- Small helpers ----------

def _distance_km(lat1, lon1, lat2, lon2):
    """Straight-line distance between two points on Earth (haversine formula)."""
    r = 6371  # Earth's radius in km
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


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
            print(f"  {host} is busy ({problem}). Waiting {delay} s, then trying again...",
                  flush=True)
            time.sleep(delay)

    raise ServiceBusyError(f"{host} is busy or down ({problem}).")


# ---------- Step 1: simplify the route ----------

def simplify(points, tolerance_km=SIMPLIFY_TOLERANCE_KM):
    """Keep only the route points needed to stay within tolerance_km of the
    full route (the Douglas-Peucker method)."""
    if len(points) < 3:
        return list(points)

    # Turn lat/lon into flat x/y kilometres, which is accurate enough here.
    lat0 = math.radians(sum(lat for lat, _ in points) / len(points))
    xy = [(lon * 111.32 * math.cos(lat0), lat * 110.57) for lat, lon in points]

    def gap(i, a, b):
        """Distance from point i to the straight line between points a and b."""
        (px, py), (ax, ay), (bx, by) = xy[i], xy[a], xy[b]
        dx, dy = bx - ax, by - ay
        if dx == dy == 0:
            return math.hypot(px - ax, py - ay)
        t = max(0, min(1, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
        return math.hypot(px - (ax + t * dx), py - (ay + t * dy))

    keep = [False] * len(points)
    keep[0] = keep[-1] = True
    todo = [(0, len(points) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        far = max(range(a + 1, b), key=lambda i: gap(i, a, b))
        if gap(far, a, b) > tolerance_km:
            keep[far] = True
            todo += [(a, far), (far, b)]
    return [p for p, k in zip(points, keep) if k]


# ---------- Step 2: candidates from OpenStreetMap ----------

def _overpass_places(points):
    """One Overpass request for every matching place near the whole route."""
    simple = simplify(points)
    print(f"Simplified the route from {len(points)} to {len(simple)} points.", flush=True)

    # "around" with a list of points means "near the line through them".
    coords = ",".join(f"{lat:.5f},{lon:.5f}" for lat, lon in simple)
    around = f"(around:{SEARCH_RADIUS_M},{coords})"
    body = "".join(f"nwr{f}{around};" for f in OSM_FILTERS)
    query = f"[out:json][timeout:180];({body});out center tags;"

    key = hashlib.sha256(query.encode()).hexdigest()
    cache = _load(OVERPASS_CACHE)
    if key in cache:
        print("OpenStreetMap: using saved results.", flush=True)
        return cache[key]

    print("OpenStreetMap: asking Overpass for places near the route "
          "(this can take a minute)...", flush=True)
    data = _request("POST", OVERPASS_URL, data={"data": query}, timeout=240).json()
    # Overpass reports some problems (like a timeout) inside a normal reply.
    if "runtime error" in data.get("remark", ""):
        raise ServiceBusyError(f"Overpass could not finish the search: {data['remark']}")

    cache[key] = data["elements"]
    _save(OVERPASS_CACHE, cache)
    return data["elements"]


def _is_closed_or_private(tags):
    if any(key.startswith(CLOSED_PREFIXES) for key in tags):
        return True
    if tags.get("disused") == "yes" or tags.get("abandoned") == "yes":
        return True
    if tags.get("access") in ("private", "no"):
        return True
    return tags.get("opening_hours", "").strip().lower() in ("closed", "off")


def _kind(tags):
    """A short label for the place, used when Wikipedia has no description."""
    if tags.get("tourism") in TOURISM_LABELS:
        return TOURISM_LABELS[tags["tourism"]]
    if tags.get("boundary") in ("national_park", "protected_area"):
        return "National park"
    if tags.get("natural") == "beach":
        return "Beach"
    return "Historic site (" + tags.get("historic", "").replace("_", " ") + ")"


# ---------- Step 3: Wikipedia details ----------

def _lookup_many(cache_file, prefix, keys, fetch_batch, label):
    """Look up many keys, 50 per request, asking only for ones not yet saved."""
    cache = _load(cache_file)
    missing = [k for k in keys if prefix + k not in cache]
    batches = range(0, len(missing), BATCH_SIZE)
    if keys:
        print(f"{label}: {len(keys) - len(missing)} saved, "
              f"{len(missing)} to fetch in {len(batches)} request(s).", flush=True)
    for number, i in enumerate(batches, 1):
        batch = missing[i:i + BATCH_SIZE]
        print(f"  {label} request {number} of {len(batches)}...", flush=True)
        found = fetch_batch(batch)
        for k in batch:
            cache[prefix + k] = found.get(k)  # None means "nothing found"
        _save(cache_file, cache)
    return {k: cache[prefix + k] for k in keys if cache.get(prefix + k) is not None}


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
    """Wikipedia titles -> short description, link and 30-day page views."""
    params = {
        "action": "query", "format": "json", "formatversion": 2,
        "titles": "|".join(titles), "redirects": 1,
        "prop": "description|info|pageviews", "inprop": "url", "pvipdays": 30,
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
            result[title] = {
                "title": page["title"],
                "description": page.get("description", ""),
                "url": page.get("fullurl", ""),
                "views": sum(v or 0 for v in page.get("pageviews", {}).values()),
            }
    return result


# ---------- Putting it together ----------

def find_stops(points, number_of_stops=NUMBER_OF_STOPS):
    """Find the best tourist spots along a route (a list of (lat, lon) points).

    Returns a list of dicts in driving order.
    """
    along = [0.0]
    for (lat1, lon1), (lat2, lon2) in zip(points, points[1:]):
        along.append(along[-1] + _distance_km(lat1, lon1, lat2, lon2))
    total_km = along[-1]

    # Candidates from OpenStreetMap, without closed or private places.
    elements = _overpass_places(points)
    candidates, skipped = [], 0
    for element in elements:
        tags = element.get("tags", {})
        name = tags.get("name:en") or tags.get("name")
        if not name:
            continue
        if _is_closed_or_private(tags):
            skipped += 1
            continue
        position = element.get("center", element)  # areas give their centre
        wikipedia = tags.get("wikipedia", "")
        candidates.append({
            "name": name,
            "latitude": position["lat"],
            "longitude": position["lon"],
            "kind": _kind(tags),
            "osm_url": f"https://www.openstreetmap.org/{element['type']}/{element['id']}",
            "title": wikipedia[3:] if wikipedia.startswith("en:") else None,
            "wikidata": tags.get("wikidata"),
        })
    print(f"OpenStreetMap: {len(candidates)} named places "
          f"({skipped} left out as closed, disused or private).", flush=True)

    # Wikidata-only links -> English Wikipedia titles.
    qids = sorted({c["wikidata"] for c in candidates if not c["title"] and c["wikidata"]})
    qid_titles = _lookup_many(WIKI_CACHE, "wikidata:", qids, _fetch_wikidata_titles, "Wikidata")
    for c in candidates:
        if not c["title"] and c["wikidata"] in qid_titles:
            c["title"] = qid_titles[c["wikidata"]]

    # Page views and descriptions for every linked candidate.
    titles = sorted({c["title"] for c in candidates if c["title"]})
    pages = _lookup_many(WIKI_CACHE, "wikipedia:", titles, _fetch_wikipedia_pages, "Wikipedia")

    # Combine, and keep one entry per place (OSM can map a place twice).
    print("Measuring each place's distance from the road...", flush=True)
    stops = {}
    start, end = points[0], points[-1]
    for c in candidates:
        page = pages.get(c["title"])
        key = page["title"] if page else c["name"].lower()
        if key in stops:
            continue
        if (_distance_km(c["latitude"], c["longitude"], *start) < SKIP_NEAR_ENDS_KM
                or _distance_km(c["latitude"], c["longitude"], *end) < SKIP_NEAR_ENDS_KM):
            continue
        nearest = min(
            range(len(points)),
            key=lambda i: _distance_km(c["latitude"], c["longitude"], *points[i]),
        )
        stops[key] = {
            "name": page["title"] if page else c["name"],
            "latitude": c["latitude"],
            "longitude": c["longitude"],
            "description": (page["description"] if page else "") or c["kind"],
            "url": page["url"] if page else c["osm_url"],
            "distance_from_road_km": _distance_km(c["latitude"], c["longitude"], *points[nearest]),
            "km_along": along[nearest],
            "page_views": page["views"] if page else 0,
        }

    # Split the drive into equal sections and take the most-viewed spot in
    # each, so a big city can't take every place. Empty sections are filled
    # with the next most-viewed spots overall.
    ranked = sorted(stops.values(), key=lambda s: s["page_views"], reverse=True)
    section_km = total_km / number_of_stops
    chosen = []
    for section in range(number_of_stops):
        low, high = section * section_km, (section + 1) * section_km
        for s in ranked:
            if low <= s["km_along"] < high:
                chosen.append(s)
                break
    for s in ranked:
        if len(chosen) >= number_of_stops:
            break
        if s not in chosen:
            chosen.append(s)

    return sorted(chosen, key=lambda s: s["km_along"])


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
        stops = find_stops(route["points"])
    except (RouteServiceError, ServiceBusyError) as error:
        print(error, "Please try again later.")
        raise SystemExit(1)
    except requests.RequestException as error:
        print(f"Could not reach an online service ({error}). Please try again later.")
        raise SystemExit(1)

    if not stops:
        print("No tourist spots found along this route.")
    for number, stop in enumerate(stops, 1):
        print(f"\n{number}. {stop['name']}  (km {stop['km_along']:.0f} of the trip, "
              f"{stop['distance_from_road_km']:.1f} km from the road, "
              f"{stop['page_views']:,} views in 30 days)")
        print(f"   {stop['description']}")
        print(f"   {stop['latitude']:.4f}, {stop['longitude']:.4f}  {stop['url']}")
