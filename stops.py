"""Find tourist spots along a driving route, using Wikipedia's free API.

Wikimedia API rules: https://www.mediawiki.org/wiki/API:Etiquette
"""

import json
import math
import time
from pathlib import Path

import requests

from geocode import USER_AGENT
from route import RouteServiceError, ask_for_place, get_route

WIKI_API = "https://en.wikipedia.org/w/api.php"
CACHE_FILE = Path(__file__).parent / "wiki_cache.json"

SEARCH_SPACING_KM = 10   # search every 10 km along the route
SEARCH_RADIUS_M = 10000  # 10 km around each search point (Wikipedia's maximum)
NUMBER_OF_STOPS = 8
SKIP_NEAR_ENDS_KM = 1    # don't suggest the start or destination itself

# One request at a time, with a pause, to be gentle on Wikipedia.
SECONDS_BETWEEN_REQUESTS = 1.0
MAX_RETRIES = 4  # if Wikipedia says "too many requests", wait and try again
_last_request_time = 0.0

# Words in a page's short description that mean "people visit this".
KEEP_WORDS = [
    "national park", "park", "reserve", "lookout", "beach", "museum", "gallery",
    "historic", "heritage", "landmark", "monument", "memorial", "garden", "zoo",
    "wildlife", "sanctuary", "waterfall", "falls", "lake", "cave", "gorge",
    "mountain", "lighthouse", "cathedral", "observatory", "tourist attraction",
    "big things", "homestead", "gaol",
]

# Words that mean "not a tourist stop". These win over KEEP_WORDS.
SKIP_WORDS = [
    "school", "college", "university", "station", "railway", "suburb", "locality",
    "town in", "village", "road", "street", "highway", "motorway", "freeway",
    "company", "event", "festival", "hospital", "electoral", "parish", "county",
    "shopping", "club", "airport", "bus ", "football", "cricket", "sport",
    "politician", "born", "radio", "newspaper", "local government area",
]


def _distance_km(lat1, lon1, lat2, lon2):
    """Straight-line distance between two points on Earth (haversine formula)."""
    r = 6371  # Earth's radius in km
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _wiki_query(params):
    """Send one query to Wikipedia (using the cache) and return its pages."""
    global _last_request_time

    params = {"action": "query", "format": "json", "formatversion": 2, **params}
    key = json.dumps(params, sort_keys=True)
    cache = json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.exists() else {}
    if key in cache:
        return cache[key]

    pages = {}
    geosearch = []
    request_params = dict(params)
    while True:
        for attempt in range(MAX_RETRIES + 1):
            wait = SECONDS_BETWEEN_REQUESTS - (time.monotonic() - _last_request_time)
            if wait > 0:
                time.sleep(wait)
            response = requests.get(
                WIKI_API, params=request_params, headers={"User-Agent": USER_AGENT}, timeout=20
            )
            _last_request_time = time.monotonic()
            if response.status_code != 429 or attempt == MAX_RETRIES:
                break
            # Too many requests: wait as long as Wikipedia asks (or longer each time).
            retry_after = response.headers.get("Retry-After", "")
            time.sleep(int(retry_after) if retry_after.isdigit() else 5 * (attempt + 1))
        response.raise_for_status()
        data = response.json()

        query = data.get("query", {})
        geosearch += query.get("geosearch", [])
        # Big answers come in parts; merge the parts for each page.
        for page in query.get("pages", []):
            pages.setdefault(page["pageid"], {}).update(page)

        if "continue" not in data:
            break
        request_params = {**params, **data["continue"]}

    result = {"geosearch": geosearch, "pages": list(pages.values())}
    cache[key] = result
    CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return result


def _search_points(points):
    """Pick route points about every SEARCH_SPACING_KM. Also returns the
    distance along the route (km) of every route point."""
    along = [0.0]
    for (lat1, lon1), (lat2, lon2) in zip(points, points[1:]):
        along.append(along[-1] + _distance_km(lat1, lon1, lat2, lon2))

    chosen = [points[0]]
    next_km = SEARCH_SPACING_KM
    for point, km in zip(points, along):
        if km >= next_km:
            chosen.append(point)
            next_km += SEARCH_SPACING_KM
    chosen.append(points[-1])
    return chosen, along


def _looks_like_tourist_spot(title, description):
    text = f"{title} {description}".lower()
    if any(word in text for word in SKIP_WORDS):
        return False
    return any(word in text for word in KEEP_WORDS)


def find_stops(points, number_of_stops=NUMBER_OF_STOPS):
    """Find the best tourist spots along a route (a list of (lat, lon) points).

    Returns a list of dicts in driving order.
    """
    search_points, along = _search_points(points)

    # 1. Find every Wikipedia page with coordinates near the route.
    found = {}
    for lat, lon in search_points:
        result = _wiki_query({
            "list": "geosearch",
            "gscoord": f"{lat}|{lon}",
            "gsradius": SEARCH_RADIUS_M,
            "gslimit": 100,
            "gsnamespace": 0,  # articles only
        })
        for page in result["geosearch"]:
            found[page["pageid"]] = page

    # 2. Get descriptions, links and page views, 50 pages per request.
    page_ids = list(found)
    details = {}
    for i in range(0, len(page_ids), 50):
        batch = page_ids[i:i + 50]
        result = _wiki_query({
            "pageids": "|".join(map(str, batch)),
            "prop": "description|info|pageviews",
            "inprop": "url",
            "pvipdays": 30,  # views over the last 30 days
        })
        for page in result["pages"]:
            details[page["pageid"]] = page

    # 3. Keep tourist spots and work out where they are along the drive.
    total_km = along[-1]
    candidates = []
    for page_id, page in found.items():
        info = details.get(page_id, {})
        description = info.get("description", "")
        if not _looks_like_tourist_spot(page["title"], description):
            continue

        # The closest route point tells us the distance from the road
        # and how far along the trip the stop is.
        nearest = min(
            range(len(points)),
            key=lambda i: _distance_km(page["lat"], page["lon"], *points[i]),
        )
        km_along = along[nearest]
        if km_along < SKIP_NEAR_ENDS_KM or km_along > total_km - SKIP_NEAR_ENDS_KM:
            continue

        views = sum(v or 0 for v in info.get("pageviews", {}).values())
        candidates.append({
            "name": page["title"],
            "latitude": page["lat"],
            "longitude": page["lon"],
            "description": description,
            "url": info.get("fullurl", ""),
            "distance_from_road_km": _distance_km(page["lat"], page["lon"], *points[nearest]),
            "km_along": km_along,
            "page_views": views,
        })

    # 4. Spread them out: split the drive into equal sections and take the
    #    most-viewed spot in each. Empty sections are filled with the next
    #    most-viewed spots overall.
    candidates.sort(key=lambda c: c["page_views"], reverse=True)
    section_km = total_km / number_of_stops
    chosen = []
    for section in range(number_of_stops):
        start, end = section * section_km, (section + 1) * section_km
        for c in candidates:
            if start <= c["km_along"] < end:
                chosen.append(c)
                break
    for c in candidates:
        if len(chosen) >= number_of_stops:
            break
        if c not in chosen:
            chosen.append(c)

    return sorted(chosen, key=lambda c: c["km_along"])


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
        print(f"\nRoute: {route['distance_km']:.0f} km. Searching Wikipedia along the way...")
        stops = find_stops(route["points"])
    except RouteServiceError as error:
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
        print(f"   {stop['description'] or '(no description)'}")
        print(f"   {stop['latitude']:.4f}, {stop['longitude']:.4f}  {stop['url']}")
