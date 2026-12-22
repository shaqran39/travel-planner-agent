# Australian Road Trip Planner

Enter a start, a destination and a date, and get a day trip with major
tourist spots along the way: times, descriptions, a map and the weather
at every stop.

A portfolio project to show AI agents, RAG and agentic RAG.

## Status

Stage 1 (in progress): turning place names into coordinates.

## Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Try it

```powershell
python geocode.py
```

Type an Australian address, suburb or landmark. The script prints the full
matched address (so you can check it's the right place), its coordinates,
and a note if the match is only approximate.

Results are saved in `geocode_cache.json` (not uploaded to GitHub), so
repeat searches don't call the service again.

```powershell
python route.py
```

Type a start and a destination. The script shows both matched addresses,
the driving distance in km and the driving time.

```powershell
python stops.py
```

Type a start and a destination. The script finds tourist spots within about
10 km of the route in OpenStreetMap, ranks them by Wikipedia page views, and
lists the best 8, spread along the drive, in driving order, plus a shortlist
of up to 3 options per section (each marked indoor, outdoor or unknown).
Places within 10 km of the start or destination are skipped. It prints its
progress while it runs. A new trip takes two to four minutes; answers are saved
in `overpass_cache.json` and `wiki_cache.json` (not uploaded to GitHub), so
repeat runs take a few seconds.

## Data sources and credits

- Place search: [Nominatim](https://nominatim.openstreetmap.org/), using
  map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright),
  available under the Open Database License (ODbL). We follow the
  [Nominatim usage policy](https://operations.osmfoundation.org/policies/nominatim/):
  at most one request per second, a User-Agent naming this app, and a local cache.
- Driving routes: the [OSRM](https://project-osrm.org/) demo server, with
  road data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
  We follow the [demo server usage policy](https://github.com/Project-OSRM/osrm-backend/wiki/Demo-server):
  at most one request per second, a User-Agent naming this app, and light use only.
- Tourist spots: map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright)
  (ODbL), searched with the free [Overpass API](https://overpass-api.de/).
  We follow its [usage policy](https://dev.overpass-api.de/overpass-doc/en/preface/commons.html):
  one combined request per trip, a User-Agent naming this app, waiting and
  retrying when the server is busy, and a local cache.
- Popularity and descriptions: [Wikipedia](https://en.wikipedia.org/) and
  [Wikidata](https://www.wikidata.org/), through the free MediaWiki API
  (page views and short descriptions, 50 pages per request). Wikipedia text is
  available under the [CC BY-SA 4.0 licence](https://creativecommons.org/licenses/by-sa/4.0/);
  Wikidata is [CC0](https://creativecommons.org/publicdomain/zero/1.0/).
  We follow the [API etiquette](https://www.mediawiki.org/wiki/API:Etiquette):
  a User-Agent with the app's name and its GitHub page as contact, one request
  at a time, waiting when asked to slow down, and a local cache.
- Weather: [Open-Meteo](https://open-meteo.com/).
