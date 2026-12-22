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

Type a start and a destination. The script searches Wikipedia along the
route and lists the 8 most popular tourist spots, spread along the drive,
in driving order. The first run of a new trip is slow (it asks Wikipedia
one question per second); answers are saved in `wiki_cache.json` (not
uploaded to GitHub), so repeat runs are fast.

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
- Tourist spots: [Wikipedia](https://en.wikipedia.org/), through the free
  MediaWiki API (place search, short descriptions and page views). Text from
  Wikipedia is available under the
  [CC BY-SA 4.0 licence](https://creativecommons.org/licenses/by-sa/4.0/).
  We follow the [API etiquette](https://www.mediawiki.org/wiki/API:Etiquette):
  a User-Agent naming this app, one request at a time, waiting when asked to
  slow down, and a local cache.
- Weather: [Open-Meteo](https://open-meteo.com/).
