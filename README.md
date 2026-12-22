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

## Data sources and credits

- Place search: [Nominatim](https://nominatim.openstreetmap.org/), using
  map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright),
  available under the Open Database License (ODbL). We follow the
  [Nominatim usage policy](https://operations.osmfoundation.org/policies/nominatim/):
  at most one request per second, a User-Agent naming this app, and a local cache.
- Weather: [Open-Meteo](https://open-meteo.com/).
