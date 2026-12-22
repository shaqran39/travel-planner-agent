# Australian Road Trip Planner

Enter a start, a destination and a date, and get a day trip with major
tourist spots along the way: times, descriptions, a map and the weather
at every stop.

A portfolio project to show AI agents, RAG and agentic RAG.

## Status

Stages 1 to 3 are done: places, the driving route, stops along the way, the
weather, and a webpage with a map. Next: descriptions from Wikivoyage (RAG).

## Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the webpage

```powershell
streamlit run app.py
```

Your browser opens the planner. Type a start and a destination, pick a date
and a departure time, and press **Plan my trip**. A box shows live progress
while it works (a new trip can take a few minutes; trips planned before are
quicker). Then you see:

- the matched addresses, so you can check they're the right places
- the distance, driving time and length of the whole day
- a map with the route and numbered stops (orange ones may be wet)
- a card for each stop: arrival time, name, description, indoor or outdoor,
  the weather with an icon, and a link to Wikipedia
- the destination and its weather, plus how the times are worked out

Stops where rain or storms are likely are highlighted. The plan stays on
screen while you move the map or open sections. Press Ctrl+C in PowerShell
to stop the webpage.

## Try the parts in the terminal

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

```powershell
python weather.py
```

A quick check that the weather works: prints the forecast for two places two
hours from now. Other scripts use its `get_weather` function, which takes a
list of places with arrival times and asks Open-Meteo about all of them in one
request. For each place it gives the temperature, the chance of rain, the wind
and a plain description such as "light rain", in that place's local time.

```powershell
python trip.py
```

The whole day trip. Type a start, a destination, a date (`today`, `tomorrow`,
`23/12/2026` or `2026-12-23`) and a departure time (`8:00`, `8 AM` or `14:30`).
"Today" and "tomorrow" mean the date at the start, which can differ from your
computer's date if you're in another time zone. The script picks 4 stops spread
along the drive and prints a timetable: each stop's arrival and leaving time,
whether it's indoor or outdoor, and the weather there, then the arrival at the
destination. A last line checks that the times add up.

How arrival times are estimated:
- Driving: the route's driving time, shared out by how far along the route each stop is.
- Detours: 10 minutes per stop plus 3 minutes per km the stop is off the main road.
- 45 minutes at each stop.

A date in the past is refused. For dates more than 16 days ahead the plan is
still made, but it says clearly that there is no forecast yet.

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
- Weather: [Weather data by Open-Meteo.com](https://open-meteo.com/), licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Free for non-commercial use;
  we follow its [terms](https://open-meteo.com/en/terms): two requests per trip (a
  small one for the start's time zone, then one for every place's weather), well
  under 10,000 requests a day, and no API key needed.
