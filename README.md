# Australian Road Trip Planner

Enter a start, a destination and a date, and get a day trip with major
tourist spots along the way: times, descriptions, a map and the weather
at every stop.

A portfolio project to show AI agents, RAG and agentic RAG.

## Status

Stages 1 to 4 are done: places, the driving route, stops along the way, the
weather, a website with a map, and RAG: `guides.py` finds matching text in
Wikivoyage travel guides, `describe.py` writes short descriptions from it, and
the website shows them. Stage 5, AI agents, has started: `weather_agent.py`, the
weather checker, suggests what to do about stops with bad weather, on the website too.

## Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the website

For the stop descriptions, [Ollama](https://ollama.com) must be running, with two
models (about 4 GB, needed once). Without it, the rest of the website still works.

```powershell
ollama pull embeddinggemma:300m
ollama pull qwen3.5:4b
```

Then start the server:

```powershell
.venv\Scripts\Activate.ps1
uvicorn server:app --port 8000
```

Then open <http://localhost:8000> in your browser. Press Ctrl+C in PowerShell
to stop the server.

Type a start and a destination, pick a date, when you leave and when you want to
arrive at the latest (7 PM unless you change it), and press **Plan my trip**.

Matching Australian places appear as you type, after 3 letters and a short pause.
Pick one with the mouse, a finger, or the arrow keys and Enter, and the trip uses
its exact location. Small typos are fine. If you don't pick one and the text could
mean several places, the page asks which one you mean. If a house number isn't in
the map data, it says so and offers the street.

 While it works you see live progress in four steps (a new
route can take a few minutes; routes planned before are much quicker). Then:

- the matched addresses, so you can check they're the right places
- the distance, driving time and length of the whole day
- a map with the route and numbered stops, always opening on the whole route
  (orange stops may be wet)
- a timeline of the day: arrival times, each stop's description, indoor or
  outdoor, the weather with an icon, a rain warning where rain or storms are
  likely, and a link to Wikipedia; then the destination and its weather
- each stop's opening hours on the day of the trip, with "Hours not confirmed" when they're
  a guess, and a notice if it's a public holiday
- a longer description of each stop, written by AI from a travel guide, with a
  link to its source. These appear one by one after the plan, about 10 seconds
  each the first time and at once when they're saved. Stops around which no
  guides are saved yet take longer.

If rain or storms are likely at a stop that may be outdoors, "Checking the weather at
your stops" appears and the weather agent looks at those stops. Each one then gets a
suggestion: swap it for an indoor place, keep it, or skip it, with a reason. The trip only
changes if you press **Use this change**; the times, map, weather and descriptions are then
updated. Before that, the card shows every arrival time that would change. If you'd reach a
stop before it opens, it warns
you, and offers a later departure if you'd still arrive by your chosen time. **Undo** brings
back the trip from before the last change. **Keep my stop** leaves it alone. "How the AI decided", under the timeline, shows
every step, including what our code rejected. On a dry day the agent isn't called.

### Storm test, for demos

Real storms are rare, so you can pretend. It's off unless the address asks for it:

- <http://localhost:8000/?test-weather=storm> puts a thunderstorm at every stop that isn't
  marked indoor on the map
- <http://localhost:8000/?test-weather=rain> does the same with ordinary rain

Then plan a trip as usual (Sydney Town Hall to Parliament House, Canberra shows swaps and skips,
and sometimes a keep). Black "Test weather" labels on the page, the map and every pretend forecast
show that it isn't real. Press **Turn off**, or open the normal address, to stop.

Selecting a stop in the timeline highlights it on the map, and the other way
round. On a wide screen the form and timeline are on the left and the map
stays in view on the right; on tablets and phones it's one column.

### How the website and server talk

1. The browser sends the form to `POST /api/plan` as JSON:
   `{"start", "destination", "date", "time", "arrive_by"}`. The start and
   destination hold the typed text and the picked suggestion, if there is one.
2. The server (`server.py`) looks up places that weren't picked with `places.py`,
   then plans the trip with `plan_day()` from `trip.py`, in a separate thread so it can keep talking while it works.
3. The answer is streamed back as one JSON message per line:
   `{"type": "progress", ...}` messages while it works, then one
   `{"type": "result", "trip": {...}}` (or `{"type": "error", ...}`, or
   `{"type": "choose", ...}` with close matches if a place isn't clear). After the
   result, the same answer stays open for the descriptions: one
   `{"type": "description", "stop": 1, ...}` as soon as each is ready, or
   `{"type": "descriptions_error", ...}` if they can't be written.
   Between the result and the new descriptions, the weather agent may send
   `{"type": "checking"}`, one `{"type": "suggestion", ...}` per stop and `{"type": "checked"}`
   (or `{"type": "check_error", ...}`; the trip still works).
   **Use this change** sends `POST /api/change` with the trip's id and the suggestion's
   number, and **Undo** sends `POST /api/undo`. Both answer with the changed trip.
4. `static/app.js` reads each line as it arrives, updates the progress steps,
   draws the timeline and the map, and then fills in each description.

Only one trip is planned at a time; a second visitor waits for the first.
The agent and the descriptions also handle one trip at a time, but don't hold up someone
else's plan. If a visitor leaves, the writing stops after the current stop.

Suggestions come from `POST /api/suggest`, which asks Photon. What people type is
sent to Photon (or Nominatim, if Photon is down) to find the place, but this
server doesn't log it or save it in a file. A planned trip stays in the server's memory for at
most 3 hours, so suggestions can be used, and is gone when the server stops.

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
computer's date if you're in another time zone. Last, type when you want to arrive
at the latest. The script fits in as many good stops as the time allows and prints a timetable: each stop's arrival and leaving time,
whether it's indoor or outdoor, and the weather there, then the arrival at the
destination. A last line checks that the times add up.

How arrival times are estimated:
- Driving: OSRM's driving times for the real route through every stop, without traffic.
- 5 minutes to park and 45 minutes to look around at each stop.

How the stops are chosen:
- A stop must be popular enough on Wikipedia for its kind: a museum needs fewer
  views than an old building or a city park (`GOOD_VIEWS` in `stops.py`).
- It must bring you closer to the destination, so nothing backwards or right next
  to the start. It may add at most 45 minutes of driving.
- A place must be open for the whole visit on that day (`opening.py`). The hours come from
  OpenStreetMap, including weekends, seasons and the public holidays of the state it's in.
  Without hours there, we assume 9:00 to 17:00 for museums, galleries, zoos, theme parks and
  attractions, and always open for the rest. That's marked "Hours not confirmed". So are hours
  that don't mention public holidays, if it is one.
- At most 2 stops in each eighth of the drive. From the rest, the script picks the
  combination that gives the best day before your arrive-by time.
- Places that are closed for good or not open to visitors are left out, if the map data,
  Wikidata, Wikipedia or a saved travel guide says so. The rules are in `closures.py`.
  They only count a sentence that is about the place itself, and a ruin may be "closed".
- Weak stops are left out, even if that leaves time over. If the drive alone takes
  too long, it says so and gives the earliest arrival.

A date in the past is refused. For dates more than 16 days ahead the plan is
still made, but it says clearly that there is no forecast yet.

```powershell
python compare_models.py
```

Compares three small AI models that run on your own PC through
[Ollama](https://ollama.com), which must be running. Missing models are
downloaded first (about 3 GB each). It checks whether each model picks only the
indoor places on a rainy day and calls a weather tool correctly, and measures
how fast it is. Takes about four minutes, mostly loading the models.

On an RTX 3050 Laptop (4 GB graphics memory) with 16 GB RAM, December 2026:

| Model | Reading (tokens/s) | Writing (tokens/s) | Total | On graphics card | Indoor picks | Tool call |
|---|---|---|---|---|---|---|
| **qwen3.5:4b** (chosen) | 593 | 12.4 | 34.4 s | 50% | pass 3/3 | pass |
| qwen3:4b | 942 | 18.0 | 44.2 s | 66% | fail 0/3 | pass |
| qwen3.5:2b | 1567 | 28.9 | 22.8 s | 65% | fail 0/3 | pass |

```powershell
ollama pull embeddinggemma:300m
python guides.py
```

Finds travel guide text for a trip. Needs [Ollama](https://ollama.com) running;
the first line downloads the embedding model (about 620 MB) and is only needed
once. Type a start and a destination, then ask questions such as "somewhere to
eat in Goulburn". It shows the 3 best matching pieces of text with their links.

1. It finds English Wikivoyage pages about places within 15 km of the route.
2. It splits them into chunks: one per listing (a museum, a cafe) or a few
   paragraphs of one section.
3. `embeddinggemma:300m` turns each chunk into an embedding, a list of numbers
   that stands for its meaning. A question is turned into numbers in the same
   way, and the chunks with the most similar numbers win.
4. Everything is saved in the `guides_data` folder (not uploaded to GitHub) for
   30 days: a readable `.json` file per page with its chunks, a `.npy` file with
   their embeddings, and `searches.json` with the pages found near each point.

A new route takes a few minutes; a saved one takes about a second. Other scripts
use `prepare_guides(points)` and `search_guides(question, near=None, limit=3)`.

The search always returns its best matches, even if nothing really answers the
question, and guides can be out of date, so check opening hours.

Embedding models compared on the same PC as above, December 2026, with 1,104
chunks and 12 questions with known answers:

| Model | Right answer first | Chunks/s | Memory |
|---|---|---|---|
| **embeddinggemma:300m** (chosen) | 12/12 | 62 | 674 MB |
| nomic-embed-text:v1.5 | 10/12 | 23 | 324 MB |
| qwen3-embedding:0.6b | 10/12 | 29 | 1,220 MB |

```powershell
ollama pull qwen3.5:4b
python describe.py
```

Writes a short description of each stop on a trip, based only on guide text.
Needs Ollama running and both models (the embedding model above and this one,
about 3.3 GB). For each stop, `describe_stop(stop)`:

1. Finds Wikivoyage text about exactly that stop. The code compares the names
   (all the words must match) and the locations (within 2 km, or 25 km for
   national parks), so a similar place nearby is never used by mistake.
2. If there is none, uses the introduction of the stop's Wikipedia page, with
   the same checks. If there is no text at all, it returns "No guide
   information found" without asking the AI model.
3. Asks `qwen3.5:4b` for 2 or 3 sentences based only on that text (1 or 2 if
   the text is very short, so it has no reason to make something up).
4. Checks the answer: numbers, names, dates, and claims or opinions such as
   "free", "oldest" or "great" must be in the text. If something isn't, or a
   sentence is too long, it asks once more. If the facts are still wrong, it
   shows a short quote from the text instead.

Mistakes we know about in the guides are listed in `KNOWN_MISTAKES` and corrected
before the model sees the text.

Finished descriptions are saved for 30 days in `descriptions.json` (not uploaded
to GitHub). A new one takes about 4 to 15 seconds. To use another AI model,
change `WRITING_MODEL` at the top of `describe.py`.

The checks don't catch everything. A sentence can use only words from the text
and still get the meaning wrong, and the guides themselves can be wrong or out
of date. That's why every description comes with its source and a link.

```powershell
python weather_agent.py
python weather_agent.py --storm
```

The first AI agent: it looks after outdoor stops (or stops not known to be indoor)
where rain or storms are likely. The first line uses the real forecast for the test
trip, Sydney to Canberra tomorrow. The second adds pretend storms at three stops,
labelled as test data, and runs 3 times. Needs Ollama running with both models.

If the map doesn't say whether a stop is indoor or outdoor, `indoor.py` first asks the
model one short question about its guide text: indoor, outdoor, both or unsure? It must
quote the words that show it, and the code checks that they are in the text. Answers are
saved for 30 days in `indoor_answers.json` (not uploaded to GitHub).

The agent is a loop in plain Python, without an agent framework:

1. The model (`qwen3.5:4b`) reads the problem and the list of tools.
2. It picks one tool: `find_alternatives` (places from the shortlist within 30 km that
   have an indoor part, fit the trip and are probably open, with the arrival time),
   `search_guides` (text about exactly one place), `get_weather`, or `decide`.
3. Our code runs the tool and adds the result to the conversation.
4. This repeats until it decides, for at most 6 steps per stop.

The code checks every decision: a new place must come from the tool's results, not be
in the trip already, have an indoor part and not be closed, and the real drive through
it must still arrive in time, with every stop open for the whole visit. The reason must
mention the rain or storm, and not say what you must do. A failed check goes back to the agent once; then our code decides.
Every step is recorded. If no such stop is likely to be wet, the AI isn't called at all.

Thunderstorms follow fixed rules in the code, not the model's judgement:

- A stop with a known indoor part that is open for the whole visit is kept, with the advice
  to stay inside. The model isn't asked.
- Any other stop can't be kept. The code looks for replacements itself,
  and if none fits, it suggests skipping the stop without asking the model.
- If the model can't choose a valid replacement, the code takes the most popular one that fits.
- A reason that makes a storm sound harmless is rejected.

In any weather, a reason that sounds unsure is rejected if we know the stop is outdoors.

In the terminal, every suggestion is used straight away. On the website, you decide.

Known limits: most places have no opening hours in OpenStreetMap (on the test trip, 1 of
the 6 stops has them), and volunteers' hours can be out of date, so check before you go. School
holidays and local show days aren't known. A good museum can be left out over a few minutes, and a closed place is only noticed if one of the sources
says so in words the rules know. The model's choices still vary between runs. It can pick
a little-known museum, and its reasons can be clumsy or slightly wrong. It's slow: about 10 to
50 seconds per stop on the PC above. The new times on a card come without the new weather,
which is only looked up once you use the change. The forecast is for
one hour at each stop, not an official storm warning. A quote proves the words are in the guide,
not that the model understood them.

```powershell
python stop_agent.py --runs 3 --date 30/12/2026
```

The second AI agent, the stop finder. It isn't on the website yet. The planner ranks places by
Wikipedia page views; this agent chooses from the same shortlist with evidence from the travel
guides. This is agentic RAG: for each section of the drive, the model writes its own search,
judges the results, and searches again with other words if they aren't good enough (at most
3 searches). Then it chooses a place, with a quote and a reason.

The code checks that the place is on the shortlist, that the quote is really in the guide and is
about that place, and that the reason claims nothing the text doesn't say. If the evidence is weak,
the current planner's choice stays. The planner then fits everything into the day: time, route and
opening hours are never up to the model. Only confirmed hours can take a place off the shortlist.
The model isn't shown any hours. The planner does still use guessed hours to make the timetable.
Every step is printed in plain English.

Result on the test trip (Sydney Town Hall to Parliament House, 30 December 2026, 8:00 to 19:00):
**it doesn't beat the current planner yet.** All 3 runs ended with the same 6 stops, and took 308 to
362 seconds instead of 11. The agent did choose other places, such as the Australian Botanic Garden
Mount Annan (3 of 3 runs), Bungonia National Park (2 of 3) and an attraction near Canberra (2 of 3), but they
didn't fit the day without losing other stops, or weren't open yet. The guides say nothing about
most of the shortlisted places, and its choices vary between runs.

## Data sources and credits

- Suggestions and place search on the website: [Photon](https://photon.komoot.io/) by
  komoot, using map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright)
  (ODbL). Its public server may be used for projects if you're fair; heavy use is
  slowed down and it isn't guaranteed to be available. We send at most one request
  per second, only after a pause in typing, and wait when asked to slow down.
- Place search in the terminal, and on the website if Photon is down: [Nominatim](https://nominatim.openstreetmap.org/), using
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
- Opening hours: from the same OpenStreetMap data, read with
  [opening-hours-py](https://pypi.org/project/opening-hours-py/) (MIT or Apache 2.0). Public
  holidays per state: [holidays](https://pypi.org/project/holidays/) (MIT). The state borders in
  `state_borders.json` are simplified from
  © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) (ODbL).
- Popularity, short descriptions and introductions: [Wikipedia](https://en.wikipedia.org/) and
  [Wikidata](https://www.wikidata.org/), through the free MediaWiki API
  (page views and short descriptions, 50 pages per request; full pages are
  read the same way, to notice closed places; introductions one page at a time). Wikipedia text is by
  [Wikipedia contributors](https://en.wikipedia.org/wiki/Wikipedia:Copyrights),
  available under the [CC BY-SA 4.0 licence](https://creativecommons.org/licenses/by-sa/4.0/);
  Wikidata is [CC0](https://creativecommons.org/publicdomain/zero/1.0/).
  We follow the [API etiquette](https://www.mediawiki.org/wiki/API:Etiquette):
  a User-Agent with the app's name and its GitHub page as contact (introductions
  are requested with the app's name only, at least 6 seconds apart), one request
  at a time, waiting when asked to slow down, and a local cache.
- Travel guides: text from [Wikivoyage](https://en.wikivoyage.org/) by
  [Wikivoyage contributors](https://en.wikivoyage.org/wiki/Wikivoyage:Copyleft),
  available under the [CC BY-SA 4.0 licence](https://creativecommons.org/licenses/by-sa/4.0/).
  We split it into short pieces and remove the formatting; every piece keeps a
  link to its page, where the authors are listed under "View history".
  We follow the [API etiquette](https://www.mediawiki.org/wiki/API:Etiquette):
  one request at a time, at least 6 seconds apart, a User-Agent naming this app,
  waiting when asked to slow down, and a local cache.
- Descriptions written by `describe.py` are adapted by an AI model from
  Wikivoyage or Wikipedia text, so they are available under the same
  [CC BY-SA 4.0 licence](https://creativecommons.org/licenses/by-sa/4.0/). Each
  one names and links its source page.
- Map display: [Leaflet](https://leafletjs.com/) (BSD licence), loaded from unpkg,
  with OpenStreetMap map tiles under the
  [tile usage policy](https://operations.osmfoundation.org/policies/tiles/).
- Font: [Figtree](https://fonts.google.com/specimen/Figtree) from Google Fonts
  (SIL Open Font License).
- Weather: [Weather data by Open-Meteo.com](https://open-meteo.com/), licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Free for non-commercial use;
  we follow its [terms](https://open-meteo.com/en/terms): three requests per trip (two
  small ones for the time zones of the start and destination, then one for every place's weather), well
  under 10,000 requests a day, and no API key needed.
