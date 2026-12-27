\# Road trip planner (Australia)



A webpage where someone enters a start, a destination and a date.

The app plans a day trip with major tourist spots along the way,

showing times, descriptions, a map, and weather for every stop.

Portfolio goal: show AI agents, RAG and agentic RAG.



\## Stages (finish one before starting the next)

1\. Route: place names to coordinates, then driving route

2\. Stops near the route (Wikipedia) and weather (Open-Meteo)

3\. Custom website with a map: a FastAPI server (server.py) that calls
   plan_trip() and streams progress, and a plain HTML/CSS/JavaScript
   front end with a Leaflet map (static/), no build tools.

4\. RAG: descriptions based on Wikivoyage text. guides.py finds the text
   (embeddings from embeddinggemma:300m in Ollama) and describe.py writes
   the descriptions with the chosen model. The website shows them after the
   trip, one by one. Done.

5\. AI agents: stop finder, weather checker, schedule builder.

&#x20;  They swap rainy outdoor stops for indoor ones.
   The weather checker (weather_agent.py) is done and on the website: it suggests
   swap, keep or skip, and only the visitor changes the trip. Storm test:
   open the site with ?test-weather=storm.

   The stop finder (stop_agent.py, agentic RAG) works in the terminal only. In the
   test it didn't beat the current planner, so it isn't on the website.

   Opening hours on the day of the trip come from opening.py (OpenStreetMap,
   or a guess marked "Hours not confirmed").

6\. Put it online



Later: interests, changing the plan by chat, multi-day trips

with a daily driving limit and overnight towns.

Test trip: Sydney to Canberra.



\## Chosen AI model

qwen3.5:4b, running on this PC through Ollama (free, no API key).
Chosen with compare_models.py; the results are in README.md.
Set in one place: WRITING_MODEL in describe.py.



\## How to work with me

\- I'm a beginner. Take one small step at a time, then stop.

\- Explain what we're doing and why before each step.

\- Afterwards, explain what every new or changed file does.

\- I use Windows, PowerShell and the .venv in this folder.

\- Use free data sources and follow their usage rules.



\## Saving

\- Run the code to check it, then commit and push to GitHub.

\- Never commit API keys. Keep them in .env, listed in .gitignore.

\- Add every new add-on to requirements.txt.

