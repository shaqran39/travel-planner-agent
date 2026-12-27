/* Australian Road Trip Planner: the browser side.

   0. While you type a place, POST /api/suggest gives matching places. If you
      pick one, its exact location is sent along with the trip.
   1. The form sends the trip to the server (POST /api/plan).
   2. The server answers one JSON message per line: progress messages while
      it works, then the finished trip (or an error).
   3. We draw the trip as a timeline and on the Leaflet map.
   4. After the trip, one more message arrives for each stop's description.
      Until then that stop shows "Writing description".
   5. If rain or storms are likely, suggestions from the weather agent arrive
      too, with the new times you'd get. Nothing changes until you press "Use
      this change": then POST /api/change answers with the changed trip, and we
      draw it again. "Undo" (POST /api/undo) brings back the trip from before.

   Pretend weather for demos: open the page with ?test-weather=storm (or rain).

   Everything that comes from outside (place names, descriptions, addresses)
   is put on the page with textContent, never as HTML. */

"use strict";

const AUSTRALIA = [[-43.8, 112.9], [-10.5, 153.8]];
const STEP_ORDER = ["places", "route", "stops", "weather"];
const WIDE_SCREEN = window.matchMedia("(min-width: 1024px)");
const SVG_NS = "http://www.w3.org/2000/svg";

const $ = (id) => document.getElementById(id);
const form = $("trip-form");
const planButton = $("plan-button");
const states = {
  empty: $("state-empty"),
  loading: $("state-loading"),
  error: $("state-error"),
  result: $("state-result"),
};

let map = null;
let routeLayer = null;      // everything drawn for the current trip
let tripBounds = null;
let markers = new Map();    // stop number -> Leaflet marker
let currentRequest = null;  // so a new search can cancel the old one
let currentTrip = null;     // the trip on the page
let kept = new Set();       // ids of suggestions answered with "Keep my stop"

/* "storm", "rain" or null: pretend weather, only if the address asks for it. */
const TEST_WEATHER = ["storm", "rain"].find(
  (kind) => new URLSearchParams(location.search).get("test-weather") === kind) || null;

/* ---------- Small helpers for building the page safely ---------- */

/* el("p", {class: "x"}, "text", otherElement) -> <p class="x">text…</p>
   Strings become text, never HTML. */
function el(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (value === null || value === undefined || value === false) continue;
    node.setAttribute(name, value === true ? "" : String(value));
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function icon(name, extraClass = "") {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", `icon ${extraClass}`.trim());
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(SVG_NS, "use");
  use.setAttribute("href", `#i-${name}`);
  svg.append(use);
  return svg;
}

function duration(minutes) {
  const hours = Math.floor(minutes / 60);
  const mins = minutes % 60;
  if (!hours) return `${mins} min`;
  return mins ? `${hours} h ${mins} min` : `${hours} h`;
}

/* Only allow normal web links (never "javascript:" and the like). */
function safeUrl(url) {
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" || parsed.protocol === "http:" ? parsed.href : null;
  } catch {
    return null;
  }
}

/* ---------- Page states ---------- */

function showState(name) {
  for (const [key, node] of Object.entries(states)) node.hidden = key !== name;
}

function setOverlay(text) {
  const overlay = $("map-overlay");
  overlay.hidden = !text;
  $("map-overlay-text").textContent = text || "";
}

/* ---------- The map ---------- */

function setUpMap() {
  if (!window.L) {
    setOverlay("The map couldn't load. Check your internet connection and reload the page.");
    return;
  }
  map = L.map("map", { zoomSnap: 0.25, scrollWheelZoom: true });
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>',
  }).addTo(map);
  map.fitBounds(AUSTRALIA);

  $("map-fit").addEventListener("click", fitTrip);
  // Keep the map the right size when the window or phone rotates.
  window.addEventListener("resize", () => map.invalidateSize());
}

function fitTrip() {
  if (map && tripBounds) map.fitBounds(tripBounds, { padding: [48, 48] });
}

function markerIcon(className, content) {
  return L.divIcon({
    className: `marker ${className}`,
    html: `<span class="marker__dot">${content}</span>`, // only our own numbers and icons
    iconSize: [30, 30],
    iconAnchor: [15, 15],
    popupAnchor: [0, -16],
  });
}

function drawTrip(trip) {
  if (!map) return;
  if (routeLayer) routeLayer.remove();
  markers = new Map();
  routeLayer = L.layerGroup().addTo(map);

  L.polyline(trip.route, { color: "#1f5a48", weight: 5, opacity: 0.9 }).addTo(routeLayer);

  const startMarker = L.marker([trip.start.lat, trip.start.lon], {
    icon: markerIcon("marker--start", ""),
    title: `Start: ${trip.start.label}`,
    keyboard: false,
  }).addTo(routeLayer);
  startMarker.bindTooltip(el("span", {}, `Leave ${trip.start.label}, ${trip.start.time}`));

  const endMarker = L.marker([trip.end.lat, trip.end.lon], {
    icon: markerIcon("marker--end", flagSvg()),
    title: `Destination: ${trip.end.label}`,
    keyboard: false,
  }).addTo(routeLayer);
  endMarker.bindTooltip(el("span", {}, `Arrive at ${trip.end.label}, ${trip.end.time}`));

  for (const stop of trip.stops) {
    const wet = stop.weather.wet ? " marker--wet" : "";
    const marker = L.marker([stop.lat, stop.lon], {
      icon: markerIcon(`marker--stop${wet}`, String(Number(stop.number))),
      title: `Stop ${stop.number}: ${stop.name}, ${stop.arrive}`, // Leaflet sets this as text
      riseOnHover: true,
    }).addTo(routeLayer);
    marker.bindTooltip(el("span", {}, `${stop.number}. ${stop.name}`), { direction: "top", offset: [0, -14] });
    marker.bindPopup(() => popupFor(stop));
    marker.on("click", () => selectStop(stop.number, "map"));
    // Leaflet turns Enter into a click; let the space bar do the same.
    marker.getElement()?.addEventListener("keydown", (event) => {
      if (event.key === " ") {
        event.preventDefault();
        marker.fire("click");
        marker.openPopup();
      }
    });
    markers.set(stop.number, marker);
  }

  const points = trip.route.concat(trip.stops.map((s) => [s.lat, s.lon]),
    [[trip.start.lat, trip.start.lon], [trip.end.lat, trip.end.lon]]);
  tripBounds = L.latLngBounds(points);
  map.invalidateSize();
  fitTrip();
  $("map-fit").hidden = false;
}

function flagSvg() {
  return '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true" style="width:14px;height:14px;stroke-width:2.2"><use href="#i-flag"/></svg>';
}

function popupFor(stop) {
  const button = el("button", { class: "popup__link", type: "button" }, "See this stop in the plan");
  button.addEventListener("click", () => {
    const item = document.querySelector(`[data-stop="${stop.number}"]`);
    if (item) {
      item.scrollIntoView({ behavior: "smooth", block: "center" });
      item.querySelector(".tl-select")?.focus({ preventScroll: true });
    }
  });
  return el("div", {},
    el("div", { class: "popup__time" }, `Arrive ${stop.arrive}`),
    el("div", { class: "popup__name" }, `${stop.number}. ${stop.name}`),
    button);
}

/* ---------- Selecting a stop (timeline <-> map) ---------- */

function selectStop(number, from) {
  for (const item of document.querySelectorAll(".tl-item[data-stop]")) {
    const selected = Number(item.dataset.stop) === number;
    item.classList.toggle("is-selected", selected);
    item.querySelector(".tl-select").setAttribute("aria-pressed", String(selected));
  }
  for (const [n, marker] of markers) {
    const node = marker.getElement();
    if (node) node.classList.toggle("is-selected", n === number);
    if (n === number) marker.setZIndexOffset(1000);
    else marker.setZIndexOffset(0);
  }

  const marker = markers.get(number);
  if (from === "list" && marker && map) {
    map.panInside(marker.getLatLng(), { padding: [60, 60] });
  }
  if (from === "map" && WIDE_SCREEN.matches) {
    // On a wide screen the list is beside the map, so bring the stop into view.
    document.querySelector(`[data-stop="${number}"]`)
      ?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

/* ---------- Drawing the itinerary ---------- */

/* The server's weather kinds -> our icon names. */
const WEATHER_ICONS = {
  clear: "sun", "partly-cloudy": "partly-cloudy", cloudy: "cloudy", fog: "fog",
  rain: "rain", storm: "storm", snow: "snow",
};
const weatherIcon = (kind) => icon(WEATHER_ICONS[kind] || "unknown");

function weatherBlock(weather) {
  if (!weather.available) {
    return el("div", { class: "weather weather--none" },
      el("span", { class: "weather__main" }, icon("unknown"), "No forecast"),
      el("span", {}, weather.reason ? `(${weather.reason})` : ""));
  }
  return el("div", { class: "weather" },
    weather.test ? el("span", { class: "test-tag" }, "Test weather") : null,
    el("span", { class: "weather__main" }, weatherIcon(weather.kind),
      `${weather.temperature_c}°C, ${weather.description}`),
    el("span", { class: "weather__extra" }, icon("droplet"),
      el("span", { class: "visually-hidden" }, "Chance of rain "), `${weather.rain_chance_percent}%`),
    el("span", { class: "weather__extra" }, icon("wind"),
      el("span", { class: "visually-hidden" }, "Wind "), `${weather.wind_kmh} km/h`));
}

function rainWarning(weather) {
  if (weather.wet === "storm") {
    return el("p", { class: "rain-warning" }, icon("storm"),
      "Thunderstorms likely here. Stay indoors, and don't stay out in the open.");
  }
  if (weather.wet === "rain") {
    return el("p", { class: "rain-warning" }, icon("rain"),
      "Rain likely here. Pack a raincoat or umbrella.");
  }
  return null;
}

function settingTag(setting) {
  if (setting === "indoor") return el("span", { class: "tag" }, icon("indoor"), "Indoor");
  if (setting === "outdoor") return el("span", { class: "tag" }, icon("outdoor"), "Outdoor");
  if (setting === "both") return el("span", { class: "tag" }, icon("indoor"), "Indoor and outdoor");
  return el("span", { class: "tag" }, icon("unknown"), "Indoor or outdoor not known");
}

function timeCell(text) {
  // "09:15" or "09:15 AEST" (when the zone differs from the start's)
  const [clock, zone] = text.split(" ");
  return el("div", { class: "tl-time" }, el("time", {}, clock), zone ? el("small", {}, zone) : null);
}

function legRow(driveMinutes, parkingMinutes) {
  const parts = [`${duration(driveMinutes)} drive`];
  if (parkingMinutes) parts.push(`${parkingMinutes} min to park`);
  return el("li", { class: "tl-leg", "aria-hidden": "true" },
    el("div", { class: "tl-leg__text" }, icon("car"), parts.join(" · ")));
}

function placeItem(kind, place) {
  const isStart = kind === "start";
  const wet = place.weather.wet ? " is-wet" : "";
  return el("li", { class: `tl-item tl-item--${kind}${wet}` },
    timeCell(place.time),
    el("div", { class: `tl-node tl-node--${kind}` }, isStart ? null : icon("flag")),
    el("div", { class: "tl-body tl-plain" },
      el("h3", { class: "tl-name" }, isStart ? `Leave ${place.label}` : `Arrive at ${place.label}`),
      weatherBlock(place.weather),
      rainWarning(place.weather)));
}

/* The description of a stop has four looks: loading, ready, nothing found and
   not available. */
function storyLoading(stop) {
  return el("div", { class: "story", "data-story": stop.number, "aria-live": "polite", "aria-busy": "true" },
    el("p", { class: "story__status" }, el("span", { class: "spinner", "aria-hidden": "true" }), "Writing description…"),
    el("div", { class: "story__lines", "aria-hidden": "true" }, el("span"), el("span"), el("span")));
}

function fillStory(story, ...content) {
  story.replaceChildren(...content);
  story.setAttribute("aria-busy", "false");
}

const storyNote = (text) => el("p", { class: "story__note" }, text);

function newTabLink(url, text, title) {
  return el("a", { href: safeUrl(url), target: "_blank", rel: "noopener noreferrer", title }, text,
    el("span", { class: "visually-hidden" }, " (opens in a new tab)"));
}

function showDescription(message) {
  const story = states.result.querySelector(`[data-story="${Number(message.stop)}"]`);
  if (!story) return;
  if (!message.found) {
    fillStory(story, storyNote("No travel guide information for this stop."));
    return;
  }
  fillStory(story,
    el("p", { class: "story__text" }, message.text),
    el("p", { class: "story__source" },
      message.quoted ? "Quoted from " : "Written by AI from ",
      newTabLink(message.url, message.source, `${message.page} on ${message.source}`),
      ", ",
      newTabLink("https://creativecommons.org/licenses/by-sa/4.0/", message.licence)));
}

/* Something went wrong with the descriptions. The trip itself stays as it is. */
function descriptionsFailed(reason) {
  const waiting = states.result.querySelectorAll('[data-story][aria-busy="true"]');
  if (!waiting.length) return;
  for (const story of waiting) fillStory(story, storyNote("Description not available right now."));
  states.result.querySelector(".timeline").before(
    el("p", { class: "notice", role: "status" }, icon("info"),
      el("span", {}, el("strong", {}, "Stop descriptions are missing. "), reason,
        " Your times, map and weather still work.")));
}

function stopItem(stop) {
  const wet = stop.weather.wet ? " is-wet" : "";
  const select = el("button", { class: "tl-select", type: "button", "aria-pressed": "false" },
    el("span", { class: "tl-name" }, stop.name),
    el("span", { class: "tl-desc" }, stop.description));
  select.addEventListener("click", () => selectStop(stop.number, "list"));

  const url = safeUrl(stop.url);
  const link = url ? el("a", { href: url, target: "_blank", rel: "noopener noreferrer" },
    `Read more on ${stop.link_name}`, icon("external"),
    el("span", { class: "visually-hidden" }, " (opens in a new tab)")) : null;

  return el("li", { class: `tl-item tl-item--stop${wet}`, "data-stop": stop.number },
    timeCell(stop.arrive),
    el("div", { class: "tl-node", "aria-hidden": "true" }, String(stop.number)),
    el("div", { class: "tl-body" },
      el("h3", { class: "visually-hidden" }, `Stop ${stop.number}: ${stop.name}`),
      select,
      storyLoading(stop),
      el("div", { class: "tags" }, settingTag(stop.setting),
        el("span", { class: "tag" }, icon("clock"), `Stay ${stop.stay_minutes} min, leave ${stop.leave}`),
        el("span", { class: "tag" }, icon("clock"), stop.hours),
        stop.hours_confirmed ? null : el("span", { class: "tag tag--unsure" }, "Hours not confirmed")),
      weatherBlock(stop.weather),
      rainWarning(stop.weather),
      el("div", { "data-suggestion": stop.number }),
      el("div", { class: "tl-meta" },
        el("span", {}, `${stop.distance_from_road_km} km off the main road`),
        link)));
}

/* ---------- Suggestions from the weather agent ---------- */

const testNotice = (kind) => el("p", { class: "test-notice" }, icon("alert"),
  el("span", {}, el("strong", {}, "Test weather. "),
    `The ${kind === "storm" ? "thunderstorms" : "rain"} marked “Test weather” ${kind === "storm" ? "are" : "is"} made up for a demo. This is not a real forecast. `,
    el("a", { href: location.pathname }, "Turn off")));

const SUGGESTION_TITLES = { swap: "swap this stop", keep: "keep this stop", skip: "skip this stop" };

function suggestionButton(text, primary, action) {
  const button = el("button", { class: `button button--small ${primary ? "button--primary" : "button--secondary"}`, type: "button" }, text);
  button.addEventListener("click", action);
  return button;
}

/* The new times a change would give: "11:58 → 12:03" for every time that moves. */
function newTimes(option) {
  if (!option.times.length) return el("p", {}, "No other times change.");
  return el("ul", { class: "new-times" }, option.times.map((time) => el("li", {},
    el("span", {}, time.name),
    el("span", { class: "new-times__clock" },
      time.before ? [el("span", { class: "visually-hidden" }, "from "), time.before,
        el("span", { "aria-hidden": "true" }, " → "), el("span", { class: "visually-hidden" }, " to ")] : "new, ",
      el("strong", {}, time.after)))));
}

/* What a swap or skip changes, before you agree. If you'd be too early for a
   stop, you can choose a later departure. Calls choose(later) when you do. */
function previewBlock(suggestion, choose) {
  const { now, later, arrive_by: arriveBy } = suggestion.preview;
  const times = el("div", { "aria-live": "polite" });
  const show = (isLater) => {
    const option = isLater ? later : now;
    times.replaceChildren(...option.early.map((stop) => el("p", { class: "rain-warning" }, icon("clock"),
      `Too early: you'd reach ${stop.name} at ${stop.arrive}, ${stop.confirmed ? "but it opens at" : "but it probably opens around"} ${stop.opens}.`)),
    newTimes(option));
    choose(isLater);
  };
  const block = el("div", { class: "preview" }, el("p", { class: "preview__title" }, "What changes"));
  if (later) {
    const radio = (isLater, text) => {
      const input = el("input", { type: "radio", name: `leave-${suggestion.id}`, checked: !isLater });
      input.addEventListener("change", () => show(isLater));
      return el("label", {}, input, text);
    };
    block.append(el("fieldset", { class: "leave-options" }, el("legend", {}, "When do you want to leave?"),
      radio(false, `${now.leave}, as planned`), radio(true, `${later.leave}, so you're not too early`)));
  }
  block.append(times);
  if (now.early.length && !later) {
    block.append(el("p", {}, `Leaving later doesn't solve this: you'd arrive after ${arriveBy}, or another stop would be closed by then.`));
  }
  show(false);
  return block;
}

/* Draw one suggestion under its stop. */
function showSuggestion(suggestion) {
  const place = states.result.querySelector(`[data-suggestion="${Number(suggestion.stop)}"]`);
  if (!place || suggestion.used) return;
  if (suggestion.setting !== "unsure") { // the agent may have found out what the map didn't say
    const tags = place.closest(".tl-body").querySelector(".tags");
    tags.firstElementChild.replaceWith(settingTag(suggestion.setting));
  }

  if (kept.has(suggestion.id)) {
    place.replaceChildren(el("p", { class: "suggestion suggestion--kept" }, "You kept this stop. ",
      suggestionLink("Show the suggestion again", () => {
        kept.delete(suggestion.id);
        showSuggestion(suggestion);
        place.querySelector("button")?.focus();
      })));
    return;
  }

  const card = el("div", { class: "suggestion", role: "group", "aria-label": `Suggestion for ${suggestion.stop_name}` },
    el("p", { class: "suggestion__title" }, `Suggestion: ${SUGGESTION_TITLES[suggestion.decision]}`));
  if (suggestion.new_place) {
    const { name, about, setting } = suggestion.new_place;
    card.append(el("p", { class: "suggestion__place" }, "Go to ", el("strong", {}, name), " instead",
      ` (${[about, setting === "both" ? "partly indoor" : "indoor"].filter(Boolean).join(", ")})`));
  }
  card.append(el("p", {}, suggestion.reason));
  if (suggestion.decision !== "keep") {
    const problem = el("p", { class: "field__error", role: "alert", hidden: true });
    let later = false;
    card.append(suggestion.preview
      ? previewBlock(suggestion, (choice) => { later = choice; })
      : el("p", { class: "story__status", "data-waiting": "" }, el("span", { class: "spinner", "aria-hidden": "true" }), "Working out the new times…"));
    const use = suggestionButton("Use this change", true, () =>
      changeTrip("/api/change", { suggestion: suggestion.id, later }, use, problem));
    use.disabled = !suggestion.preview; // first see what changes, then agree
    card.append(
      el("div", { class: "suggestion__buttons" }, use,
        suggestionButton("Keep my stop", false, () => {
          kept.add(suggestion.id);
          showSuggestion(suggestion);
          place.querySelector("button").focus();
        })),
      problem);
  }
  place.replaceChildren(card);
}

function suggestionLink(text, action) {
  const button = el("button", { class: "popup__link", type: "button" }, text);
  button.addEventListener("click", action);
  return button;
}

/* "How the AI decided": every step for every stop the agent looked at. */
function showDecisions(suggestions) {
  const section = $("decisions");
  if (!section) return;
  section.hidden = !suggestions.length;
  section.querySelector(".decisions").replaceChildren(...suggestions.map((s) => el("section", {},
    el("h3", { class: "decisions__stop" }, s.stop_name,
      s.test ? el("span", { class: "test-tag" }, "Test weather") : null),
    el("ol", { class: "decisions__steps" }, s.steps.map((step) =>
      el("li", { class: step.rejected ? "is-rejected" : null }, step.text))))));
}

function setChecking(checking) {
  const status = $("checking");
  if (status) status.hidden = !checking;
}

/* No new times will come for these cards. */
function newTimesFailed() {
  for (const waiting of states.result.querySelectorAll("[data-waiting]")) {
    waiting.replaceWith(el("p", {}, "We couldn't work out the new times, so this change can't be used right now."));
  }
}

function checkFailed(reason) {
  setChecking(false);
  newTimesFailed();
  $("checking")?.after(el("p", { class: "notice", role: "status" }, icon("info"),
    el("span", {}, el("strong", {}, "Some weather suggestions are missing. "), reason,
      " Your trip still works. If a thunderstorm is likely at an outdoor stop, consider skipping it.")));
}

/* "Use this change" or "Undo": the server changes the trip and sends it back.
   Until it does, everything on the page stays as it is. */
async function changeTrip(address, details, button, problem) {
  const buttons = [...document.querySelectorAll(".suggestion .button, .suggestion input, #undo")]
    .filter((b) => !b.disabled);
  const label = button.textContent;
  for (const b of buttons) b.disabled = true;
  button.textContent = "Changing your trip…";
  problem.hidden = true;
  const before = currentRequest;
  const request = new AbortController();
  let changed = false;
  const failed = (message) => {
    problem.textContent = message;
    problem.hidden = false;
  };
  const trip = currentTrip;
  try {
    const response = await fetch(address, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ trip_id: trip.id, ...details }),
      signal: request.signal,
    });
    if (!response.ok) {
      failed(response.status === 404
        ? "The planner no longer remembers this trip. Plan it again to make changes."
        : "The planner isn't answering right now. Your trip hasn't changed.");
      return;
    }
    await readMessages(response, (message) => {
      if (message.type === "change_error") failed(message.message);
      if (message.type === "result") {
        if (currentTrip !== trip) { request.abort(); return; } // another trip was planned
        before?.abort(); // the rest of the old answer is about the old trip
        currentRequest = request;
        changed = true;
        renderTrip(message.trip, address === "/api/undo");
        const changes = $("changes");
        changes.focus({ preventScroll: true });
        changes.scrollIntoView({ behavior: "smooth", block: "center" });
      } else if (changed) followUp(message);
    });
    if (changed) followUpEnded("The planner stopped before they were finished.");
    else if (problem.hidden) failed("The planner stopped. Your trip hasn't changed. Please try again.");
  } catch {
    if (request.signal.aborted) return;
    if (changed) followUpEnded("The connection to the planner was lost.");
    else failed("We couldn't reach the planner. Your trip hasn't changed.");
  } finally {
    if (currentRequest === request) currentRequest = null;
    if (!changed) {
      for (const b of buttons) b.disabled = false;
      button.textContent = label;
    }
  }
}

/* "Your changes", with the Undo button. Also says when a change was undone. */
function changesNotice(trip, undone) {
  if (!trip.changes.length && !undone) return null;
  const content = el("div", {});
  if (undone) content.append(el("p", {}, el("strong", {}, "Undone. "), "Your trip is as it was before that change."));
  if (trip.changes.length) {
    const problem = el("p", { class: "field__error", role: "alert", hidden: true });
    const undo = el("button", { class: "button button--secondary button--small", id: "undo", type: "button" },
      trip.changes.length > 1 ? "Undo last change" : "Undo");
    undo.addEventListener("click", () => changeTrip("/api/undo", { changes: trip.changes.length }, undo, problem));
    content.append(el("strong", {}, "Your changes"),
      el("ul", {}, trip.changes.map((change) => el("li", {}, change))), undo, problem);
  }
  return el("div", { class: "notice", id: "changes", tabindex: "-1" }, icon("check"), content);
}

function renderTrip(trip, undone = false) {
  currentTrip = trip;
  const result = states.result;
  result.replaceChildren();

  const stats = el("dl", { class: "stats" },
    el("div", { class: "stat" }, el("dt", {}, "Distance"), el("dd", {}, `${trip.distance_km} km`)),
    el("div", { class: "stat" }, el("dt", {}, "Driving"), el("dd", {}, duration(trip.drive_minutes))),
    el("div", { class: "stat" }, el("dt", {}, "Whole day"), el("dd", {}, duration(trip.trip_minutes))));

  const placeRow = (label, place) => el("div", { class: "places__row" },
    el("dt", {}, label),
    el("dd", {}, place.address,
      place.approximate ? el("span", { class: "places__approx" }, "Approximate match: the exact address wasn't found.") : null));

  result.append(
    el("div", { class: "summary" },
      el("p", { class: "summary__date" }, `${trip.date_text} · arrive by ${trip.arrive_by} · times in ${trip.timezone}`),
      el("h2", { class: "summary__title" }, trip.start.label, el("span", { class: "arrow" }, " to "), trip.end.label),
      stats,
      el("dl", { class: "places", "aria-label": "Matched addresses" },
        placeRow("From", trip.start), placeRow("To", trip.end),
        el("p", { class: "places__hint" }, "Not the right place? Add the suburb or state and plan again."))));

  if (trip.test_weather) result.append(testNotice(trip.test_weather));
  $("map-test").hidden = !trip.test_weather;
  const changes = changesNotice(trip, undone);
  if (changes) result.append(changes);
  if (trip.note) result.append(el("p", { class: "notice" }, icon("info"), trip.note));
  if (trip.weather_error) {
    result.append(el("p", { class: "notice" }, icon("info"),
      "The weather service didn't answer, so the plan is shown without weather."));
  }
  if (trip.stops_note) result.append(el("p", { class: "notice" }, icon("info"), trip.stops_note));

  if (trip.holidays.length) {
    result.append(el("p", { class: "notice" }, icon("info"),
      `Public holiday: ${trip.holidays.join(", ")}. Some places may be closed or have other hours.`));
  }

  result.append(el("p", { class: "notice", id: "checking", role: "status", hidden: true },
    el("span", { class: "spinner", "aria-hidden": "true" }), "Checking the weather at your stops…"));

  const timeline = el("ol", { class: "timeline", "aria-label": "Itinerary" });
  timeline.append(placeItem("start", trip.start));
  for (const stop of trip.stops) {
    timeline.append(legRow(stop.drive_minutes, stop.parking_minutes), stopItem(stop));
  }
  timeline.append(legRow(trip.last_drive_minutes, 0), placeItem("end", trip.end));
  result.append(timeline);

  result.append(el("details", { class: "how", id: "decisions", hidden: true },
    el("summary", {}, "How the AI decided"),
    el("p", {}, "An AI model running on the planner's own computer looked at the stops with bad weather. It can " +
      "only suggest. Our code checks every suggestion, and only you change the trip."),
    el("div", { class: "decisions" })));

  result.append(el("details", { class: "how" },
    el("summary", {}, "How the times are worked out"),
    el("p", {}, "The driving times are for the real route through every stop, without traffic or breaks. " +
      "Each stop adds 5 minutes to park and 45 minutes to look around."),
    el("p", {}, `${trip.drive_minutes} min driving + ${trip.parking_minutes} min to park + ` +
      `${trip.stop_minutes} min at stops = ${duration(trip.trip_minutes)}. ` +
      `${trip.start.time.split(" ")[0]} + ${duration(trip.trip_minutes)} = ${trip.end.time.split(" ")[0]}.`)));

  for (const suggestion of trip.suggestions) showSuggestion(suggestion);
  showDecisions(trip.suggestions);

  showState("result");
  setOverlay(null);
  drawTrip(trip);
}

/* The messages that follow a trip: suggestions and descriptions. */
function followUp(message) {
  if (message.type === "checking") setChecking(true);
  if (message.type === "checked") setChecking(false);
  if (message.type === "check_error") checkFailed(message.message);
  if (message.type === "suggestion") {
    const known = currentTrip.suggestions.findIndex((s) => s.id === message.suggestion.id);
    if (known < 0) currentTrip.suggestions.push(message.suggestion);
    else currentTrip.suggestions[known] = message.suggestion;
    showSuggestion(message.suggestion);
    showDecisions(currentTrip.suggestions);
  }
  if (message.type === "withdrawn") {
    const gone = currentTrip.suggestions.find((s) => s.id === message.id);
    currentTrip.suggestions = currentTrip.suggestions.filter((s) => s !== gone);
    states.result.querySelector(`[data-suggestion="${Number(gone?.stop)}"]`)?.replaceChildren();
    showDecisions(currentTrip.suggestions);
  }
  if (message.type === "description") showDescription(message);
  if (message.type === "descriptions_error") descriptionsFailed(message.message);
}

/* No more messages will come. Tidy up whatever was still waiting. */
function followUpEnded(reason) {
  if ($("checking") && !$("checking").hidden) checkFailed(reason);
  newTimesFailed();
  descriptionsFailed(reason);
}

/* ---------- Progress ---------- */

function resetSteps() {
  for (const li of $("steps").children) li.className = "";
  $("progress-detail").textContent = "";
}

function showProgress(step, message) {
  const reached = STEP_ORDER.indexOf(step);
  STEP_ORDER.forEach((name, i) => {
    const li = $("steps").querySelector(`[data-step="${name}"]`);
    li.classList.toggle("is-done", i < reached);
    li.classList.toggle("is-active", i === reached);
  });
  $("progress-detail").textContent = message;
}

function showError(message) {
  $("error-message").textContent = message;
  showState("error");
  setOverlay(routeLayer ? null : "Your route will appear here.");
}

/* ---------- Suggestions while typing ---------- */

const TYPING_PAUSE_MS = 400;
const MIN_LETTERS = 3;

/* One box with suggestions. Works with the mouse, a finger and the keyboard
   (arrow keys, Enter, Escape). picked is the chosen place, or null. */
class PlaceBox {
  constructor(name) {
    this.input = $(name);
    this.panel = $(`${name}-suggest`);
    this.note = $(`${name}-note`);
    this.list = $(`${name}-list`);
    this.name = name;
    this.picked = null;
    this.options = [];
    this.active = -1;       // the option the arrow keys are on
    this.timer = null;
    this.request = null;
    this.afterPick = null;  // what to do once a place is chosen, if anything

    this.input.addEventListener("input", () => this.typed());
    this.input.addEventListener("keydown", (event) => this.key(event));
    this.input.addEventListener("blur", () => this.close());
    // Keep the cursor in the box when the list is pressed or scrolled.
    this.panel.addEventListener("mousedown", (event) => event.preventDefault());
    this.list.addEventListener("click", (event) => {
      const option = event.target.closest("[role=option]");
      if (option) this.pick(Number(option.dataset.index));
    });
  }

  typed() {
    this.picked = null;
    this.stop();
    this.close();
    const text = this.input.value.trim();
    if ((text.match(/\p{L}/gu) || []).length < MIN_LETTERS) return;
    this.timer = setTimeout(() => this.search(text), TYPING_PAUSE_MS);
  }

  stop() {
    clearTimeout(this.timer);
    this.request?.abort();
    this.request = null;
  }

  async search(text) {
    const request = new AbortController();
    this.request = request;
    const other = boxes[this.name === "start" ? "destination" : "start"].picked;
    try {
      const response = await fetch("/api/suggest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, near: other && { latitude: other.latitude, longitude: other.longitude } }),
        signal: request.signal,
      });
      if (!response.ok) return;
      const answer = await response.json();
      if (this.request !== request || document.activeElement !== this.input) return;
      if (!answer.available) {
        this.open([], "Suggestions aren't available right now. You can still type a place and plan your trip.");
      } else {
        this.open(answer.options, answer.options.length ? answer.note
          : "No matching places yet. Check the spelling, or keep typing.");
      }
    } catch {
      // A newer search replaced this one, or there's no connection. The trip
      // itself still works without suggestions, so there's nothing to show.
    }
  }

  open(options, note) {
    this.options = options;
    this.active = -1;
    this.note.textContent = note || "";
    this.note.hidden = !note;
    this.list.replaceChildren(...options.map((option, i) =>
      el("li", { class: "suggest__option", role: "option", id: `${this.name}-option-${i}`,
        "data-index": i, "aria-selected": "false" },
      el("span", { class: "suggest__label" }, option.label),
      el("span", { class: "suggest__detail" }, option.detail))));
    this.panel.hidden = false;
    this.panel.scrollTop = 0;
    this.input.setAttribute("aria-expanded", String(options.length > 0));
    this.input.removeAttribute("aria-activedescendant");
  }

  close() {
    this.panel.hidden = true;
    this.input.setAttribute("aria-expanded", "false");
    this.input.removeAttribute("aria-activedescendant");
    this.active = -1;
  }

  /* Reopen the last list, for example after tapping outside it. */
  reopen() {
    if (this.panel.hidden && this.options.length && !this.picked) this.open(this.options, this.note.textContent);
  }

  move(step) {
    const count = this.options.length;
    if (!count) return;
    this.active = this.active < 0 ? (step > 0 ? 0 : count - 1) : (this.active + step + count) % count;
    [...this.list.children].forEach((item, i) => item.setAttribute("aria-selected", String(i === this.active)));
    const item = this.list.children[this.active];
    item.scrollIntoView({ block: "nearest" });
    this.input.setAttribute("aria-activedescendant", item.id);
  }

  key(event) {
    if (event.isComposing) return;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      if (this.panel.hidden) this.reopen();
      this.move(event.key === "ArrowDown" ? 1 : -1);
    } else if (event.key === "Enter" && !this.panel.hidden && this.active >= 0) {
      event.preventDefault(); // choose, and don't send the form yet
      this.pick(this.active);
    } else if (event.key === "Escape" && !this.panel.hidden) {
      event.preventDefault();
      this.close();
    }
  }

  pick(index) {
    const option = this.options[index];
    if (!option) return;
    this.stop();
    this.picked = option;
    this.input.value = [option.label, option.detail].filter(Boolean).join(", ").slice(0, 200);
    this.options = [];
    setFieldError(this.name, "");
    this.close();
    const next = this.afterPick;
    this.afterPick = null;
    if (next) next();
  }

  value() {
    return { text: this.input.value.trim(), picked: this.picked };
  }
}

const boxes = { start: new PlaceBox("start"), destination: new PlaceBox("destination") };

/* A typed place could mean several places, or none. Ask in the form; once
   every question is answered, the trip is planned straight away. */
function askWhichPlace(fields) {
  showState(states.result.childElementCount ? "result" : "empty");
  setOverlay(routeLayer ? null : "Your route will appear here.");
  const names = Object.keys(boxes).filter((name) => fields[name]);
  for (const name of names) setFieldError(name, fields[name].message);

  const askNext = () => {
    const name = names.shift();
    if (!name) { planTrip(); return; }
    const box = boxes[name];
    box.input.focus();
    if (!WIDE_SCREEN.matches) box.input.closest(".field").scrollIntoView({ behavior: "smooth", block: "start" });
    if (fields[name].options.length) {
      box.open(fields[name].options, fields[name].message); // the list covers the error text
      box.afterPick = askNext;
    }
  };
  askNext();
}

/* ---------- The form ---------- */

function setFieldError(name, message) {
  const input = $(name);
  const error = $(`${name}-error`);
  input.setAttribute("aria-invalid", message ? "true" : "false");
  error.textContent = message || "";
  error.hidden = !message;
}

function validate() {
  const problems = {
    start: $("start").value.trim() ? "" : "Enter where you're starting from.",
    destination: $("destination").value.trim() ? "" : "Enter where you're going.",
    date: $("date").value ? "" : "Choose a date.",
    time: $("time").value ? "" : "Choose a departure time.",
    arrive: !$("arrive").value ? "Choose an arrival time."
      : $("arrive").value <= $("time").value ? "This must be later than when you leave." : "",
  };
  let first = null;
  for (const [name, message] of Object.entries(problems)) {
    setFieldError(name, message);
    if (message && !first) first = name;
  }
  if (first) $(first).focus();
  return !first;
}

function setBusy(busy) {
  planButton.setAttribute("aria-busy", String(busy));
  planButton.querySelector(".button__label").textContent = busy ? "Planning…" : "Plan my trip";
}

/* Read an answer line by line as it arrives, and handle each message. */
async function readMessages(response, handle) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
    const lines = buffer.split("\n");
    buffer = lines.pop();
    for (const line of lines) if (line.trim()) handle(JSON.parse(line));
    if (done) break;
  }
}

async function planTrip() {
  if (currentRequest) currentRequest.abort();
  for (const box of Object.values(boxes)) { box.stop(); box.close(); box.afterPick = null; }
  const request = new AbortController();
  currentRequest = request;

  setBusy(true);
  resetSteps();
  showProgress("places", "Starting…");
  showState("loading");
  if (!routeLayer) setOverlay("Planning your route…");
  if (!WIDE_SCREEN.matches) states.loading.scrollIntoView({ behavior: "smooth", block: "start" });

  const body = {
    start: boxes.start.value(),
    destination: boxes.destination.value(),
    date: $("date").value,
    time: $("time").value,
    arrive_by: $("arrive").value,
    test_weather: TEST_WEATHER,
  };

  let finished = false;
  try {
    const response = await fetch("/api/plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: request.signal,
    });
    if (!response.ok) {
      throw new Error(response.status === 422
        ? "Please check the places, date and time, then try again."
        : "The planner isn't answering right now. Please try again in a moment.");
    }

    await readMessages(response, (message) => {
      if (message.type === "progress") showProgress(message.step, message.message);
      else if (message.type === "result") {
        finished = true;
        kept = new Set();
        renderTrip(message.trip);
        setBusy(false); // the trip is ready; suggestions and descriptions still follow
      } else if (message.type === "choose") { finished = true; askWhichPlace(message.fields); }
      else if (message.type === "error") { finished = true; showError(message.message); }
      else if (finished) followUp(message);
    });
    if (!finished) throw new Error("The connection to the planner was lost. Please try again.");
    followUpEnded("The planner stopped before they were finished.");
  } catch (error) {
    if (request.signal.aborted) return; // a newer search replaced this one
    if (finished) { // the trip is on the page already, so keep it
      followUpEnded("The connection to the planner was lost.");
      return;
    }
    showError(error instanceof TypeError
      ? "We couldn't reach the planner. Check your internet connection and try again."
      : error.message);
  } finally {
    if (currentRequest === request) {
      currentRequest = null;
      setBusy(false);
    }
  }
}

/* "Today" and "tomorrow" in Australian eastern time, for the date box. */
function sydneyDate(daysFromToday) {
  const parts = new Intl.DateTimeFormat("en-CA", {
    timeZone: "Australia/Sydney", year: "numeric", month: "2-digit", day: "2-digit",
  }).format(new Date());
  const day = new Date(`${parts}T12:00:00Z`);
  day.setUTCDate(day.getUTCDate() + daysFromToday);
  return day.toISOString().slice(0, 10);
}

function setUpForm() {
  $("date").value = sydneyDate(1);
  $("date").min = sydneyDate(-1);
  for (const name of ["start", "destination", "date", "time", "arrive"]) {
    $(name).addEventListener("input", () => setFieldError(name, ""));
  }
  for (const box of Object.values(boxes)) box.input.addEventListener("click", () => box.reopen());
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (validate()) planTrip();
  });
  $("error-retry").addEventListener("click", () => {
    $("start").focus();
    $("start").scrollIntoView({ behavior: "smooth", block: "center" });
  });
}

if (TEST_WEATHER) form.before(testNotice(TEST_WEATHER));
setUpForm();
setUpMap();
showState("empty");
