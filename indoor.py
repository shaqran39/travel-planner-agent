"""Is a place indoor or outdoor? One short question to the AI model.

OpenStreetMap often doesn't say. judge_setting(place) gives the model only the
guide text about the place, and asks for indoor, outdoor, both or unsure, with the
words that show it. Our code checks that those words are really in the text. If
they aren't, it asks once more, and then settles for "unsure".

Answers are saved in indoor_answers.json, so each place is only judged once.
"""

import json
import re
import time
from pathlib import Path

import requests

from describe import WRITING_MODEL, find_guide_text
from guides import OLLAMA_URL, GuideError
from stops import _load, _save

SAVED_FILE = Path(__file__).parent / "indoor_answers.json"
KEEP_DAYS = 30
JUDGE_VERSION = 1    # raise this after changing the question or the checks
MIN_QUOTE_WORDS = 2
# The same num_ctx as the agent, or Ollama would load the model again.
MODEL_OPTIONS = {"num_ctx": 4096, "num_predict": 250, "temperature": 0}

QUESTION = """Here is a travel guide text about one place:
\"\"\"
{text}
\"\"\"

On a rainy day, can visitors spend their visit inside, under a roof?
1. inside_quote: copy the few words that show visitors can go inside a building or \
structure (such as rooms, displays, a shop or stairs inside). Leave it empty if the text \
doesn't show that.
2. outside_quote: copy the few words that show visitors are in the open air (such as \
gardens, walks, a lookout or ruins). Leave it empty if the text doesn't show that.
3. answer: "indoor" if there is only an inside_quote, "outdoor" if there is only an \
outside_quote, "both" if there are two, "unsure" if there is none.
Use only this text. Don't guess from the name or from what you know."""

ANSWER_FORMAT = {
    "type": "object",
    "properties": {
        "inside_quote": {"type": "string"}, "outside_quote": {"type": "string"},
        "answer": {"type": "string", "enum": ["indoor", "outdoor", "both", "unsure"]},
    },
    "required": ["inside_quote", "outside_quote", "answer"],
}


def _plain(text):
    return " ".join(re.findall(r"[^\W_]+", re.sub(r"['’‘]", "", text.lower())))


def _ask(text, problem=None):
    question = QUESTION.format(text=text)
    if problem:
        question += f"\n\nYour earlier answer was wrong: {problem}. Try again."
    try:
        response = requests.post(f"{OLLAMA_URL}/api/chat", timeout=300, json={
            "model": WRITING_MODEL, "think": False, "stream": False, "keep_alive": "5m",
            "options": MODEL_OPTIONS, "format": ANSWER_FORMAT,
            "messages": [{"role": "user", "content": question}]})
    except requests.RequestException as error:
        raise GuideError("Ollama didn't answer. Check that it is running.") from error
    if response.status_code == 404:
        raise GuideError(f"The AI model is missing. Run: ollama pull {WRITING_MODEL}")
    if not response.ok:
        raise GuideError(f"Ollama said: {response.text.strip()}")
    try:
        return json.loads(response.json()["message"]["content"])
    except ValueError:  # it was cut off
        return {}


def find_problem(answer, text):
    """What is wrong with an answer, or None. The quotes must be in the text,
    and there must be a quote for exactly what the answer claims."""
    if answer.get("answer") not in ("indoor", "outdoor", "both", "unsure"):
        return "the answer was incomplete"
    given = {}
    for side in ("inside", "outside"):
        quote = _plain(answer.get(f"{side}_quote") or "")
        given[side] = bool(quote)
        if quote and (len(quote.split()) < MIN_QUOTE_WORDS
                      or f" {quote} " not in f" {_plain(text)} "):
            return f"the {side}_quote is not copied exactly from the text"
    needed = {"inside": answer["answer"] in ("indoor", "both"),
              "outside": answer["answer"] in ("outdoor", "both")}
    if given != needed:
        return f'the quotes don\'t fit the answer "{answer["answer"]}"'
    return None


def judge_text(text):
    """Judge one guide text. Returns a dict: setting, inside_quote,
    outside_quote and rejected (a list of what was wrong with earlier tries)."""
    rejected = []
    for _ in range(2):
        answer = _ask(text, rejected[-1] if rejected else None)
        problem = find_problem(answer, text)
        if problem is None:
            return {"setting": answer["answer"], "inside_quote": answer["inside_quote"],
                    "outside_quote": answer["outside_quote"], "rejected": rejected}
        rejected.append(problem)
    return {"setting": "unsure", "inside_quote": "", "outside_quote": "", "rejected": rejected}


def judge_setting(place):
    """Judge a place from stops.py. Returns the dict of judge_text plus "source"
    and "url". Without any guide text it is "unsure", and the AI isn't asked."""
    source = find_guide_text(place)
    if source is None:
        return {"setting": "unsure", "inside_quote": "", "outside_quote": "", "rejected": [],
                "source": None, "url": None}
    key = f"{place['name']}|{place['latitude']:.4f},{place['longitude']:.4f}"
    saved = _load(SAVED_FILE).get(key)
    # A changed guide text needs a new answer.
    if (saved and saved["model"] == WRITING_MODEL and saved["version"] == JUDGE_VERSION
            and saved["text"] == source["text"]
            and time.time() - saved["saved_at"] < KEEP_DAYS * 24 * 3600):
        return saved["result"]
    result = {**judge_text(source["text"]), "source": source["source"], "url": source["url"]}
    _save(SAVED_FILE, {**_load(SAVED_FILE), key: {
        "saved_at": time.time(), "model": WRITING_MODEL, "version": JUDGE_VERSION,
        "text": source["text"], "result": result}})
    return result
