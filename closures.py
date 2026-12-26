"""Spot places that are closed for good or not open to visitors.

Only the rules are here; stops.py and guides.py fetch the texts. The hard part is
that pages often mention something else that closed: a rail museum's page says
when the old depot closed, and a listing can mention a private studio next door.
So a sentence only counts if the place itself is what it's about.

A ruin or an old ironworks can be "closed" or "demolished" and still be nice to
visit. Such words only count for places that need to be open: VENUES.
"""

import re
from datetime import date

import mwparserfromhell

VENUES = {"Museum", "Art gallery", "Zoo", "Theme park"}

# Wikidata: "state of use" (P5817). The first group means nobody can get in.
NOT_OPEN_STATES = {"Q55570340": "closed to the public", "Q104664889": "permanently closed",
                   "Q55653430": "closed for a long time"}
NOT_USED_STATES = {"Q11639308": "decommissioned", "Q63065035": "abandoned",
                   "Q56651571": "out of service"}
CLOSING_DATES = {"P3999": "closed", "P576": "ended"}  # date of closure, date it ended

# What a page may call the place instead of its name.
PLACE_NOUNS = {"museum", "gallery", "zoo", "park", "garden", "gardens", "house", "homestead",
               "mansion", "cottage", "tower", "centre", "center", "station", "church", "mill",
               "mine", "gaol", "theatre", "winery", "farm", "island", "reserve", "lookout",
               "fort", "tunnel", "building", "castle", "observatory", "aquarium", "bridge"}
KIND_NOUNS = {"Museum": {"museum"}, "Art gallery": {"gallery"}, "Zoo": {"zoo", "park"},
              "Theme park": {"park"}}

_HOW = r"(?:(?:now|currently|generally|usually|mostly|still|also|permanently|indefinitely)\s+)*"
_PUBLIC = r"(?:the )?(?:general )?(?:public|visitors)"
# "is not open to the public", "has been closed permanently", "remains closed to visitors"
NOT_OPEN = (rf"(?:is|are|has|have|remains?)\s+{_HOW}(?:"
            rf"not\s+(?:been\s+)?{_HOW}(?:open|accessible)\s+to\s+{_PUBLIC}"
            rf"|no longer\s+(?:open|accessible)\b"
            rf"|(?:been\s+)?{_HOW}closed\s+(?:to\s+{_PUBLIC}|permanently|indefinitely|for good)"
            rf"|(?:been\s+)?permanently\s+closed)")
# "closed permanently in 2019", "closed its doors", "has closed down"
SHUT = (r"(?:has\s+|have\s+|was\s+|were\s+)?(?:permanently\s+closed|closed\s+(?:permanently|"
        r"its doors|down|for good))")
# Closed only sometimes, or only a part of it.
NOT_ALWAYS = re.compile(r"\b(temporar\w+|mondays?|tuesdays?|wednesdays?|thursdays?|fridays?|"
                        r"saturdays?|sundays?|weekends?|weekdays|public holidays?|christmas|winter|"
                        r"night|sunset|parts? of|sections? of|cars|traffic|vehicles)\b", re.I)
REOPENED = re.compile(r"\b(?:has |was |were |later |since |subsequently )*re-?opened\b", re.I)


def _subject(name, kind, allow_it):
    """A pattern for the ways a text can refer to the place."""
    short = re.sub(r"(,.*|\s*\(.*\))$", "", name)
    nouns = (set(re.findall(r"\w+", name.lower())) & PLACE_NOUNS) | KIND_NOUNS.get(kind, set())
    ways = [re.escape(name), re.escape(short)]
    if nouns:
        ways.append(rf"(?:the|this)\s+(?:{'|'.join(sorted(nouns))})")
    if allow_it:
        ways.append("it")
    return rf"(?:the\s+)?(?:{'|'.join(ways)})"


def closed_sentence(text, name, kind, allow_it=True):
    """The sentence in a text that says this place is closed, or None.

    allow_it: also accept sentences about "it". Right for a short text about one
    place, but in a long article "it" can be anything."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    subject = _subject(name, kind, allow_it)
    # Up to one lead-in ("Since 2008,"), the subject, then the claim. Nothing
    # like "which" may come between: "..., which is not open" is about another place.
    between = r"(?:(?!\b(?:which|that|who|where|whose)\b)[^,;:]|,\s+(?:but|and)\b){0,80}?"
    wordings = [NOT_OPEN] + ([SHUT] if kind in VENUES else [])
    patterns = [re.compile(rf"^(?:[^,;:]{{0,60}},\s+)?{subject}\s+{between}\b{claim}", re.I)
                for claim in wordings]
    if allow_it:  # listings often leave out the subject: "Closed to the public."
        patterns.append(re.compile(
            rf"^{_HOW}(?:permanently closed|closed (?:permanently|to {_PUBLIC})|"
            rf"not open to {_PUBLIC}|no longer open)\b", re.I))
    for number, sentence in enumerate(sentences):
        if NOT_ALWAYS.search(sentence):
            continue
        if any(p.search(sentence) for p in patterns):
            if any(REOPENED.search(later) for later in sentences[number:]):
                return None
            return sentence
    return None


def closed_in_wikipedia(wikitext, title, kind):
    """Why a Wikipedia page says the place is closed, or None."""
    if kind in VENUES:
        # Its name must match the kind: "Defunct football venues" says nothing
        # about a museum in the same building.
        defunct = re.search(r"\[\[Category:((?:Defunct|Former|Demolished) [^\]|]*"
                            r"(?:museums|galleries|zoos|amusement parks|theme parks))\b",
                            wikitext, re.I)
        if defunct:
            return f"Wikipedia category: {defunct[1]}"
        # Not "closed = 1986": that is often about an earlier use of the building.
        status = re.search(r"^\s*\|\s*status\s*=\s*\W*((?:permanently )?closed|defunct|demolished)"
                           r"\W*$", wikitext, re.I | re.M)
        if status:
            return f"Wikipedia status: {status[1]}"
    if not re.search(r"clos|not |no longer", wikitext, re.I):
        return None
    wikitext = re.sub(r"<!--.*?-->|<ref[^>]*/>|<ref.*?</ref>", "", wikitext, flags=re.S)
    parts = re.split(r"^==", wikitext, maxsplit=1, flags=re.M)
    for part, allow_it in zip(parts, (True, False)):  # introduction, then the rest
        found = closed_sentence(mwparserfromhell.parse(part).strip_code(), title, kind, allow_it)
        if found:
            return f"Wikipedia: {found}"
    return None


def closed_in_wikidata(claims, kind):
    """Why Wikidata's claims about a place say it is closed, or None."""
    def values(code):
        return [claim["mainsnak"]["datavalue"]["value"] for claim in claims.get(code, [])
                if claim.get("rank") != "deprecated" and "datavalue" in claim["mainsnak"]
                and "P582" not in claim.get("qualifiers", {})]  # P582: no longer true

    states = {**NOT_OPEN_STATES, **(NOT_USED_STATES if kind in VENUES else {})}
    for value in values("P5817"):
        if value.get("id") in states:
            return f"Wikidata: {states[value['id']]}"
    if kind in VENUES:
        for code, word in CLOSING_DATES.items():
            for value in values(code):
                year = int(value["time"][:5])  # "+2008-00-00T00:00:00Z"
                if year <= date.today().year:
                    return f"Wikidata: {word} in {year}"
    return None
