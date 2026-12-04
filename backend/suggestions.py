"""Curated suggestions for each emotional pattern, and the crisis-language check."""

import re
from typing import Any

from shared_data import read_json

# How many of the top patterns get a suggestion. More than two tends to overwhelm.
MAX_SUGGESTIONS = 2


def plain_name(pattern_name: str) -> str:
    """'😨 Fear response' -> 'Fear response' (strip the leading emoji)."""
    return re.sub(r"^[^A-Za-z]+", "", pattern_name).strip()


def load_library() -> dict[str, Any]:
    """Load and sanity-check shared/suggestions.json. Fails loudly at startup if it's broken."""
    library = read_json("suggestions.json")
    for key in ("labels", "crisis"):
        if key not in library:
            raise ValueError(f"suggestions.json is missing the '{key}' section")
    return library


def suggestions_for(patterns: list[dict], library: dict[str, Any], limit: int = MAX_SUGGESTIONS) -> list[dict]:
    """Suggestions for the highest-scoring patterns, in score order."""
    results = []
    for pattern in patterns:
        name = plain_name(pattern["name"])
        entry = library["labels"].get(name)
        if entry is None:
            continue
        results.append({
            "pattern": name,
            "question": entry["question"],
            "practice": entry["practice"],
            "based_on": entry["based_on"],
            "learn_more": entry["learn_more"],
        })
        if len(results) == limit:
            break
    return results


# Phrases that suggest the person may be at risk, from shared/crisis_patterns.json
# (the web page's in-browser engine uses the same list). Deliberately broad:
# showing crisis resources to someone who didn't need them costs little,
# missing someone who did costs a lot. A keyword list will still miss indirect
# wording; a model-based check is a planned improvement.
_CRISIS_PATTERNS = read_json("crisis_patterns.json")["patterns"]
_CRISIS_RE = re.compile("|".join(_CRISIS_PATTERNS), re.IGNORECASE)


def mentions_crisis(text: str) -> bool:
    normalized = text.replace("’", "'").replace("‘", "'")
    normalized = re.sub(r"\s+", " ", normalized)
    return bool(_CRISIS_RE.search(normalized))
