"""Curated suggestions for each emotional pattern, and the crisis-language check."""

import json
import re
from pathlib import Path
from typing import Any

LIBRARY_PATH = Path(__file__).resolve().parent / "data" / "suggestions.json"

# How many of the top patterns get a suggestion. More than two tends to overwhelm.
MAX_SUGGESTIONS = 2


def plain_name(pattern_name: str) -> str:
    """'😨 Fear response' -> 'Fear response' (strip the leading emoji)."""
    return re.sub(r"^[^A-Za-z]+", "", pattern_name).strip()


def load_library(path: Path = LIBRARY_PATH) -> dict[str, Any]:
    """Load and sanity-check the suggestion library. Fails loudly at startup if it's broken."""
    library = json.loads(path.read_text(encoding="utf-8"))
    for key in ("labels", "crisis"):
        if key not in library:
            raise ValueError(f"{path.name} is missing the '{key}' section")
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


# Phrases that suggest the person may be at risk. Deliberately broad: showing
# crisis resources to someone who didn't need them costs little, missing
# someone who did costs a lot. A keyword list will still miss indirect wording;
# a model-based check is a planned improvement.
_NOT = r"(?:don'?t|do not|dont)"
_CRISIS_PATTERNS = [
    r"\bkill(?:ing)? my ?self\b",
    r"\bsuicid(?:e|al)\b",
    r"\b(?:end|ending|take|taking) my (?:own )?life\b",
    r"\bend(?:ing)? it all\b",
    r"\b(?:want|wanna|going) to die\b",
    r"\bwanna die\b",
    r"\bwish i (?:was|were) dead\b",
    r"\bbetter off dead\b",
    rf"\b{_NOT} want to (?:live|be alive|exist)\b",
    rf"\b{_NOT} want to be here any ?more\b",
    r"\b(?:no reason|nothing) to live for\b",
    r"\bno reason to live\b",
    r"\b(?:hurt|harm|cut|cutting|hurting|harming) my ?self\b",
    r"\bself[- ]?harm(?:ing)?\b",
    r"\boverdos(?:e|ing)\b",
]
_CRISIS_RE = re.compile("|".join(_CRISIS_PATTERNS), re.IGNORECASE)


def mentions_crisis(text: str) -> bool:
    normalized = text.replace("’", "'").replace("‘", "'")
    normalized = re.sub(r"\s+", " ", normalized)
    return bool(_CRISIS_RE.search(normalized))
