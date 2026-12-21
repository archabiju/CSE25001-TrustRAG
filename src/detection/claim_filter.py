"""
Claim filter: sentences that state no checkable fact
====================================================
Answers contain lines that are not claims: code fences and markup, list numbering,
section headings ("Contact IBM Support:") and stock lead-ins ("The key steps are:").
No document entails them, so the detectors score them as unsupported and the answer
gets a false alarm. Each rule below recognises one kind of non-claim; which rules are
enabled is a configuration choice (evaluation/non_claim_filter.py picks them on a
validation split).
"""
import re
from typing import Callable, Dict, Iterable, Optional

_MARKERS = re.compile(r"^\s*(?:[-*•>#]+|\d+[.)])\s*")
_TRAILING_NUMBER = re.compile(r"\s+\d+\.\s*$")
_LEAD_INS = re.compile(
    r"^(?:the key (?:points|steps|differences|features) (?:are|include)|here are|here is|"
    r"in summary|in conclusion|to summarize|keep in mind|note|for example|specifically,? .* states)\b",
    re.IGNORECASE,
)


def _clean(sentence: str) -> str:
    text = sentence.replace("**", "").replace("__", "").strip()
    text = _TRAILING_NUMBER.sub("", text)
    while _MARKERS.match(text):
        text = _MARKERS.sub("", text, count=1)
    return text.strip()


def _words(text: str):
    return re.findall(r"[A-Za-z][A-Za-z'-]*", text)


def is_markup(sentence: str) -> bool:
    """Code fences, XML/HTML lines, or lines with no words at all."""
    text = _clean(sentence)
    return (text.startswith("```") or (text.startswith("<") and text.endswith(">"))
            or not _words(text))


def is_short_heading(sentence: str) -> bool:
    """A label of at most six words ending in a colon, e.g. 'Contact IBM Support:'."""
    text = _clean(sentence)
    return text.endswith(":") and len(_words(text)) <= 6


def is_lead_in(sentence: str) -> bool:
    """A stock phrase that introduces a list, e.g. 'The key steps are: 1.'"""
    text = _clean(sentence)
    return bool(_LEAD_INS.match(text)) and len(_words(text)) <= 10


def is_fragment(sentence: str) -> bool:
    """Two words or fewer once list markers are removed."""
    return len(_words(_clean(sentence))) <= 2


RULES: Dict[str, Callable[[str], bool]] = {
    "markup": is_markup,
    "short_heading": is_short_heading,
    "lead_in": is_lead_in,
    "fragment": is_fragment,
}


def non_claim_rule(sentence: str, enabled: Optional[Iterable[str]] = None) -> Optional[str]:
    """Name of the first enabled rule that marks the sentence as a non-claim, else None."""
    for name in enabled if enabled is not None else RULES:
        if RULES[name](sentence):
            return name
    return None
