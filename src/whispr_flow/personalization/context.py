"""Spelling and insertion rules for the current dictation only."""

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from whispr_flow.personalization.projects import aliases

_TOKEN = re.compile(r"[\w'-]+(?:\.[\w-]+)*")
_NAME = re.compile(r"(?<![\w@.])[A-Z][a-zA-Z]{3,31}(?![\w@]|\.\w)")
GENERIC = set(
    (
        "About After Also Browser Chrome Code Document Editor File "
        "First Friday Google Hello Here Home Just Last Microsoft "
        "Monday Note Notes Open Please Reply Saturday Send Slack "
        "Sunday Team Test Text Thanks That The There This Thursday "
        "Tuesday Untitled View Wednesday What When Where Which Window Will With Your"
    )
    .lower()
    .split()
)


def _similar(a: str, b: str) -> float:
    return SequenceMatcher(None, a.casefold(), b.casefold()).ratio()


def nearby_terms(spoken: str, nearby: str) -> dict[str, str]:
    """Use nearby names as spelling evidence. Never forward field contents to a model."""
    candidates = {n for n in _NAME.findall(nearby) if n.lower() not in GENERIC}
    suggestions = {}
    for word in _NAME.findall(spoken):
        if word.lower() in GENERIC or len(word) < 5:
            continue
        matches = [
            n
            for n in candidates
            if n[0] == word[0] and abs(len(n) - len(word)) <= 2 and _similar(n, word) >= 0.8
        ]
        if len(matches) == 1:
            suggestions[word.lower()] = matches[0]
    for name in candidates:
        if name.isupper() or re.search(r"[a-z][A-Z]", name):
            for alias in aliases(name):
                suggestions[alias] = name
    return suggestions


def substitute(text: str, terms: dict[str, str]) -> str:
    """Look up bounded phrases, avoiding a huge regex for large codebases."""
    if not terms:
        return text
    words = list(_TOKEN.finditer(text))
    result = []
    cursor = 0
    i = 0
    while i < len(words):
        start = words[i].start()
        for j in range(min(i + 9, len(words)), i, -1):
            end = words[j - 1].end()
            if end - start > 90:
                continue
            value = terms.get(text[start:end].lower())
            if value is None:
                continue
            if (start and text[start - 1] in "/@") or text[end : end + 1] in ("/", "@"):
                continue
            result.extend((text[cursor:start], value))
            cursor = end
            i = j
            break
        else:
            i += 1
    return "".join([*result, text[cursor:]])


@dataclass(frozen=True)
class Context:
    project: dict[str, str] = field(default_factory=dict)
    words: dict[str, str] = field(default_factory=dict)
    snippets: dict[str, str] = field(default_factory=dict)
    variables: dict[str, str] = field(default_factory=dict)
    names: dict[str, tuple[str, ...]] = field(default_factory=dict)
    nearby: str = ""

    def correct(self, text: str) -> str:
        # Manual and learned vocabulary override guesses and project aliases.
        hints = nearby_terms(text, self.nearby) if self.nearby else {}
        terms = {**self.project, **hints, **self.words}
        # A single pass allows "get api key" to beat "API". Keep a literal fallback
        # for punctuation (e.g. "C++") and unusually long manual phrases.
        special = [
            k
            for k in self.words
            if k
            and (
                len(k) > 90 or len(_TOKEN.findall(k)) > 9 or not re.fullmatch(r"[\w'. -]*[\w'-]", k)
            )
        ]
        if not special:
            return substitute(text, terms)
        keys = "|".join(re.escape(k) for k in sorted(special, key=len, reverse=True))
        out = []
        cursor = 0
        for m in re.finditer(rf"(?<![\w/@.])(?:{keys})(?![\w/@]|\.\w)", text, re.I):
            out.extend(
                (substitute(text[cursor : m.start()], terms), self.words.get(m[0].lower(), m[0]))
            )
            cursor = m.end()
        return "".join([*out, substitute(text[cursor:], terms)])


def at_cursor(text: str, before: str, after: str, *, literal: bool = False) -> str:
    """Honor punctuation, existing whitespace and sentences on either side of the caret."""
    if not text or not text.strip():
        return text
    previous = before.rstrip(" \t")
    following = after.lstrip(" \t")
    if not literal:
        # Only uncapitalize likely sentence starters. Preserve proper names and 'I'.
        if (
            previous
            and previous[-1] not in ".?!\n\r:"
            and re.match(
                r"(?:A|An|The|This|That|These|Those|We|It|They|You|He|She|And|But|So|Or|For|To|With|Please|Can|Could|Would|Will|Is|Are|Have|When|How|Where|What|Why)\b",
                text,
            )
        ):
            text = text[0].lower() + text[1:]
        if following and (following[0] in ",.;:!?)" or following[0].islower()):
            text = text.removesuffix(".")
    if (
        text
        and before
        and not before[-1].isspace()
        and before[-1] not in "([{/@#-_“"
        and text[0] not in ".,;:!?)]}\u2019'"
        and not text[0].isspace()
    ):
        text = " " + text
    if (
        text
        and after
        and after[0].isalnum()
        and not text[-1].isspace()
        and text[-1] not in "([{/@#-_"
    ):
        text += " "
    return text
