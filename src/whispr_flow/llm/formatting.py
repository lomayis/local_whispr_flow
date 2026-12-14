"""Explicit English dictation commands that also work without Ollama."""

import re
from collections.abc import Callable

_ENTER_SUFFIX = re.compile(r"(?<!\w)press enter[.!?]*\s*$", re.I)
_BREAK = re.compile(r"(?<!a )(?<!the )\b(new paragraph|new line|next line)\b", re.I)
_FILLER = re.compile(r"\b(?:um+|uh+|erm+)\b[, ]*", re.I)
_CORRECTION = re.compile(
    r"\b(?:no[, ]+(?:wait|actually|sorry)|(?<!what )i (?:mean|meant)(?! it\b)|"
    r"scratch that|(?:wait|no)[, ]+make that|(?<=[,;.!?] )(?:actually|make that|change that to))\b",
    re.I,
)


def correction_in(text: str) -> re.Match | None:
    """Look for an earlier choice and a replacement, not just a discourse marker."""
    for match in _CORRECTION.finditer(text):
        if text[: match.start()].strip(" ,.-!?") and text[match.end() :].strip(" ,.-!?"):
            return match
    return None


# Resolve simple, unambiguous backtracking even if the cleanup model is offline.
_DAY = r"(?:today|tomorrow|yesterday|(?:mon|tues|wednes|thurs|fri|satur|sun)day)"
_DIGIT = r"(?:one|two|three|four|five|six|seven|eight|nine)"
_TEENS = r"(?:ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)"
_TENS = r"(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
_MINUTES = rf"(?:{_TEENS}|{_TENS}(?:[ -]{_DIGIT})?)"
_VALUE = rf"(?:\d+(?::\d\d)?|(?:{_DIGIT}|{_TEENS})(?: {_MINUTES})?|{_MINUTES})(?: [ap]\.?m\.?)?"
_ORDINAL = (
    r"(?:the )?(?:\d+(?:st|nd|rd|th)|first|second|third|fourth|fifth|sixth|seventh|"
    r"eighth|ninth|tenth|eleventh|twelfth|\w+teenth|twentieth|thirtieth)"
)
_BACKTRACK = [
    re.compile(
        rf"\b{kind}\b[ ,.—-]+(?:{_CORRECTION.pattern}|actually|no,|make that|change that to)"
        rf"[ ,.—-]+(?P<new>{kind})\b",
        re.I,
    )
    for kind in (_DAY, _VALUE, _ORDINAL)
]
_MARKS = {
    "comma": ",",
    "question mark": "?",
    "exclamation point": "!",
    "exclamation mark": "!",
    "semicolon": ";",
    "colon": ":",
    "full stop": ".",
    "period": ".",
}
_PUNCTUATION = re.compile(
    r"(?<!\w)(?<!a )(?<!the )(?<!this )(?<!time )(?<!trial )(?<!pay )(?<!grace )("
    + "|".join(_MARKS)
    + r")\b(?![-\w])",
    re.I,
)
_BULLET = re.compile(r"\bbullet point\b", re.I)
_NUMBERS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
_NUMBER = re.compile(
    r"\b(number )?(10|[1-9]|" + "|".join(_NUMBERS) + r")\b((?(1)[.),]?|[.)]?))(?=\s)", re.I
)


def split_enter(text: str) -> tuple[str, bool]:
    """Only an explicit command in the original transcript may send a key."""
    match = _ENTER_SUFFIX.search(text)
    if not match:
        return text, False
    return text[: match.start()].rstrip(" ,"), True


def _clean_piece(text: str, clean: Callable[[str], str]) -> str:
    """Clean the prose while honoring an explicitly dictated final mark."""
    if not _PUNCTUATION.search(text):
        return clean(text)
    text = _PUNCTUATION.sub(lambda m: _MARKS[m[1].lower()], text)
    text = re.sub(r"[,.:;!?]?\s+([,.:;!?])", r"\1", text)
    text = re.sub(r"([!?.,:;])[.,](?=\s|$)", r"\1", text)
    result = clean(text)
    if text[-1] in ",.:;!?":
        return result.rstrip(",.:;!?") + text[-1]
    return result


def _list_items(text: str) -> list[tuple[str, str]] | None:
    """Require repeated bullet cues or an ordered sequence starting at one."""
    matches = list(_BULLET.finditer(text))
    if len(matches) == 1 and matches[0].start() > 0:
        return None
    numbered = not matches
    if numbered:
        for match in _NUMBER.finditer(text):
            word = match[2].lower()
            n = int(word) if word.isdigit() else _NUMBERS.index(word) + 1
            if n == len(matches) + 1:
                matches.append(match)
        if len(matches) < 2:
            return None
        # Ordinary numbers in prose ("one day ... two weeks") are not a list.
        if not all(m[1] or m[3] for m in matches) and not (
            len(matches) >= 3
            and (matches[0].start() == 0 or "list" in text[: matches[0].start()].lower())
        ):
            return None
    items = []
    prefix = text[: matches[0].start()].strip(" ,.:")
    if prefix:
        items.append(("", prefix))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        item = text[match.end() : end].strip(" ,.:")
        if not item:
            return None
        items.append((f"{index + 1}. " if numbered else "- ", item))
    return items


def format_dictation(text: str, clean: Callable[[str], str]) -> str:
    """Keep explicit layout outside the language model and preserve standalone breaks."""
    output = []
    for part in _BREAK.split(text):
        if _BREAK.fullmatch(part):
            output.append("\n\n" if part.lower() == "new paragraph" else "\n")
            continue
        part = _FILLER.sub("", part.strip()).strip(" ,")
        part = re.sub(r"^[.!?]+ +", "", part)
        if output and output[-1].startswith("\n"):
            part = part.lstrip(".,:;! ")
        if not part.strip(".!?"):
            continue
        for correction in _BACKTRACK:
            part = correction.sub(r"\g<new>", part)
        items = _list_items(part)
        if items:
            # Keep list markers out of the model. It can otherwise merge or omit items.
            lines = []
            for prefix, item in items:
                item = _clean_piece(item, clean)
                if not prefix:  # list heading
                    lines.append(item.rstrip(".:") + ":")
                else:
                    lines.append(prefix + item.removesuffix("."))
            output.append("\n".join(lines))
        else:
            output.append(_clean_piece(part, clean))
    return "".join(output)
