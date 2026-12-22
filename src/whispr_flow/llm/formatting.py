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


# "First, ... Second, ... Finally, ..." at the start of a clause.
_ORDINALS = [
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
]
_COUNTED = re.compile(
    r"(?:^|(?<=[.,;:!?])\s+)(?:(?:and|then|so|okay|ok|well)[, ]+)*"
    rf"({'|'.join(_ORDINALS)}|last|final)(?:ly)?(?: of all| off)?\b(?P<comma>,)?\s+",
    re.I,
)
_INTRODUCES_TWO = re.compile(r"\b(?:two|2|a couple(?: of)?)\s+(?:\w+\s+)?\w+s\b", re.I)
_SENTENCE_BREAK = re.compile(
    r"(?<=[.?!])(?<!\bMr\.)(?<!\bMs\.)(?<!\bDr\.)(?<!\bMrs\.)(?<!\bvs\.)(?<!\bSt\.)"
    r"(?<!\be\.g\.)(?<!\bi\.e\.)\s+(?=[\"'\u201c(]*[A-Z0-9])"
)


def sentences(text: str) -> list[str]:
    return [part for part in _SENTENCE_BREAK.split(text.strip()) if part]


def _counted_items(text: str) -> tuple[list[tuple[str, str]], str] | None:
    """Find items the speaker counted off, and any sentences after the last item."""
    cues = []
    for match in _COUNTED.finditer(text):
        word = match[1].lower()
        closes = word in {"last", "final"} and len(cues) >= 2
        if closes or (len(cues) < len(_ORDINALS) and word == _ORDINALS[len(cues)]):
            cues.append(match)
            if closes:
                break
    if len(cues) < 2:
        return None
    intro = text[: cues[0].start()].strip(" ,.;:")
    if len(cues) == 2 and not _INTRODUCES_TWO.search(intro):
        return None
    ends = [cue.start() for cue in cues[1:]] + [len(text)]
    items = [text[cue.end() : end].strip(" ,;:") for cue, end in zip(cues, ends, strict=True)]
    items = [re.sub(r"[,;]?\s+(?:and|then)$", "", item) for item in items]
    # "First place ... second place" and "the first, second and third" are ordinary prose.
    openings = {item.split()[0].lower() for item in items if item}
    if any(len(item.split()) < 2 for item in items) or (
        len(openings) == 1 and not all(cue["comma"] for cue in cues)
    ):
        return None
    tail = ""
    last = sentences(items[-1])
    if len(last) > 1 and all(len(sentences(item)) == 1 for item in items[:-1]):
        items[-1], tail = last[0], " ".join(last[1:])
    found = [("", intro)] if intro else []
    return found + [(f"{i}. ", item) for i, item in enumerate(items, 1)], tail


# A rising voice only makes a question if the words could be one too.
_LEAD = re.compile(
    r"(?:(?:so|and|but|or|oh|ok|okay|hey|well|then|also|wait|no|yeah|yes|right)\b[, ]*)+", re.I
)
_NOT_ASKED = re.compile(
    r"(?:i|i'\w+|let's|lets|thanks|thank|please|sorry|welcome|congrats|congratulations|"
    r"we'll|we (?:need|should|must|have to|want|will)|my|"
    r"add|ask|book|bring|build|buy|call|cancel|change|check|clean|click|close|commit|compare|"
    r"copy|create|delete|deploy|do|don't|download|draft|drop|edit|email|explain|find|finish|fix|"
    r"forget|get|give|go|grab|have|help|install|keep|leave|let|look|make|merge|move|open|pick|"
    r"pull|push|put|read|rebuild|remember|remind|remove|rename|replace|reply|restart|review|"
    r"revert|rewrite|run|save|say|schedule|send|set|share|show|start|stop|switch|take|talk|tell|"
    r"test|try|turn|undo|update|upload|use|wait|write)\b",
    re.I,
)
_UNFINISHED = re.compile(
    r"\b(?:a|an|the|and|or|but|because|to|of|for|with|if|could|would|should|can|will|is|are)$", re.I
)
_CLOCK = re.compile(r"\b[ap]\.m\.$", re.I)


def could_be_question(text: str) -> bool:
    """Check that the last sentence reads as a statement the listener could confirm."""
    line = text.rstrip().rpartition("\n")[2]
    if (
        not line
        or re.match(r"(?:-|\d+\.) ", line)
        or line.endswith(("...", "\u2026", '"', "\u201d"))
    ):
        return False
    last = sentences(line)[-1].replace("\u2019", "'").strip('"\u201c\u201d ')
    if last[-1] in "?!:;,":
        return False
    words = _LEAD.sub("", last.rstrip("."), count=1) if _LEAD.match(last) else last.rstrip(".")
    if len(words.split()) > 15 or _UNFINISHED.search(words):
        return False
    return not _NOT_ASKED.match(words)


def as_question(text: str) -> str:
    text = text.rstrip()
    return (text if _CLOCK.search(text) else text.rstrip(".")) + "?"


def ends_with_spoken_mark(text: str) -> bool:
    """Saying "period" settles it, whatever the voice does."""
    matches = list(_PUNCTUATION.finditer(text))
    return bool(matches) and not text[matches[-1].end() :].strip(" .,!?")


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


def format_dictation(text: str, clean: Callable[[str], str], *, automatic: bool = False) -> str:
    """Keep explicit layout outside the language model and preserve standalone breaks.

    With automatic layout, items counted off in ordinary speech also become a list.
    """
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
        tail = ""
        counted = _counted_items(part) if automatic and not items else None
        if counted:
            items, tail = counted
        if items:
            # Keep list markers out of the model. It can otherwise merge or omit items.
            lines = []
            for prefix, item in items:
                item = _clean_piece(item, clean)
                if not prefix:  # list heading
                    lines.append(item.rstrip(".:") + ":")
                else:
                    if len(sentences(item)) == 1:
                        item = item.removesuffix(".")
                    if counted and item.split()[0].islower():
                        item = item[0].upper() + item[1:]
                    lines.append(prefix + item)
            if tail:
                lines.append("\n" + _clean_piece(tail, clean))
            output.append("\n".join(lines))
        else:
            output.append(_clean_piece(part, clean))
    return "".join(output)
