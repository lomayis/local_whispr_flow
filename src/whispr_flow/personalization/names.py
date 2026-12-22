"""Names that cleanup may restore from context, such as Claude heard as "cloud"."""

import re
import unicodedata
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from difflib import SequenceMatcher

from whispr_flow.personalization.context import GENERIC

_MAX_NAMES = 300
_MAX_SOUNDS = 3
_EXTRA_WORDS = 3  # "post gres q l" is PostgreSQL.
# Leave out addresses, paths, long numbers and prose. These go into a local prompt.
_NAME = re.compile(r"(?=.*[^\W\d_])(?!.*\d{4})\w[\w .+#&'\u2019-]{1,47}")
_WORD = re.compile(r"\w+(?:[.'\u2019+#-]\w+)*[+#]*")
_SENTENCE_START = re.compile(r"(?:^|[.?!:]\s+|\n\s*|-\s+)[\"'\u201c(]*$")


def is_name(text: str) -> bool:
    return bool(_NAME.fullmatch(text)) and len(text.split()) <= 4


def collect(pairs: Iterable[tuple[str, str]]) -> dict[str, tuple[str, ...]]:
    """Group (heard, written) pairs by name. Earlier pairs win when there are too many."""
    names: dict[str, tuple[str, ...]] = {}
    for heard, written in pairs:
        if not is_name(written) or (written not in names and len(names) >= _MAX_NAMES):
            continue
        sounds = names.setdefault(written, ())
        heard = heard.lower()
        if (
            heard != written.lower()
            and heard not in sounds
            and len(sounds) < _MAX_SOUNDS
            and is_name(heard)
        ):
            names[written] = (*sounds, heard)
    return names


def prompt(names: Mapping[str, tuple[str, ...]]) -> str:
    """Pass only relevant names. A long list makes a small model worse at everything else."""
    if not names:
        return ""
    lines = "\n".join(
        f"- {name}" + (f" (heard as {', '.join(sounds)})" if sounds else "")
        for name, sounds in names.items()
    )
    return f"""
Names this speaker uses:
{lines}
Speech recognition can mishear them. First decide what each similar-sounding word means here.
If the sentence is about that person, app or tool, or speaks to it, write the listed name.
If the word makes sense with its ordinary meaning, keep it. Never add a name that was not spoken."""


def _letters(text: str) -> str:
    """Compare letters only, treating an accented letter as its plain form."""
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKD", text.casefold()))


def _consonants(text: str) -> str:
    """A rough English sound key. "Cooda" and CUDA match, as do "versel" and Vercel."""
    text = re.sub(r"c(?=[eiy])", "s", _letters(text)).replace("ph", "f")
    text = re.sub(r"[aeiouwhy]", "", text.replace("x", "ks"))
    return re.sub(r"(.)\1+", r"\1", text.translate(str.maketrans("cqzv", "kksf")))


class _Sound:
    """Compare many heard phrases with one name. Spelling must be close, or the consonants equal."""

    def __init__(self, name: str) -> None:
        self.key = _consonants(name)
        self.matcher = SequenceMatcher(None, "", _letters(name), autojunk=False)

    def likeness(self, letters: str, key: str) -> float:
        """Return 0 unless the phrase could be this name. Try the cheap checks first."""
        need = 0.4 if len(key) > 1 and key == self.key else 0.65
        size = len(self.matcher.b)
        if not letters or not size or 2 * min(len(letters), size) < need * (len(letters) + size):
            return 0.0
        self.matcher.set_seq1(letters)
        if self.matcher.quick_ratio() < need:
            return 0.0
        ratio = self.matcher.ratio()
        return ratio if ratio >= need else 0.0


def sounds_alike(heard: str, written: str) -> bool:
    return _Sound(written).likeness(_letters(heard), _consonants(heard)) > 0


@dataclass(frozen=True)
class _Phrase:
    start: int
    end: int
    size: int
    text: str
    letters: str
    key: str


def _phrases(raw: str, longest: int) -> list[_Phrase]:
    words = list(_WORD.finditer(raw))
    phrases = []
    for i, first in enumerate(words):
        for size, last in enumerate(words[i : i + longest], 1):
            text = raw[first.start() : last.end()]
            phrases.append(
                _Phrase(
                    first.start(), last.end(), size, text.lower(), _letters(text), _consonants(text)
                )
            )
    return phrases


def _source(phrases: list[_Phrase], name: str, sounds: tuple[str, ...]) -> _Phrase | None:
    """Find the words most likely to be this name. A known mishearing always wins."""
    sound = _Sound(name)
    longest = len(name.split()) + _EXTRA_WORDS
    best = None
    score = 0.0
    for phrase in phrases:
        if phrase.text in sounds:
            return phrase
        if phrase.size <= longest:
            likeness = sound.likeness(phrase.letters, phrase.key)
            if likeness > score:
                best, score = phrase, likeness
    return best


def relevant(raw: str, names: Mapping[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
    """Choose the names that sound like something in this transcript."""
    if not names:
        return {}
    phrases = _phrases(raw, max(len(name.split()) for name in names) + _EXTRA_WORDS)
    return {name: sounds for name, sounds in names.items() if _source(phrases, name, sounds)}


def restored(raw: str, cleaned: str, names: Mapping[str, tuple[str, ...]]) -> str | None:
    """Put each name the model wrote back into the raw text, or return None if it made one up.

    The result lets the other safety checks compare like with like.
    """
    for name in sorted(names, key=len, reverse=True):
        pattern = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)")
        if not pattern.search(cleaned):
            continue
        cleaned = pattern.sub(" ", cleaned)  # "Claude Code" does not also count as "Claude".
        if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", raw, re.I):
            continue
        source = _source(_phrases(raw, len(name.split()) + _EXTRA_WORDS), name, names[name])
        if source is None:
            return None
        raw = raw[: source.start] + name + raw[source.end :]
    return raw


def fixed_names(original: str, edited: str, known: Collection[str] = ()) -> list[tuple[str, str]]:
    """Find corrected names as (heard, written). Skip grammar fixes and rewrites.

    A capital at the start of a sentence says nothing about whether a word is a name,
    so a single word there only counts when it is already known.
    """
    left, right = (list(_WORD.finditer(text)) for text in (original, edited))
    blocks = SequenceMatcher(
        None, [w[0] for w in left], [w[0] for w in right], autojunk=False
    ).get_opcodes()

    def starts_sentence(k: int) -> bool:
        return bool(_SENTENCE_START.search(edited[: right[k].start()]))

    def continues(k: int) -> bool:
        """Check that words k and k + 1 sit side by side as parts of one capitalized name."""
        return (
            right[k][0][0].isupper()
            and right[k + 1][0][0].isupper()
            and edited[right[k].end() : right[k + 1].start()] == " "
        )

    found = []
    for tag, i, j, k, m in blocks:
        if tag != "replace":
            continue
        # Learn all of "Claude Code", even if only "Cloud" changed.
        while m < len(right) and j < len(left) and m - k < 3 and continues(m - 1):
            j, m = j + 1, m + 1
        while k and i and m - k < 3 and continues(k - 1) and not starts_sentence(k - 1):
            i, k = i - 1, k - 1
        if j - i > 4 or m - k > 3:
            continue
        spans = [(original, left[i].start(), left[j - 1].end())]
        spans.append((edited, right[k].start(), right[m - 1].end()))
        if any(set(t[max(0, a - 1) : a] + t[b : b + 1]) & set("@/\\:_#=") for t, a, b in spans):
            continue
        heard, written = (text[a:b] for text, a, b in spans)
        if not is_name(written) or not is_name(heard) or written.lower() in GENERIC:
            continue
        if re.match(r"I['\u2019]", written):
            continue
        capitalized = written[0].isupper() and not starts_sentence(k)
        if not (written in known or capitalized or any(c.isupper() for c in written[1:])):
            continue
        if sounds_alike(heard, written) and (heard.lower(), written) not in found:
            found.append((heard.lower(), written))
    return found
