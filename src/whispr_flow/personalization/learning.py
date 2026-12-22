"""Learn conservative spelling corrections from separate successful dictations."""

import fcntl
import os
import re
import tempfile
from collections.abc import Callable, Iterable
from difflib import SequenceMatcher
from pathlib import Path

import yaml

from whispr_flow.config.dictionary import load_dictionary_replacements

# Never store a sentence, a URL, an email address, or a sequence of digits.
_WORD = r"[^\W\d_]+(?:[-'\u2019][^\W\d_]+)*"
_TERM = re.compile(rf"{_WORD}(?: {_WORD}){{0,2}}")
_STOP = set(
    (
        "a an and are as at be by for from he her his i in is it my no not of on or she that "
        "the this to was we with you your can cannot could will would should never yes true "
        "false more less zero one two three four five six seven eight nine ten eleven twelve "
        "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty "
        "fifty sixty seventy eighty ninety hundred thousand"
    )
    .casefold()
    .split()
)


def valid_pair(spoken: str, written: str) -> bool:
    return all(1 < len(x) <= 48 and _TERM.fullmatch(x) for x in (spoken, written))


def correction(original: str, edited: str) -> tuple[str, str] | None:
    """Accept one localized spelling change, rejecting added prose and rewrites."""
    if not original or original == edited or len(edited) > 1024:
        return None
    tokens = r"\w+|[^\w\s]+"
    left, right = (re.findall(tokens, s) for s in (original, edited))
    changes = [
        x
        for x in SequenceMatcher(None, left, right, autojunk=False).get_opcodes()
        if x[0] != "equal"
    ]
    if len(changes) != 1 or changes[0][0] != "replace":
        return None
    _, i, j, k, m = changes[0]
    old, new = " ".join(left[i:j]), " ".join(right[k:m])
    if not valid_pair(old, new) or min(len(old), len(new)) < 3:
        return None
    if any(word.casefold() in _STOP for word in (*left[i:j], *right[k:m])):
        return None
    # Avoid learning components of addresses, paths, identifiers and secrets.
    for words, start, end in [(left, i, j), (right, k, m)]:
        if any(
            re.search(r"[@/\\:_#=]", token)
            for token in words[max(0, start - 1) : start] + words[end : end + 1]
        ):
            return None
    a, b = (s.replace(" ", "").casefold() for s in (old, new))
    if a == b and old[1:] == new[1:] and (i == 0 or left[i - 1] in ".?!"):
        return None
    if a[0] != b[0] or SequenceMatcher(None, a, b).ratio() < 0.75:
        return None
    return old.lower(), new


class LearnedWords:
    def __init__(self, path: Path):
        self.path = path
        self.pending: dict[str, str] = {}

    def words(self) -> dict[str, str]:
        return load_dictionary_replacements(self.path)

    def observe(self, original: str, edited: str) -> bool:
        pair = correction(original, edited)
        if not pair:
            return False
        spoken, written = pair
        if self.pending.get(spoken) != written:
            if len(self.pending) >= 128:
                self.pending.pop(next(iter(self.pending)))
            self.pending[spoken] = written
            return False
        self.pending.pop(spoken, None)
        return self.save(spoken, written, overwrite=False)

    def names(self) -> list[tuple[str, str]]:
        """Corrected names as (heard, written). Cleanup weighs these against the context."""
        try:
            data = yaml.safe_load(self.path.read_text())
        except (OSError, UnicodeError, yaml.YAMLError):
            return []
        names = data.get("names") if isinstance(data, dict) else None
        if not isinstance(names, dict):
            return []
        return [
            (str(heard), str(name))
            for name, sounds in names.items()
            for heard in (sounds if isinstance(sounds, list) and sounds else [name])
        ]

    def add_names(self, pairs: Iterable[tuple[str, str]]) -> int:
        """Save names from an explicit correction. Return how many entries changed."""
        pairs = list(pairs)
        changed = 0

        def change(data: dict) -> bool:
            nonlocal changed
            names = data.setdefault("names", {})
            for heard, written in pairs:
                sounds = names.get(written)
                if not isinstance(sounds, list):
                    sounds = []
                is_new = written not in names
                if heard != written.lower() and heard not in sounds:
                    sounds.append(heard)
                    is_new = True
                names[written] = sounds
                changed += is_new
            return changed > 0

        if pairs:
            self._update(change)
        return changed

    def save(self, spoken: str, written: str | None, *, overwrite: bool = True) -> bool:
        """Update only the learned file. Manual vocabulary always takes precedence."""
        key = spoken.strip().lower()
        if written is not None and not valid_pair(spoken, written):
            raise ValueError("Use short words or names for a learned spelling")

        def change(data: dict) -> bool:
            terms = data.setdefault("replacements", {})
            if written is None:
                return _forget(data, key)
            if not overwrite and key in terms:
                return False
            terms[key] = written
            return True

        return self._update(change)

    def _update(self, change: Callable[[dict], bool]) -> bool:
        """Apply one change under a lock and replace the file only if something changed."""
        folder = self.path.parent
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (folder / ".vocabulary.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = (yaml.safe_load(self.path.read_text()) if self.path.exists() else None) or {}
            if not isinstance(data, dict) or not all(
                isinstance(data.get(section, {}), dict) for section in ("replacements", "names")
            ):
                raise ValueError("Invalid learned vocabulary file")
            if not change(data):
                return False
            with tempfile.NamedTemporaryFile(dir=folder, mode="w", delete=False) as f:
                tmp = Path(f.name)
                yaml.safe_dump(data, f, allow_unicode=True)
            try:
                os.replace(tmp, self.path)
            finally:
                tmp.unlink(missing_ok=True)
        return True


def _forget(data: dict, key: str) -> bool:
    """Drop a spelling, a learned name, or one way that a name was misheard."""
    found = data.get("replacements", {}).pop(key, None) is not None
    names = data.get("names", {})
    for name, sounds in list(names.items()):
        if str(name).lower() == key:
            del names[name]
            found = True
        elif isinstance(sounds, list) and key in sounds:
            sounds.remove(key)
            if not sounds:
                del names[name]
            found = True
    return found


def teach_request(request: str) -> tuple[str, str] | None:
    """Only assistant-mode speech can explicitly request a dictionary update."""
    text = request.strip().rstrip(".!?")
    if match := re.fullmatch(r"remember (?:the )?spelling[,:]? (.+?) as (.+)", text, re.I):
        return match[1].strip(" ,"), match[2].strip(" ,")
    if match := re.fullmatch(r"remember this spelling for (.+)", text, re.I):
        return match[1].strip(" ,"), ""
    return None
