"""Discover spoken aliases for code in the current project. Never execute project code."""

import contextlib
import json
import re
import subprocess
import time
import tomllib
from pathlib import Path

from whispr_flow.output.window import Window

_DEV = re.compile(
    r"\b(?:code|codex|cursor|windsurf|pycharm|jetbrains|zed|vim|nvim|neovim|terminal|kitty|alacritty|ghostty|wezterm|claude|intellij|idea|emacs|sublime|vscode|github|ptyxis|antigravity)\b",
    re.I,
)
_SKIP = {
    "node_modules",
    "build",
    "dist",
    "vendor",
    "venv",
    "target",
    "generated",
    "out",
    "coverage",
    "__pycache__",
}
_SOURCE = set(
    [
        "py",
        "ts",
        "tsx",
        "js",
        "jsx",
        "mjs",
        "rs",
        "go",
        "rb",
        "java",
        "cs",
        "kt",
        "php",
        "swift",
        "cpp",
        "c",
        "h",
        "hpp",
        "vue",
        "svelte",
        "dart",
        "scala",
        "sh",
        "lua",
        "ex",
        "exs",
    ]
)
_DECL = re.compile(
    r"\b(?:class|def|fn|function|struct|enum|interface|type|trait|func|const|let|var|mod|import|from)\s+([A-Za-z][A-Za-z0-9_]{2,59})\b"
)
_SYMBOL = re.compile(r"\b[A-Za-z][A-Za-z0-9_]{3,59}\b")
_PARTS = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|[A-Z]+|\d+")
_NONWORD = re.compile("[^a-z0-9]+")


def _key(name: str) -> str:
    return _NONWORD.sub("", name.lower())


def project_for(window: Window, roots: tuple[Path, ...], fixed: Path | None = None) -> Path | None:
    if fixed:
        return fixed if fixed.is_dir() else None
    if not _DEV.search(window.name + " " + window.app_id):
        return None
    cwd = None
    if window.pid:
        with contextlib.suppress(OSError):
            cwd = Path(f"/proc/{window.pid}/cwd").readlink()
    matches = []
    for parent in roots:
        if not parent.is_dir():
            continue
        try:
            children = [parent] if (parent / ".git").exists() else parent.iterdir()
            for path in children:
                if path.name.startswith(".") or path.is_symlink() or not (path / ".git").exists():
                    continue
                score = 0
                if cwd and cwd.is_relative_to(path):
                    score = 1
                parts = re.split(r"[-_ ]+", path.name)
                if len(path.name) >= 3 and re.search(
                    r"(?<!\w)" + r"[-_ ]+".join(map(re.escape, parts)) + r"(?!\w)",
                    window.name,
                    re.I,
                ):
                    score = 2
                if score:
                    matches.append((score, path))
        except OSError:
            continue
    if not matches:
        return None
    best = max(s for s, _ in matches)
    choices = {path for s, path in matches if s == best}
    return choices.pop() if len(choices) == 1 else None


def _packages(path: Path, source: str):
    if path.name == "package.json":
        data = json.loads(source)
        for section in ("dependencies", "devDependencies", "peerDependencies"):
            yield from data.get(section, {})
    elif path.name == "pyproject.toml":
        data = tomllib.loads(source)
        for spec in data.get("project", {}).get("dependencies", []):
            yield re.split(r"[^a-zA-Z0-9_.-]", spec, maxsplit=1)[0]
        yield from data.get("tool", {}).get("poetry", {}).get("dependencies", {})
    elif path.name == "Cargo.toml":
        yield from tomllib.loads(source).get("dependencies", {})
    elif path.name == "requirements.txt":
        for line in source.splitlines():
            if m := re.match(r"^([A-Za-z][\w.-]+)(?:\s|[<>=~!]|$)", line):
                yield m[1]


def aliases(term: str, *, file: bool = False):
    """Handle getUserById, get_user_by_id and authService.ts spoken with 'dot'."""
    stem, dot, ext = term.rpartition(".") if file else (term, "", "")
    parts = _PARTS.findall(re.sub(r"[._-]", " ", stem)) if stem else []
    if not parts:
        return
    # Common words such as "main" or "request" alone must stay ordinary prose.
    if not file and len(parts) == 1 and term.islower():
        return
    spoken = " ".join(parts).lower()
    if file and dot:
        for prefix in {spoken, stem.lower()}:
            yield f"{prefix} dot {ext.lower()}"
            yield f"{prefix} dot {' '.join(ext.lower())}"
            yield f"{prefix} dot {'.'.join(ext.lower())}"
            yield f"{prefix}.{ext.lower()}"
        return
    if len(parts) > 1 or term.isupper():
        yield spoken
        yield _key(term)
        if term.isupper() and len(term) < 8:
            yield " ".join(term.lower())


def index_project(root: Path) -> dict[str, str]:
    """Bound the index to tracked source, skipping hidden paths, symlinks and generated files."""
    try:
        names = (
            subprocess.check_output(
                ["git", "-c", "core.fsmonitor=false", "ls-files", "-z"],
                cwd=root,
                timeout=2,
                stderr=subprocess.DEVNULL,
            )
            .decode(errors="replace")
            .split("\0")
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    terms: dict[str, str] = {}

    def add(term: str, *, file: bool = False):
        if len(terms) > 12000 or not re.fullmatch(r"[a-zA-Z][\w.-]{2,64}", term):
            return
        for alias in aliases(term, file=file):
            if alias in terms and terms[alias] != term:
                terms[alias] = ""  # Two spellings sound the same. Leave the speaker's words alone.
            else:
                terms[alias] = term

    add(root.name)
    budget = 3_000_000
    manifests = {"package.json", "pyproject.toml", "Cargo.toml", "requirements.txt"}
    for name in sorted(names, key=lambda s: Path(s).name not in manifests)[:2500]:
        path = root / name
        if not name or (path.is_absolute() and not path.is_relative_to(root)):
            continue
        if path.suffix[1:] not in _SOURCE and path.name not in manifests:
            continue
        if any(p.startswith(".") or p in _SKIP for p in Path(name).parts):
            continue
        if re.search(
            r"secret|credential|password|private[_-]?key|\.min\.|\.generated\.", path.name, re.I
        ):
            continue
        try:
            if path.is_symlink() or path.resolve() != path.absolute() or not path.is_file():
                continue
            add(path.name, file=True)
            size = path.stat().st_size
            if size > 96_000 or size > budget:
                continue
            budget -= size
            source = path.read_text(encoding="utf-8", errors="ignore")
            if path.name in manifests:
                for dep in _packages(path, source):
                    if isinstance(dep, str):
                        add(dep)
                continue
            for line in source.splitlines():
                if len(line) > 400 or line.lstrip().startswith(("#", "//", "*")):
                    continue
                line = re.split("[#'\"]|//", line, maxsplit=1)[0]
                for term in _DECL.findall(line):
                    add(term)
                for token in _SYMBOL.findall(line):
                    if "_" in token or re.search("[a-z][A-Z]", token):
                        add(token)
        except (OSError, ValueError, AttributeError, TypeError, RecursionError, RuntimeError):
            continue
    return {k: v for k, v in terms.items() if k and v}


class Projects:
    """Only the most recently used repository's identifiers live in memory."""

    def __init__(self, roots: tuple[Path, ...], fixed: Path | None):
        self.roots = roots
        self.fixed = fixed
        self.root = None
        self.until = 0.0
        self.entries = {}

    def lookup(self, window: Window) -> dict[str, str]:
        root = project_for(window, self.roots, self.fixed)
        if not root:
            return {}
        if self.root != root or time.monotonic() > self.until:
            self.entries = index_project(root)
            self.root = root
            self.until = time.monotonic() + 60
        return self.entries
