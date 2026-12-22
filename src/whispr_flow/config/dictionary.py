"""Load personal dictionary and snippets from YAML config."""

from pathlib import Path

import yaml


def load_dictionary_terms(path: Path) -> list[str]:
    """Load dictionary terms from a YAML file.

    Returns a flat list of terms from 'replacements' keys/values and 'acronyms'.
    Returns an empty list if the file doesn't exist or is malformed.
    """
    data = _load_yaml(path)
    if data is None:
        return []

    terms: list[str] = []

    replacements = data.get("replacements")
    if isinstance(replacements, dict):
        for key, value in replacements.items():
            terms.append(str(key))
            terms.append(str(value))

    acronyms = data.get("acronyms")
    if isinstance(acronyms, list):
        terms.extend(str(a) for a in acronyms)

    return terms


def load_dictionary_replacements(path: Path) -> dict[str, str]:
    """Load the replacements mapping from a dictionary YAML file.

    Returns {source: target} pairs, e.g. {"k8s": "Kubernetes"}.
    Returns an empty dict if the file doesn't exist or is malformed.
    """
    data = _load_yaml(path)
    if data is None:
        return {}

    replacements = data.get("replacements")
    acronyms = data.get("acronyms")
    terms = {str(a).lower(): str(a) for a in acronyms} if isinstance(acronyms, list) else {}
    if isinstance(replacements, dict):
        terms.update({str(k): str(v) for k, v in replacements.items()})
    return terms


def load_snippets(path: Path) -> dict[str, str]:
    """Load voice snippets from a YAML file.

    Expected format:
        snippets:
          my email: user@example.com
          my address: 123 Main St

    Returns {trigger: value} with lowercased triggers.
    Returns an empty dict if the file doesn't exist or is malformed.
    """
    data = _load_yaml(path)
    if data is None:
        return {}

    snippets = data.get("snippets")
    if isinstance(snippets, dict):
        return {str(k).lower(): str(v) for k, v in snippets.items()}
    return {}


def _load_yaml(path: Path) -> dict | None:
    """Load a YAML file, returning None on any failure."""
    if not path.is_file():
        return None
    try:
        data = yaml.safe_load(path.read_text())
    except (yaml.YAMLError, OSError, UnicodeError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def load_variables(path: Path) -> dict[str, str]:
    """Only explicit local template variables are available, never environment variables."""
    data = _load_yaml(path) or {}
    values = data.get("variables")
    if not isinstance(values, dict):
        return {}
    return {str(k).lower(): str(v) for k, v in values.items() if isinstance(v, (str, int))}
