"""Load personal dictionary from YAML config."""

from pathlib import Path

import yaml


def load_dictionary_terms(path: Path) -> list[str]:
    """Load dictionary terms from a YAML file.

    Returns a flat list of terms from 'replacements' keys/values and 'acronyms'.
    Returns an empty list if the file doesn't exist or is malformed.
    """
    if not path.is_file():
        return []

    try:
        data = yaml.safe_load(path.read_text())
    except (yaml.YAMLError, OSError):
        return []

    if not isinstance(data, dict):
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
