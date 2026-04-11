"""Tests for personal dictionary and snippets loading."""

from pathlib import Path

import yaml

from whispr_flow.config.dictionary import (
    load_dictionary_replacements,
    load_dictionary_terms,
    load_snippets,
)

# ── load_dictionary_terms ──────────────────────────────────────


def test_missing_file_returns_empty():
    terms = load_dictionary_terms(Path("/nonexistent/dictionary.yml"))
    assert terms == []


def test_load_replacements_and_acronyms(tmp_path):
    dictfile = tmp_path / "dictionary.yml"
    data = {
        "replacements": {"k8s": "Kubernetes", "postgres": "PostgreSQL"},
        "acronyms": ["API", "CLI", "GPU"],
    }
    dictfile.write_text(yaml.dump(data))

    terms = load_dictionary_terms(dictfile)
    assert "k8s" in terms
    assert "Kubernetes" in terms
    assert "postgres" in terms
    assert "PostgreSQL" in terms
    assert "API" in terms
    assert "CLI" in terms
    assert "GPU" in terms


def test_load_only_replacements(tmp_path):
    dictfile = tmp_path / "dictionary.yml"
    data = {"replacements": {"tf": "TensorFlow"}}
    dictfile.write_text(yaml.dump(data))

    terms = load_dictionary_terms(dictfile)
    assert "tf" in terms
    assert "TensorFlow" in terms


def test_load_only_acronyms(tmp_path):
    dictfile = tmp_path / "dictionary.yml"
    data = {"acronyms": ["CUDA"]}
    dictfile.write_text(yaml.dump(data))

    terms = load_dictionary_terms(dictfile)
    assert terms == ["CUDA"]


def test_malformed_yaml_returns_empty(tmp_path):
    dictfile = tmp_path / "dictionary.yml"
    dictfile.write_text(": : : not valid yaml [[[")

    terms = load_dictionary_terms(dictfile)
    assert terms == []


def test_empty_file_returns_empty(tmp_path):
    dictfile = tmp_path / "dictionary.yml"
    dictfile.write_text("")

    terms = load_dictionary_terms(dictfile)
    assert terms == []


# ── load_dictionary_replacements ───────────────────────────────


def test_load_replacements_map(tmp_path):
    dictfile = tmp_path / "dictionary.yml"
    data = {"replacements": {"k8s": "Kubernetes", "postgres": "PostgreSQL"}}
    dictfile.write_text(yaml.dump(data))

    replacements = load_dictionary_replacements(dictfile)
    assert replacements == {"k8s": "Kubernetes", "postgres": "PostgreSQL"}


def test_load_replacements_missing_file():
    assert load_dictionary_replacements(Path("/nonexistent/dictionary.yml")) == {}


def test_load_replacements_no_replacements_key(tmp_path):
    dictfile = tmp_path / "dictionary.yml"
    dictfile.write_text(yaml.dump({"acronyms": ["API"]}))
    assert load_dictionary_replacements(dictfile) == {}


# ── load_snippets ──────────────────────────────────────────────


def test_load_snippets(tmp_path):
    snipfile = tmp_path / "snippets.yml"
    data = {"snippets": {"my email": "user@example.com", "My Address": "123 Main St"}}
    snipfile.write_text(yaml.dump(data))

    snippets = load_snippets(snipfile)
    assert snippets == {"my email": "user@example.com", "my address": "123 Main St"}


def test_load_snippets_missing_file():
    assert load_snippets(Path("/nonexistent/snippets.yml")) == {}


def test_load_snippets_no_snippets_key(tmp_path):
    snipfile = tmp_path / "snippets.yml"
    snipfile.write_text(yaml.dump({"other": "data"}))
    assert load_snippets(snipfile) == {}


def test_load_snippets_malformed(tmp_path):
    snipfile = tmp_path / "snippets.yml"
    snipfile.write_text(":::bad")
    assert load_snippets(snipfile) == {}
