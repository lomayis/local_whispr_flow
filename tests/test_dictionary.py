"""Tests for personal dictionary loading."""

from pathlib import Path

import yaml

from whispr_flow.config.dictionary import load_dictionary_terms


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
