"""Tests for configuration loading."""

from whispr_flow.config.settings import Settings, load_settings


def test_default_settings():
    settings = Settings()
    assert settings.model_size == "base"
    assert settings.device == "auto"
    assert settings.sample_rate == 16000
    assert settings.language == "auto"


def test_load_settings_returns_settings():
    settings = load_settings()
    assert isinstance(settings, Settings)
