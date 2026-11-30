"""Model spec parsing. Builds client objects only; no network calls."""

from __future__ import annotations

import pytest

from app.agent import GITHUB_MODELS_URL, MODEL_MAX_RETRIES, load_model


def test_github_spec_targets_the_github_models_endpoint(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    model = load_model("github:openai/gpt-4.1")
    assert model.model_name == "openai/gpt-4.1"
    assert model.openai_api_base == GITHUB_MODELS_URL
    assert model.temperature == 0
    assert model.max_retries == MODEL_MAX_RETRIES


def test_github_spec_without_a_token_fails_with_a_clear_message(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="GITHUB_TOKEN"):
        load_model("github:openai/gpt-4.1")


def test_env_var_selects_the_model(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    monkeypatch.setenv("CATALOG_AGENT_MODEL", "github:openai/gpt-4o")
    assert load_model().model_name == "openai/gpt-4o"
