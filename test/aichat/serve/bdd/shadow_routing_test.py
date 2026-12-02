from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pytest_bdd import given, parsers, scenarios, then, when

from aichat.serve.backend import litellm as litellm_backend
from aichat.serve.backend.litellm import _build_router_entry

FEATURE = Path(__file__).parent / "features" / "shadow_routing.feature"
scenarios(str(FEATURE))

_MODEL_SETTINGS = {
    "premium-llm": {
        "type": "llm",
        "backend": "vllm",
        "upstream_model": "primary",
        "address": "http://vllm:8000/v1",
    },
    "vllm-candidate": {
        "type": "llm",
        "backend": "vllm",
        "upstream_model": "candidate",
        "address": "http://vllm-cand:8000/v1",
    },
}


@pytest.fixture
def ctx():
    return {}


def _install_catalog(monkeypatch, models):
    monkeypatch.setattr(litellm_backend.model_settings, "models", models)


@given(parsers.parse('model "{model_id}" is configured with shadow model "{shadow}"'))
def given_shadow_model(monkeypatch, model_id, shadow):
    models = {**_MODEL_SETTINGS}
    models[model_id] = {**models[model_id], "shadow_model": shadow}
    _install_catalog(monkeypatch, models)


@given(parsers.parse('model "{model_id}" has no shadow model configured'))
def given_no_shadow(monkeypatch, model_id):
    models = {**_MODEL_SETTINGS}
    models["plain-llm"] = {
        "type": "llm",
        "backend": "vllm",
        "upstream_model": "primary",
        "address": "http://vllm:8000/v1",
    }
    _install_catalog(monkeypatch, models)


@given(
    parsers.parse(
        'model "{model_id}" is configured with unknown shadow model "{shadow}"'
    )
)
def given_unknown_shadow(monkeypatch, model_id, shadow):
    models = {**_MODEL_SETTINGS}
    models[model_id] = {**models[model_id], "shadow_model": shadow}
    _install_catalog(monkeypatch, models)


@given(
    parsers.parse(
        'model "{model_id}" is pooled and configured with shadow model "{shadow}"'
    )
)
def given_pooled_shadow(monkeypatch, model_id, shadow):
    models = {**_MODEL_SETTINGS}
    models[model_id] = {
        **models[model_id],
        "shadow_model": shadow,
        "deployment_pools": {
            "short_text": {"address": "http://vllm-short:8000/v1"},
            "long_text": {"address": "http://vllm-long:8000/v1"},
        },
    }
    _install_catalog(monkeypatch, models)
    pools_settings = MagicMock()
    pools_settings.deployment_pools_enabled = True
    monkeypatch.setattr(litellm_backend, "deployment_pool_settings", pools_settings)


@when(parsers.parse('the router entry is built for model "{model_id}"'))
def when_build_router_entry(model_id, ctx):
    ctx["entry"] = _build_router_entry(model_id)


@then(parsers.parse('the router entry silent_model is "{shadow}"'))
def then_silent_model(ctx, shadow):
    assert ctx["entry"]["litellm_params"]["silent_model"] == shadow


@then("the router entry has no silent_model")
def then_no_silent_model(ctx):
    assert "silent_model" not in ctx["entry"]["litellm_params"]


@then(parsers.parse('every router entry silent_model is "{shadow}"'))
def then_every_entry_silent_model(ctx, shadow):
    entries = ctx["entry"]
    assert isinstance(entries, list) and entries
    for entry in entries:
        assert entry["litellm_params"]["silent_model"] == shadow
