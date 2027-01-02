import asyncio
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pytest_bdd import given, parsers, scenarios, then, when

from aichat.serve import api_key_chat_api, models_api

FEATURE = Path(__file__).parent / "features" / "api_key_models.feature"
scenarios(str(FEATURE))


@pytest.fixture
def ctx(monkeypatch):
    models_api.get_browser_models.cache_clear()
    state = {"models": {}}
    mock = MagicMock()
    mock.models = state["models"]
    monkeypatch.setattr(models_api, "model_settings", mock)
    external = MagicMock()
    external.near_api_key = None
    monkeypatch.setattr(models_api, "external_service_settings", external)
    mcp = MagicMock()
    mcp.deep_research_enabled = False
    monkeypatch.setattr(models_api, "mcp_settings", mcp)
    monkeypatch.setattr(
        api_key_chat_api.server_settings, "api_key_chat_enabled", True
    )
    yield state
    models_api.get_browser_models.cache_clear()


def _chat_model(brave_products=None):
    model = {
        "backend": "vllm",
        "friendly_name": "Model",
        "maker": "Acme",
        "free": True,
        "capabilities": [],
        "category": "chat",
        "description": {"en": "A test model."},
    }
    if brave_products is not None:
        model["brave_products"] = brave_products
    return model


@given(parsers.parse('a model "{model_id}" tagged for product "{product}"'))
def given_tagged_model(ctx, model_id, product):
    ctx["models"][model_id] = _chat_model([product])


@given(parsers.parse('a model "{model_id}" with no brave products'))
def given_untagged_model(ctx, model_id):
    ctx["models"][model_id] = _chat_model()


@given(parsers.parse('the API-key host is "{host}"'))
def given_api_key_host(monkeypatch, host):
    monkeypatch.setattr(api_key_chat_api.api_key_chat_settings, "api_key_host", host)


@when("the bravebot models are listed")
def when_bravebot_listed(ctx):
    ctx["listed"] = asyncio.run(api_key_chat_api.list_bravebot_models())


@when(parsers.parse('a request for "{path}" arrives on the API-key host'))
def when_request_on_host(ctx, path):
    request = MagicMock()
    request.url.path = path
    request.headers = {"host": api_key_chat_api.api_key_chat_settings.api_key_host}
    ctx["gate"] = api_key_chat_api.check_api_key_host(request)


@then(parsers.parse('the bravebot list contains model "{model_id}"'))
def then_list_contains(ctx, model_id):
    assert model_id in [m.key for m in ctx["listed"]]


@then(parsers.parse('the bravebot list does not contain model "{model_id}"'))
def then_list_excludes(ctx, model_id):
    assert model_id not in [m.key for m in ctx["listed"]]


@then("the bravebot list is empty")
def then_list_empty(ctx):
    assert ctx["listed"] == []


@then("the host gate allows the request")
def then_gate_allows(ctx):
    assert ctx["gate"] is None


@then(parsers.parse("the host gate refuses the request with status {status:d}"))
def then_gate_refuses(ctx, status):
    assert ctx["gate"] is not None
    assert ctx["gate"].status_code == status
