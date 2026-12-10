import asyncio
import json

import httpx
import pytest
from pytest_bdd import given, parsers, scenarios, then, when

from aichat.serve import internal_client
from aichat.serve.internal_settings import internal_settings

# Capture real wrappers before test/aichat/serve/conftest.py autouse fixtures
# stub the module attributes; these scenarios exercise the actual HTTP client.
_REAL_AUTH_VERIFY = internal_client.auth_verify
_REAL_SKU_VERIFY = internal_client.sku_verify
_REAL_SALTS = internal_client.rate_limit_salts
_REAL_RATE_LIMIT_CHECK = internal_client.rate_limit_check
_REAL_API_KEY_VERIFY = internal_client.api_key_verify
_REAL_USAGE_SETTLE = internal_client.usage_settle

_USAGE = {
    "model": "test-model",
    "provider": "bedrock",
    "prompt_tokens": 13,
    "completion_tokens": 12,
    "cache_write_tokens": 3,
    "cache_read_tokens": 4,
    "reasoning_tokens": 5,
}

FEATURE = "features/internal_client.feature"

scenarios(FEATURE)


@pytest.fixture
def ctx():
    return {
        "requests": [],
        "attempts": 0,
        "status": 200,
        "break_first": False,
        "break_all": False,
        "transport_error": "read_error",
    }


def _raise_transport_error(ctx, request: httpx.Request) -> None:
    if ctx["transport_error"] == "remote_protocol_error":
        raise httpx.RemoteProtocolError("malformed response", request=request)
    raise httpx.ReadError("broken pipe", request=request)


_CLIENTS: list[httpx.AsyncClient] = []


@pytest.fixture(autouse=True)
def _close_mock_clients():
    yield
    while _CLIENTS:
        asyncio.run(_CLIENTS.pop().aclose())


def make_client(ctx) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        ctx["attempts"] += 1
        if ctx["break_all"] or (ctx["break_first"] and ctx["attempts"] == 1):
            _raise_transport_error(ctx, request)
        ctx["requests"].append(
            {
                "method": request.method,
                "path": request.url.path,
                "body": json.loads(request.content) if request.content else None,
            }
        )
        return httpx.Response(ctx["status"], json={"ok": True, "current": "c"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    _CLIENTS.append(client)
    return client


@given(parsers.parse('aichat-internal base url "{url}"'))
def _(url, monkeypatch):
    monkeypatch.setattr(internal_settings, "internal_base_url", url)


@given("aichat-internal answers 503")
def _(ctx):
    ctx["status"] = 503


@given("aichat-internal breaks the first response")
def _(ctx):
    ctx["break_first"] = True


@given("aichat-internal breaks every response")
def _(ctx):
    ctx["break_all"] = True


@given("aichat-internal aborts the first response with a protocol error")
def _(ctx):
    ctx["break_first"] = True
    ctx["transport_error"] = "remote_protocol_error"


@when("auth verify is sent", target_fixture="result")
def _(ctx):
    return asyncio.run(
        _REAL_AUTH_VERIFY(
            make_client(ctx),
            authorization="Bearer t",
            digest="d",
            body_sha256_b64="h",
            x_forwarded_host=None,
            x_brave_key=None,
            model="m",
        )
    )


@when(
    parsers.parse('sku verify is sent with credential "{credential}"'),
    target_fixture="result",
)
def _(ctx, credential):
    return asyncio.run(
        _REAL_SKU_VERIFY(
            make_client(ctx),
            sku_credential=credential,
            service_key_id="sk-1",
            idempotency_key="idem-1",
        )
    )


@when(
    parsers.parse('api key verify is sent with key "{api_key}"'),
    target_fixture="result",
)
def _(ctx, api_key):
    ctx["api_key"] = api_key
    return asyncio.run(_REAL_API_KEY_VERIFY(make_client(ctx), api_key))


@when(
    parsers.parse('usage settle is sent for transaction "{transaction_id}"'),
    target_fixture="result",
)
def _(ctx, transaction_id):
    ctx["transaction_id"] = transaction_id
    return asyncio.run(
        _REAL_USAGE_SETTLE(
            make_client(ctx),
            api_key="sk_test_k1_s1_abcdefgh",
            transaction_id=transaction_id,
            **_USAGE,
        )
    )


@when("rate limit salts are requested", target_fixture="result")
def _(ctx):
    return asyncio.run(_REAL_SALTS(make_client(ctx)))


@when(
    parsers.parse('a rate limit check is sent for model "{model}"'),
    target_fixture="result",
)
def _(ctx, model):
    return asyncio.run(
        _REAL_RATE_LIMIT_CHECK(
            make_client(ctx),
            model=model,
            hashed_ip_current="cur-hash",
            hashed_ip_previous="prev-hash",
            is_premium_host=False,
            is_content_agent_request=False,
            is_free_model=True,
            maximum_requests=10,
            interval_in_seconds=60,
            force_error_rate_limit=False,
        )
    )


@when(
    parsers.parse('a rate limit check is sent for model "{model}" with WAF signals'),
    target_fixture="result",
)
def _(ctx, model):
    return asyncio.run(
        _REAL_RATE_LIMIT_CHECK(
            make_client(ctx),
            model=model,
            hashed_ip_current="cur-hash",
            hashed_ip_previous="prev-hash",
            is_premium_host=False,
            is_content_agent_request=False,
            is_free_model=True,
            maximum_requests=10,
            interval_in_seconds=60,
            force_error_rate_limit=False,
            waf_signals={"alpha": "one"},
        )
    )


@then(parsers.parse('aichat-internal received a {method} to "{path}"'))
def _(ctx, method, path, result):
    assert ctx[
        "requests"
    ], f"no request reached aichat-internal (attempts={ctx['attempts']})"
    recorded = ctx["requests"][-1]
    assert recorded["method"] == method
    assert recorded["path"] == path


@then("the auth verify payload was forwarded")
def _(ctx):
    assert ctx["requests"][-1]["body"] == {
        "authorization": "Bearer t",
        "digest": "d",
        "body_sha256_b64": "h",
        "x_forwarded_host": None,
        "x_brave_key": None,
        "model": "m",
        "context": None,
    }


@then("the sku verify payload carried the credential and idempotency key")
def _(ctx):
    assert ctx["requests"][-1]["body"] == {
        "sku_credential": "sku-1",
        "service_key_id": "sk-1",
        "idempotency_key": "idem-1",
    }


@then("the api key verify payload carried the key")
def _(ctx):
    assert ctx["requests"][-1]["body"] == {"api_key": ctx["api_key"]}


@then("the api key verdict succeeded on the second attempt")
def _(ctx, result):
    assert ctx["attempts"] == 2
    assert result == {"ok": True, "current": "c"}


@then("the usage settle payload carried the key and token counts")
def _(ctx):
    assert ctx["requests"][-1]["body"] == {
        "api_key": "sk_test_k1_s1_abcdefgh",
        "transaction_id": ctx["transaction_id"],
        **_USAGE,
    }


@then("the usage settle succeeded on the second attempt")
def _(ctx, result):
    assert ctx["attempts"] == 2
    assert len(ctx["requests"]) == 1
    assert result == {"ok": True, "current": "c"}


@then("the rate limit payload carried the WAF signals")
def _(ctx):
    assert ctx["requests"][-1]["body"]["waf_signals"] == {"alpha": "one"}


@then("the rate limit payload carried empty WAF signals")
def _(ctx):
    assert ctx["requests"][-1]["body"]["waf_signals"] == {}


@then("the rate limit payload carried the hashed identity")
def _(ctx):
    body = ctx["requests"][-1]["body"]
    assert body["hashed_ip_current"] == "cur-hash"
    assert body["hashed_ip_previous"] == "prev-hash"
    assert body["maximum_requests"] == 10
    assert body["interval_in_seconds"] == 60


@then("the verdict request returns nothing")
def _(ctx, result):
    # 5xx responses are not retried: a single attempt, no verdict.
    assert ctx["attempts"] == 1
    assert result is None


@then("the salts request succeeded on the second attempt")
def _(ctx, result):
    assert ctx["attempts"] == 2
    assert result == {"ok": True, "current": "c"}


@then("the auth verdict succeeded on the second attempt")
def _(ctx, result):
    assert ctx["attempts"] == 2
    assert result == {"ok": True, "current": "c"}


@then("the rate limit check returns nothing after one attempt")
def _(ctx, result):
    assert ctx["attempts"] == 1
    assert result is None


@then("the salts request returns nothing after two attempts")
def _(ctx, result):
    assert ctx["attempts"] == 2
    assert result is None
