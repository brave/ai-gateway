"""BDD: standalone vs cluster GLIDE client selection."""

import asyncio

import pytest
from glide import (
    GlideClient,
    GlideClientConfiguration,
    GlideClusterClient,
    GlideClusterClientConfiguration,
)
from pytest_bdd import given, parsers, scenarios, then, when

from aichat.serve import dependencies

FEATURE = "features/redis_client.feature"
scenarios(FEATURE)


class FakeClient:
    def __init__(self, kind, config):
        self.kind = kind
        self.config = config
        self.closed = False

    async def close(self):
        self.closed = True


@pytest.fixture
def ctx(monkeypatch):
    created = []

    def fake_create(kind):
        async def create(config):
            client = FakeClient(kind, config)
            created.append(client)
            return client

        return create

    monkeypatch.setattr(GlideClient, "create", fake_create("standalone"))
    monkeypatch.setattr(GlideClusterClient, "create", fake_create("cluster"))
    return {"created": created}


@given(parsers.parse('Redis is configured at host "{host}" port {port:d}'))
def redis_configured(ctx, monkeypatch, host, port):
    monkeypatch.setattr(dependencies.redis_settings, "redis_host", host)
    monkeypatch.setattr(dependencies.redis_settings, "redis_port", port)
    monkeypatch.setattr(dependencies.redis_settings, "redis_password", None)
    monkeypatch.setattr(dependencies.redis_settings, "redis_cluster_mode", False)


@given("no Redis client is open")
def no_client_open(monkeypatch):
    monkeypatch.setattr(dependencies, "_client", None)


@given(parsers.parse("Redis cluster mode is {mode}"))
def cluster_mode(monkeypatch, mode):
    enabled = {"enabled": True, "disabled": False}[mode]
    monkeypatch.setattr(dependencies.redis_settings, "redis_cluster_mode", enabled)


@given(parsers.parse('the Redis password is "{password}"'))
def redis_password(monkeypatch, password):
    monkeypatch.setattr(dependencies.redis_settings, "redis_password", password)


@given("the Redis host is empty")
def redis_host_empty(monkeypatch):
    monkeypatch.setattr(dependencies.redis_settings, "redis_host", "")


@when("the Redis client is opened")
def open_client():
    asyncio.run(dependencies.open_redis_client())


@when("the Redis client is closed")
def close_client():
    asyncio.run(dependencies.close_redis_client())


def _only_client(ctx):
    assert len(ctx["created"]) == 1
    return ctx["created"][0]


@then(parsers.parse('a standalone client is created for "{host}" port {port:d}'))
def standalone_created(ctx, host, port):
    client = _only_client(ctx)
    assert client.kind == "standalone"
    assert type(client.config) is GlideClientConfiguration
    assert [(a.host, a.port) for a in client.config.addresses] == [(host, port)]


@then(parsers.parse('a cluster client is created for "{host}" port {port:d}'))
def cluster_created(ctx, host, port):
    client = _only_client(ctx)
    assert client.kind == "cluster"
    assert type(client.config) is GlideClusterClientConfiguration
    assert [(a.host, a.port) for a in client.config.addresses] == [(host, port)]


@then("the client connects lazily without credentials")
def lazy_without_credentials(ctx):
    config = _only_client(ctx).config
    assert config.lazy_connect is True
    assert config.credentials is None


@then(parsers.parse('the client authenticates with password "{password}"'))
def authenticates_with_password(ctx, password):
    credentials = _only_client(ctx).config.credentials
    assert credentials.password == password
    assert credentials.username is None


@then("exactly one client was created")
def exactly_one_created(ctx):
    _only_client(ctx)


@then("no client was created")
def none_created(ctx):
    assert ctx["created"] == []


@then("getting the Redis client fails as not initialized")
def get_fails():
    with pytest.raises(RuntimeError, match="not initialized"):
        dependencies.get_redis_client()


@then("the created client was closed")
def client_closed(ctx):
    assert _only_client(ctx).closed is True
