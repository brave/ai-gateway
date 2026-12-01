from unittest.mock import MagicMock

import httpx
import litellm
import pytest

from aichat.serve import litellm_transport


@pytest.fixture
def clean_aclient_session():
    saved = litellm.aclient_session
    litellm.aclient_session = None
    yield
    litellm.aclient_session = saved


def test_install_sets_bounded_shared_session(clean_aclient_session, monkeypatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(
        litellm_transport.server_settings, "litellm_shared_max_connections", 42
    )
    monkeypatch.setattr(
        litellm_transport.server_settings, "litellm_shared_max_keepalive_connections", 7
    )

    litellm_transport.install_shared_async_transport()

    session = litellm.aclient_session
    assert isinstance(session, httpx.AsyncClient)
    assert session._transport is not None
    pool_limits = session._transport._pool._max_connections
    assert pool_limits == 42
    session._transport.close = MagicMock()


def test_install_is_noop_when_session_already_set(clean_aclient_session):
    sentinel = httpx.AsyncClient()
    litellm.aclient_session = sentinel

    litellm_transport.install_shared_async_transport()

    assert litellm.aclient_session is sentinel


def test_install_raises_when_aiohttp_transport_enabled(
    clean_aclient_session, monkeypatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", False)
    monkeypatch.delenv("DISABLE_AIOHTTP_TRANSPORT", raising=False)

    with pytest.raises(RuntimeError, match="disable_aiohttp_transport"):
        litellm_transport.install_shared_async_transport()

    assert litellm.aclient_session is None


def test_openai_path_prefers_aclient_session(clean_aclient_session):
    from litellm.llms.openai.common_utils import BaseOpenAILLM

    sentinel = httpx.AsyncClient()
    litellm.aclient_session = sentinel

    assert BaseOpenAILLM._get_async_http_client() is sentinel
