import httpx
import litellm
import pytest

from aichat.serve.backend import litellm as backend_litellm


@pytest.fixture
def clean_aclient_session():
    saved = litellm.aclient_session
    litellm.aclient_session = None
    yield
    litellm.aclient_session = saved


def test_install_sets_bounded_client(clean_aclient_session, monkeypatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(
        backend_litellm.server_settings, "litellm_shared_max_connections", 42
    )

    backend_litellm._install_bounded_httpx_client()

    assert litellm.aclient_session is not None
    assert litellm.aclient_session._transport._pool._max_connections == 42


def test_install_skips_aiohttp_transport(clean_aclient_session, monkeypatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", False)
    monkeypatch.delenv("DISABLE_AIOHTTP_TRANSPORT", raising=False)

    backend_litellm._install_bounded_httpx_client()

    assert litellm.aclient_session is None


def test_openai_path_uses_installed_client(clean_aclient_session):
    from litellm.llms.openai.common_utils import BaseOpenAILLM

    sentinel = httpx.AsyncClient()
    litellm.aclient_session = sentinel

    assert BaseOpenAILLM._get_async_http_client() is sentinel
