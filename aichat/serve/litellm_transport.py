"""Shared bounded httpx transport for litellm's OpenAI-compatible clients.

Litellm caches one OpenAI SDK client per provider. Since
``_DEFAULT_TTL_FOR_HTTPX_CLIENTS`` is raised past the pod lifetime (see
``_extend_litellm_httpx_client_ttl``), that client — and the single
``httpx.AsyncClient`` transport it borrows — lives for the whole life of
the gateway pod.

Every streamed chat response holds one pooled connection open for the
duration of generation, and self-hosted backends behind a ClusterIP
Service (e.g. ``vllm-qwen-fp8-h100``) are only load-balanced by
kube-proxy at TCP connect time. With litellm's default transport the
pool is unbounded, so a gateway pod opens a handful of connections at
startup and reuses the same handful of backend pods forever. Live
incident: one vLLM replica received ~2x arrivals and sat at 100% KV
cache with a deep queue while its siblings idled at ~30%.

This module installs a *bounded* shared transport as
``litellm.aclient_session`` (checked first by
``litellm.llms.openai.common_utils.BaseOpenAILLM._get_async_http_client``).
It mirrors litellm's own client construction (SSL config, proxy mounts,
http2) and only overrides ``limits``: the bounded pool both caps total
upstream concurrency per gateway pod and forces genuinely new TCP
connections under burst, letting kube-proxy re-spread traffic across
backend pods. Requests beyond the cap wait on the pool instead of
piling onto a hot backend.
"""

from __future__ import annotations

import logging
from typing import Final

import httpx
import litellm

from aichat.serve.server_settings import server_settings

logger = logging.getLogger(__name__)


def install_shared_async_transport() -> None:
    """Set litellm.aclient_session to a bounded shared httpx.AsyncClient.

    Must run before any LLM call; safe to call twice (second call no-ops).
    """
    if litellm.aclient_session is not None:
        logger.info("litellm.aclient_session already set; leaving it alone")
        return

    from litellm.llms.custom_httpx.http_handler import (
        AsyncHTTPHandler,
        get_ssl_configuration,
    )

    if AsyncHTTPHandler._should_use_aiohttp_transport():
        # Unbounded aiohttp transport — a client-level Limits() would be ignored.
        # The gateway sets disable_aiohttp_transport=True; keep them in sync.
        raise RuntimeError(
            "aiohttp transport is enabled; litellm_shared_max_connections would not "
            "be enforced. Set litellm.disable_aiohttp_transport = True."
        )

    limits = httpx.Limits(
        max_connections=server_settings.litellm_shared_max_connections,
        max_keepalive_connections=server_settings.litellm_shared_max_keepalive_connections,
    )

    ssl_config: Final = get_ssl_configuration()
    transport: Final = AsyncHTTPHandler._create_httpx_transport()

    litellm.aclient_session = httpx.AsyncClient(
        verify=ssl_config,
        transport=transport,
        follow_redirects=True,
        limits=limits,
    )
    logger.info(
        "Installed shared bounded litellm transport "
        f"(max_connections={limits.max_connections}, "
        f"max_keepalive={limits.max_keepalive_connections})"
    )
