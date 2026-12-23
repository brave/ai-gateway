from glide import (
    GlideClient,
    GlideClientConfiguration,
    GlideClusterClient,
    GlideClusterClientConfiguration,
    NodeAddress,
    ServerCredentials,
)

from aichat.serve.redis_settings import redis_settings

_client: GlideClient | GlideClusterClient | None = None


def _redis_config() -> GlideClientConfiguration | GlideClusterClientConfiguration:
    addresses = [NodeAddress(redis_settings.redis_host, redis_settings.redis_port)]
    credentials = None
    if redis_settings.redis_password:
        credentials = ServerCredentials(password=redis_settings.redis_password)
    if redis_settings.redis_cluster_mode:
        return GlideClusterClientConfiguration(
            addresses, credentials=credentials, lazy_connect=True
        )
    return GlideClientConfiguration(
        addresses, credentials=credentials, lazy_connect=True
    )


async def open_redis_client() -> None:
    global _client
    if _client is not None or not redis_settings.redis_host:
        return
    if redis_settings.redis_cluster_mode:
        _client = await GlideClusterClient.create(_redis_config())
    else:
        _client = await GlideClient.create(_redis_config())


def get_redis_client() -> GlideClient | GlideClusterClient:
    if _client is None:
        raise RuntimeError("Redis client is not initialized")
    return _client


async def close_redis_client() -> None:
    global _client
    if _client is not None:
        await _client.close()
        _client = None
