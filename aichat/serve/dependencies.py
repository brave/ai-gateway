from glide import GlideClient, GlideClientConfiguration, NodeAddress, ServerCredentials

from aichat.serve.redis_settings import redis_settings

_client: GlideClient | None = None


async def open_redis_client() -> None:
    global _client
    if _client is not None or not redis_settings.redis_host:
        return
    credentials = None
    if redis_settings.redis_password:
        credentials = ServerCredentials(password=redis_settings.redis_password)
    _client = await GlideClient.create(
        GlideClientConfiguration(
            [NodeAddress(redis_settings.redis_host, redis_settings.redis_port)],
            credentials=credentials,
            lazy_connect=True,
        )
    )


def get_redis_client() -> GlideClient:
    if _client is None:
        raise RuntimeError("Redis client is not initialized")
    return _client


async def close_redis_client() -> None:
    global _client
    if _client is not None:
        await _client.close()
        _client = None
