from pydantic_settings import BaseSettings


class RedisSettings(BaseSettings):
    redis_password: str | None = None
    redis_host: str = "redis-master"
    redis_port: int = 6379
    redis_cluster_mode: bool = False


redis_settings = RedisSettings()
