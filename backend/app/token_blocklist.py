"""Redis-based JWT Token Blocklist for explicit logout / revocation.

Redis is initialized LAZILY inside each function call, not at import time.
This prevents Celery workers from crashing if Redis is unavailable at startup.
"""

import logging
import time

logger = logging.getLogger(__name__)

_redis_client = None
_retry_at = 0.0  # after a failure, do not try again before this time


def _mark_down() -> None:
    """Every signed-in request asks Redis, and each failed try blocks for seconds."""
    global _redis_client, _retry_at
    _redis_client = None
    _retry_at = time.monotonic() + 10


def _get_redis():
    """Lazy-initialize and return the Redis client singleton."""
    global _redis_client
    if _redis_client is not None:
        return _redis_client
    if time.monotonic() < _retry_at:
        return None
    try:
        import redis
        from app.config import settings
        _redis_client = redis.from_url(
            settings.REDIS_URL,
            decode_responses=True,
            socket_connect_timeout=1,
            socket_timeout=1,
        )
        # Test connectivity immediately on first use
        _redis_client.ping()
    except Exception as e:
        logger.warning(f"Token blocklist Redis unavailable: {e}. Revocation disabled.")
        _mark_down()
    return _redis_client


def block_token(jti: str, expires_in_seconds: int) -> None:
    """Add a token's JTI to the blocklist until it expires."""
    client = _get_redis()
    if not client:
        return
    try:
        client.setex(f"blocklist:{jti}", max(1, expires_in_seconds), "revoked")
    except Exception as e:
        logger.error(f"Failed to block token {jti}: {e}")
        _mark_down()


def is_token_blocked(jti: str) -> bool:
    """Check if a token's JTI is in the blocklist."""
    client = _get_redis()
    if not client:
        return False
    try:
        return client.exists(f"blocklist:{jti}") == 1
    except Exception as e:
        logger.error(f"Failed to check token {jti} against blocklist: {e}")
        _mark_down()
        return False
