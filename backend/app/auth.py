"""API key check for /api/* routes (ADR 0016)."""

import logging
import secrets
from typing import Annotated

from fastapi import Header, HTTPException

from app.config import get_settings

logger = logging.getLogger(__name__)

UNAUTHORIZED_MESSAGE = "Missing or invalid API key."


def require_api_key(
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> None:
    """Reject the request with 401 unless it carries the configured key.

    Fails closed: with no `API_KEY` configured every request is rejected, even
    one that sends an empty header. `AUTH_DISABLED=true` skips the check
    (local development only). The message never says which part was wrong.
    """
    settings = get_settings()
    if settings.auth_disabled:
        return

    expected = settings.api_key
    if not expected:
        logger.warning("API_KEY is not set and AUTH_DISABLED is false: rejecting")
    elif x_api_key is not None and secrets.compare_digest(
        x_api_key.encode(), expected.encode()
    ):
        return  # constant-time comparison; bytes so non-ASCII input cannot raise

    raise HTTPException(
        status_code=401,
        detail=UNAUTHORIZED_MESSAGE,
        headers={"WWW-Authenticate": "ApiKey"},
    )
