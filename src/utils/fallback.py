"""Fixed fallbacks for optional stages: which failures allow one, and how each is recorded."""

from __future__ import annotations

import logging

from utils.errors import ProviderError, TransientProviderError
from utils.request_context import StageFallback, current_operations, current_request_id

logger = logging.getLogger(__name__)

# An optional stage falls back after a timeout or a provider failure its retry didn't clear.
# MongoDB failures are never in this set: the database is the authorization source.
FALLBACK_ERRORS = (TimeoutError, ProviderError)


def record_fallback(stage: str, error: TimeoutError | ProviderError) -> None:
    """Log the fallback and keep it for the handler's ``rag.stage.fallback`` event."""

    reason = fallback_reason(error)
    logger.warning(
        "The %s stage fell back (%s)",
        stage,
        reason,
        extra={"request_id": current_request_id(), "error_code": type(error).__name__},
    )
    collector = current_operations()
    if collector is not None:
        collector.fallbacks.append(
            StageFallback(stage=stage, reason=reason, strategy=collector.strategy)
        )


def fallback_reason(error: TimeoutError | ProviderError) -> str:
    if isinstance(error, TimeoutError):
        return "timeout"
    if isinstance(error, TransientProviderError):
        return "transient"
    return "failed"
