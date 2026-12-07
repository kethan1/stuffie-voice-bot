"""Domain errors; adapters translate library failures into these."""

import math
import time
from collections.abc import Callable

from lucy.core.types import Concern


class LucyError(Exception):
    """Base for every error Lucy knows how to explain."""


class ConfigError(LucyError):
    """Invalid configuration file or environment."""


class AudioDeviceError(LucyError):
    """A microphone or speaker could not be opened or used."""


class ServiceError(LucyError):
    """A remote AI service failed: bad status, malformed reply, or timeout."""


class ServiceUnreachable(ServiceError):
    """The network or service host could not be reached."""


class AuthenticationError(ServiceError):
    """Missing, wrong, or revoked API key."""


class RateLimited(ServiceError):
    """The service asked us to slow down."""

    def __init__(self, message: str, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class ContentRefused(ServiceError):
    """A content screen refused the text; retrying cannot help.

    A service's own screen gives no reason, so ``concern`` defaults to OFF_LIMITS.
    """

    def __init__(
        self,
        message: str,
        concern: Concern = Concern.OFF_LIMITS,
        reasons: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.concern = concern
        self.reasons = reasons


class Backoff:
    """How long to leave a failing service alone, and whether it was failing."""

    def __init__(self, rest_s: float, clock: Callable[[], float] = time.monotonic) -> None:
        self._rest_s = rest_s
        self._clock = clock
        self._until = -math.inf
        self.failing = False

    @property
    def resting(self) -> bool:
        return self._clock() < self._until

    def failed(self, error: Exception, rest_s: float | None = None) -> float:
        """Start resting (at least as long as a rate limit asks); returns the seconds."""
        rest = self._rest_s if rest_s is None else rest_s
        if isinstance(error, RateLimited) and error.retry_after_s:
            rest = max(rest, error.retry_after_s)
        self._until = self._clock() + rest
        self.failing = True
        return rest

    def succeeded(self) -> bool:
        """True if this ends a run of failures."""
        recovered, self.failing = self.failing, False
        return recovered
