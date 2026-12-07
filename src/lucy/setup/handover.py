"""How a running Lucy hands over to setup mode.

:func:`request_setup` touches a file in her runtime directory; ``lucy-setup.path`` then starts
``lucy-setup.service``, which stops Lucy while it runs and restarts her afterwards. Asked by:

- holding her wing at wake-up (:func:`hand_over_at_wake_up`);
- the knock + "enter setup mode" (:mod:`lucy.core.knock`), via :class:`SetupHandover`.
"""

import asyncio
import contextlib
import logging
import os
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Protocol, runtime_checkable

from lucy.config import Config
from lucy.core.errors import ConfigError, LucyError
from lucy.core.ports import Button

log = logging.getLogger(__name__)

SETUP_REQUEST = "setup-request"
"""Touched in Lucy's runtime directory (/run/lucy) to ask for setup mode."""
SETUP_HANDOVER_S = 30.0


def _setup_request(environ: Mapping[str, str]) -> Path | None:
    """The request file; None unless running as lucy.service."""
    runtime = environ.get("RUNTIME_DIRECTORY")  # set by RuntimeDirectory= in lucy.service
    return Path(runtime.split(":")[0]) / SETUP_REQUEST if runtime else None


def request_setup(environ: Mapping[str, str] = os.environ) -> bool:
    """Ask systemd for setup mode. False if Lucy is not running as lucy.service."""
    request = _setup_request(environ)
    if request is None:
        log.warning("setup mode can only start when Lucy runs as lucy.service")
        return False
    try:
        request.touch()
    except OSError as error:
        log.warning("could not ask for setup mode: %s", error)
        return False
    return True


class SetupHandover:
    """Asks systemd for setup mode and waits for it to stop Lucy (``stop`` gets set)."""

    def __init__(
        self,
        stop: asyncio.Event,
        environ: Mapping[str, str] = os.environ,
        *,
        enabled: bool = True,
        wait_s: float = SETUP_HANDOVER_S,
    ) -> None:
        self._stop = stop
        self._environ = environ
        self._enabled = enabled
        self._wait_s = wait_s

    @property
    def available(self) -> bool:
        """False on a laptop, without her systemd service, or with ``setup.enabled`` off."""
        return self._enabled and _setup_request(self._environ) is not None

    async def start(self) -> bool:
        """Ask for setup mode and wait to be stopped for it. False if nothing came of it."""
        if not self._enabled or not request_setup(self._environ):
            return False
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._stop.wait(), self._wait_s)  # systemd stops Lucy
        if self._stop.is_set():
            return True
        log.warning("setup mode did not start (is lucy-setup.path installed and running?)")
        request = _setup_request(self._environ)
        if request is not None:
            # Withdraw it so it cannot start setup mode unexpectedly later.
            with contextlib.suppress(OSError):
                request.unlink(missing_ok=True)
        return False


@runtime_checkable
class HoldableButton(Protocol):
    """A button that can tell whether it is held right now (the GPIO wing button)."""

    async def held(self, seconds: float) -> bool: ...


async def hand_over_at_wake_up(
    config: Config,
    button: Button,
    handover: SetupHandover,
    announce: Callable[[], Awaitable[None]],
) -> bool:
    """Hand over to setup mode if her wing is held at wake-up. True once systemd stops her."""
    hold_s = config.setup.hold_to_start_s
    if not config.setup.enabled or hold_s <= 0 or not isinstance(button, HoldableButton):
        return False
    try:
        if not await button.held(hold_s):
            return False
    except ConfigError as error:  # line busy; reported when she listens
        log.warning("could not check the wing for the setup gesture: %s", error)
        return False
    log.info("wing held while waking up: asking for setup mode")
    with contextlib.suppress(LucyError):
        await announce()
    if await handover.start():
        log.info("Lucy is resting while setup mode runs")
        return True
    log.warning("carrying on as usual, without setup mode")
    return False
