"""How a running Lucy makes way for setup mode.

She asks systemd for it: :func:`request_setup` writes a file into her runtime directory,
``lucy-setup.path`` starts ``lucy-setup.service``, and that stops Lucy while it runs and
wakes her afterwards. There are two ways to ask while she is running:

* holding her wing while she wakes up (:func:`hand_over_at_wake_up`), and
* the knock and the words "enter setup mode" while she is awake (:mod:`lucy.core.knock`),
  through :class:`SetupHandover`, the turn pipeline's
  :class:`~lucy.core.ports.SetupStarter`.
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
"""Written into Lucy's runtime directory (/run/lucy) to ask for setup mode."""
SETUP_HANDOVER_S = 30.0


def _setup_request(environ: Mapping[str, str]) -> Path | None:
    """The file that asks for setup mode. None if Lucy is not running as lucy.service."""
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
    """Asks systemd for setup mode, and waits for it to stop Lucy: ``stop`` is set when
    that happens."""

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
            # Taken back, so that it cannot start setup mode out of the blue later on.
            with contextlib.suppress(OSError):
                request.unlink(missing_ok=True)
        return False


@runtime_checkable
class HoldableButton(Protocol):
    """A button that can tell whether it is being held right now (the wing button on GPIO)."""

    async def held(self, seconds: float) -> bool: ...


async def hand_over_at_wake_up(
    config: Config,
    button: Button,
    handover: SetupHandover,
    announce: Callable[[], Awaitable[None]],
) -> bool:
    """If her wing is held while she wakes up, ``announce`` it and hand over to setup mode.

    True once systemd is stopping her for it.
    """
    hold_s = config.setup.hold_to_start_s
    if not config.setup.enabled or hold_s <= 0 or not isinstance(button, HoldableButton):
        return False
    try:
        if not await button.held(hold_s):
            return False
    except ConfigError as error:  # the button line is busy: Lucy reports it when she listens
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
