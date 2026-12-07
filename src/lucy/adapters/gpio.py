"""Push-to-talk button and output lines via the GPIO character device (libgpiod v2).

* No polling or threads: the kernel timestamps and debounces edges and wakes the event loop
  via the request fd, so the process sleeps between presses (battery).
* libgpiod, not the deprecated ``RPi.GPIO``/sysfs GPIO, is supported on current Pi OS and Pi 5.
"""

import asyncio
import logging
from collections.abc import AsyncIterator
from datetime import timedelta
from typing import Any

from lucy.core.errors import ConfigError
from lucy.core.types import ButtonEvent

log = logging.getLogger(__name__)


class GpioButton:
    def __init__(
        self, chip: str, line: int, *, active_low: bool = True, debounce_ms: int = 15
    ) -> None:
        self._chip = chip
        self._line = line
        self._active_low = active_low
        self._debounce = timedelta(milliseconds=debounce_ms)

    def _request(self) -> Any:
        import gpiod
        from gpiod.line import Bias, Direction, Edge

        settings = gpiod.LineSettings(
            direction=Direction.INPUT,
            edge_detection=Edge.BOTH,
            # Button wired between pin and ground; the internal pull-up does the rest.
            bias=Bias.PULL_UP if self._active_low else Bias.PULL_DOWN,
            active_low=self._active_low,
            debounce_period=self._debounce,
        )
        try:
            return gpiod.request_lines(
                self._chip, consumer="lucy-button", config={self._line: settings}
            )
        except OSError as error:
            raise ConfigError(
                f"cannot claim button GPIO {self._line} on {self._chip}: {error}"
            ) from error

    async def held(self, seconds: float) -> bool:
        """True if pressed now and held ``seconds`` more (the setup-mode wake-up gesture)."""
        import gpiod

        request = self._request()
        loop = asyncio.get_running_loop()
        released = asyncio.Event()

        def on_readable() -> None:
            for event in request.read_edge_events():
                if event.event_type is event.Type.FALLING_EDGE:
                    released.set()

        try:
            if request.get_value(self._line) != gpiod.line.Value.ACTIVE:
                return False
            loop.add_reader(request.fd, on_readable)
            try:
                async with asyncio.timeout(seconds):
                    await released.wait()
            except TimeoutError:
                return True
            finally:
                loop.remove_reader(request.fd)
            return False
        finally:
            request.release()

    async def events(self) -> AsyncIterator[ButtonEvent]:
        import gpiod

        request = self._request()
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[ButtonEvent] = asyncio.Queue()
        # Logical value (active_low applied): True means pressed.
        state = {"pressed": request.get_value(self._line) == gpiod.line.Value.ACTIVE}
        if state["pressed"]:
            log.warning("button is held at start-up; waiting for it to be released")

        def on_readable() -> None:
            for event in request.read_edge_events():
                pressed = event.event_type is event.Type.RISING_EDGE
                if pressed != state["pressed"]:  # drop duplicate edges surviving debounce
                    state["pressed"] = pressed
                    queue.put_nowait(ButtonEvent(pressed, event.timestamp_ns / 1e9))

        loop.add_reader(request.fd, on_readable)
        log.info("listening for the button on %s line %d", self._chip, self._line)
        try:
            while True:
                yield await queue.get()
        finally:
            loop.remove_reader(request.fd)
            request.release()


class GpioOutput:
    """One output line (a motor driver input), starting off."""

    def __init__(self, chip: str, line: int, *, consumer: str) -> None:
        import gpiod
        from gpiod.line import Direction, Value

        self._active, self._inactive = Value.ACTIVE, Value.INACTIVE
        self._line = line
        try:
            self._request: Any = gpiod.request_lines(
                chip,
                consumer=consumer,
                config={
                    line: gpiod.LineSettings(
                        direction=Direction.OUTPUT, output_value=Value.INACTIVE
                    )
                },
            )
        except OSError as error:
            raise ConfigError(
                f"cannot claim GPIO {line} on {chip} ({consumer}): {error}"
            ) from error

    def set(self, on: bool) -> None:
        self._request.set_value(self._line, self._active if on else self._inactive)

    def close(self) -> None:
        self.set(False)
        self._request.release()
