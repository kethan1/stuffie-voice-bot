"""``lucy run``: put Lucy together and let her answer her wing until she is told to stop.

Each part is built from the configuration by :mod:`lucy.assembly`. This module only
connects them: the parts into the core (:class:`TurnPipeline` for one turn,
:class:`Controller` for the wing button), and the whole into systemd.
"""

import asyncio
import contextlib
import logging
import signal
from contextlib import AsyncExitStack

from lucy import __version__
from lucy.adapters.console import LogIndicator
from lucy.assembly import (
    build_button,
    build_cloud,
    build_power,
    open_logbook,
    open_microphone,
    open_speaker,
    open_voice,
    start_motion,
)
from lucy.config import Config, read_system_prompt
from lucy.core.controller import Controller, Earcons
from lucy.core.conversation import Conversation
from lucy.core.errors import ConfigError
from lucy.core.notes import NoteTaker
from lucy.core.phrases import Phrase, PhraseBook
from lucy.core.pipeline import TurnPipeline
from lucy.core.ports import Button, Indicator
from lucy.core.safety import NoteScreen, ReplyFilter, SafetyScreen
from lucy.core.tasks import BackgroundTasks
from lucy.core.volume import Volume
from lucy.persona import LUCY
from lucy.platform.systemd import SystemdNotifier
from lucy.setup.handover import SetupHandover, hand_over_at_wake_up

log = logging.getLogger(__name__)

EXIT_CONFIG = 78  # EX_CONFIG: systemd is told not to restart on this (see lucy.service)


async def run(config: Config, *, keyboard: bool = False) -> int:
    """Run Lucy until SIGTERM/SIGINT. Returns the process exit code."""
    notifier = SystemdNotifier()
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, stop.set)

    async with AsyncExitStack() as stack:
        notifier.status("loading voice")
        puppeteer = await start_motion(config, stack)  # her prompt says whether she can move
        indicator: Indicator = puppeteer or LogIndicator()
        system_prompt = read_system_prompt(config, LUCY.prompt(moving=puppeteer is not None))
        voice = await open_voice(config, stack, moving=puppeteer is not None)
        tts = voice.tts
        cloud = build_cloud(config)
        stack.push_async_callback(cloud.aclose)
        speaker = open_speaker(config, tts.sample_rate, listener=puppeteer)
        power = build_power(config)
        stack.push_async_callback(power.restore)

        moderator, reply_screen = SafetyScreen(extra=config.safety.extra_patterns), ReplyFilter()
        conversation = Conversation(config.llm.history_exchanges)
        notes = NoteTaker(
            conversation,
            cloud.notes,
            max_words=config.memory.max_words,
            available=cloud.api.reachable,
            screen=NoteScreen(moderator, reply_screen),
            log_notes=config.turn.log_transcripts,
        )
        stack.push_async_callback(notes.aclose)
        handover = SetupHandover(stop, enabled=config.setup.enabled)
        phrases = PhraseBook(LUCY.lines, tts)
        voice.on_recovery(phrases.forget)  # lines cached in the on-device voice: render again
        pipeline = TurnPipeline(
            stt=cloud.stt,
            chat=cloud.chat,
            tts=tts,
            moderator=moderator,
            reply_screen=reply_screen,
            speaker=speaker,
            indicator=indicator,
            phrases=phrases,
            conversation=conversation,
            notes=notes,
            # Closed after the controller (the stack unwinds backwards), so the last turn's
            # row is on the card before Lucy stops.
            logbook=open_logbook(config, stack),
            volume=Volume(speaker, config.volume),
            setup=handover,
            system_prompt=system_prompt,
            settings=config.turn,
        )
        controller = Controller(
            pipeline=pipeline,
            mic=open_microphone(config, max_seconds=config.session.max_record_s + 1.0),
            speaker=speaker,
            indicator=indicator,
            power=power,
            conversation=conversation,
            warmers=[cloud.api, *voice.warmers],
            earcons=Earcons.generate(tts.sample_rate, volume=config.session.earcon_volume),
            settings=config.session,
        )
        stack.push_async_callback(controller.close)

        background = BackgroundTasks()
        stack.push_async_callback(background.cancel_all)
        background.spawn(notifier.watchdog(), "watchdog")
        background.spawn(phrases.preload(), "warm-up")
        button = build_button(config, keyboard=keyboard)

        notifier.ready(f"Lucy {__version__} is awake")
        log.info(
            "Lucy %s is awake (voice: %s; %s)",
            __version__,
            voice.name,
            "moving" if puppeteer is not None else "keeping still",
        )
        if await hand_over_at_wake_up(
            config, button, handover, announce=lambda: pipeline.say(Phrase.SETUP)
        ):
            notifier.stopping()
            return 0
        exit_code = await _serve(controller, button, pipeline, stop)
        notifier.stopping()
        log.info("Lucy is going to sleep")
    return exit_code


async def _serve(
    controller: Controller, button: Button, pipeline: TurnPipeline, stop: asyncio.Event
) -> int:
    """Answer the wing button until Lucy is told to stop. Returns the exit code."""
    serving = asyncio.create_task(controller.run(button), name="controller")
    stopping = asyncio.create_task(stop.wait(), name="stop")
    await asyncio.wait({serving, stopping}, return_when=asyncio.FIRST_COMPLETED)
    stopping.cancel()
    if serving.done():
        return await _explain_failure(serving, pipeline)
    serving.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await serving
    return 0


async def _explain_failure(serving: asyncio.Task[None], pipeline: TurnPipeline) -> int:
    """The controller stopped by itself: say so out loud, then report the exit status."""
    error = serving.exception()
    if error is None:
        return 0
    log.error("Lucy stopped: %s", error, exc_info=error)
    with contextlib.suppress(Exception):
        await asyncio.wait_for(pipeline.say(Phrase.NEEDS_HELP), timeout=10.0)
        await asyncio.sleep(0.3)  # let the sound card drain before the speaker closes
    return EXIT_CONFIG if isinstance(error, ConfigError) else 1
