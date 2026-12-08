"""``lucy run``: wire the parts built by :mod:`lucy.assembly` into the core and systemd.

:class:`TurnPipeline` handles one turn; :class:`Controller` handles the wing button.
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
    open_jukebox,
    open_logbook,
    open_microphone,
    open_speaker,
    open_voice,
    start_motion,
)
from lucy.config import EXIT_CONFIG, Config, read_system_prompt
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


async def run(config: Config, *, keyboard: bool = False) -> int:
    """Run Lucy until SIGTERM/SIGINT. Returns the process exit code."""
    notifier = SystemdNotifier()
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, stop.set)

    async with AsyncExitStack() as stack:
        notifier.status("loading voice")
        puppeteer = await start_motion(config, stack)  # first: the prompt depends on it
        indicator: Indicator = puppeteer or LogIndicator()
        system_prompt = read_system_prompt(config, LUCY.prompt(moving=puppeteer is not None))
        voice = await open_voice(config, stack, moving=puppeteer is not None)
        tts = voice.tts
        cloud = build_cloud(config)
        stack.push_async_callback(cloud.aclose)
        speaker = open_speaker(config, tts.sample_rate, listener=puppeteer)
        power = build_power(config)
        stack.push_async_callback(power.restore)

        input_screen = SafetyScreen(extra=config.safety.extra_patterns)
        reply_screen = ReplyFilter()
        conversation = Conversation(config.llm.history_exchanges)
        notes = NoteTaker(
            conversation,
            cloud.notes,
            max_words=config.memory.max_words,
            available=cloud.api.reachable,
            screen=NoteScreen(input_screen, reply_screen),
            log_notes=config.turn.log_transcripts,
        )
        stack.push_async_callback(notes.aclose)
        handover = SetupHandover(stop, enabled=config.setup.enabled)
        phrases = PhraseBook(LUCY.lines, tts)
        voice.on_recovery(phrases.forget)  # re-render lines cached in the on-device voice
        pipeline = TurnPipeline(
            stt=cloud.stt,
            chat=cloud.chat,
            tts=tts,
            input_screen=input_screen,
            reply_screen=reply_screen,
            speaker=speaker,
            indicator=indicator,
            phrases=phrases,
            conversation=conversation,
            notes=notes,
            # Closed after the controller, so the last turn is logged before Lucy stops.
            logbook=open_logbook(config, stack),
            volume=Volume(speaker, config.volume),
            music=open_jukebox(config, stack, LUCY.song_intros),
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
    """Answer the wing button until stopped. Returns the exit code."""
    serving = asyncio.create_task(controller.run(button), name="controller")
    stopping = asyncio.create_task(stop.wait(), name="stop")
    await asyncio.wait({serving, stopping}, return_when=asyncio.FIRST_COMPLETED)
    stopping.cancel()
    if not serving.done():
        serving.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await serving
        return 0
    if (error := serving.exception()) is None:
        return 0
    # The controller failed: say so out loud.
    log.error("Lucy stopped: %s", error, exc_info=error)
    with contextlib.suppress(Exception):
        await asyncio.wait_for(pipeline.say(Phrase.NEEDS_HELP), timeout=10.0)
        await asyncio.sleep(0.3)  # let the sound card drain before the speaker closes
    return EXIT_CONFIG if isinstance(error, ConfigError) else 1
