"""Bench test: run both motors forward for a few seconds. Pins are hard-coded, not from the config.

On the Pi:  sudo systemctl stop lucy && sudo /opt/lucy/venv/bin/python scripts/motors_on.py
"""

import argparse
import contextlib
import time
from pathlib import Path

import gpiod
from gpiod.line import Direction, Value

GPIO_CHIP = "/dev/gpiochip0"
PWM_CHIP = Path("/sys/class/pwm/pwmchip0")  # pwm-2chan overlay: channel 0 = GPIO12, 1 = GPIO13
PERIOD_NS = 50_000  # 20 kHz

# EN via PWM, not gpiod: claiming GPIO12/13 as plain GPIO unmuxes the PWM until reboot.
MOTORS = {  # name: (EN PWM channel, forward line, backward line)
    "beak": (0, 22, 23),  # GPIO12 -> 1,2EN   GPIO22 -> 1A   GPIO23 -> 2A
    "body": (1, 24, 25),  # GPIO13 -> 3,4EN   GPIO24 -> 3A   GPIO25 -> 4A
}


def pwm(channel: int, name: str, value: int) -> None:
    (PWM_CHIP / f"pwm{channel}" / name).write_text(str(value))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seconds", type=float, default=2.0, help="keep short: a stalled beak heats up"
    )
    parser.add_argument("--power", type=float, default=1.0, help="0 to 1 (default 1)")
    args = parser.parse_args()
    duty = round(min(1.0, max(0.0, args.power)) * PERIOD_NS)

    if not PWM_CHIP.exists():
        raise SystemExit(f"{PWM_CHIP} missing: run sudo deploy/install.sh --motors and reboot")
    forward = tuple(f for _, f, _ in MOTORS.values())
    backward = tuple(b for _, _, b in MOTORS.values())
    try:
        request = gpiod.request_lines(
            GPIO_CHIP,
            consumer="motors-on-test",
            config={
                forward: gpiod.LineSettings(direction=Direction.OUTPUT, output_value=Value.ACTIVE),
                backward: gpiod.LineSettings(
                    direction=Direction.OUTPUT, output_value=Value.INACTIVE
                ),
            },
        )
    except OSError as error:
        raise SystemExit(
            f"cannot claim lines {forward + backward} (is lucy running?): {error}"
        ) from None

    channels = [channel for channel, _, _ in MOTORS.values()]
    try:
        for channel in channels:
            if not (PWM_CHIP / f"pwm{channel}").exists():
                (PWM_CHIP / "export").write_text(str(channel))
            pwm(channel, "duty_cycle", 0)  # kernel rejects a period shorter than the old duty
            pwm(channel, "period", PERIOD_NS)
            pwm(channel, "enable", 1)
        print(f"beak + body forward at {duty / PERIOD_NS:.0%} for {args.seconds} s (Ctrl+C stops)")
        for channel in channels:
            pwm(channel, "duty_cycle", duty)
        time.sleep(args.seconds)
    except KeyboardInterrupt:
        pass
    finally:
        for channel in channels:
            with contextlib.suppress(OSError):  # channel may never have been exported
                pwm(channel, "duty_cycle", 0)
                pwm(channel, "enable", 0)
        request.set_values(dict.fromkeys(forward + backward, Value.INACTIVE))
        request.release()
        print("motors off")


if __name__ == "__main__":
    main()
