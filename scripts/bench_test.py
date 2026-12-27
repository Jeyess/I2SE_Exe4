"""Interactive wheels-off-the-ground bench test. THIS MOVES THE CAR'S SERVO AND MOTOR.

    python scripts/bench_test.py

Every step says what it will send and waits for Enter. At any prompt:
    Enter = run    s = skip this step    e = end this section    q = quit
Ctrl+C at any moment stops the car and exits. Stop packets are sent on every exit.
The network settings and packet format come from src/ (CarConfig, CarProtocol).
"""
from __future__ import annotations

import argparse
import os
import signal
import socket
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import CarConfig  # noqa: E402
from src.controller import CarProtocol  # noqa: E402

CENTER = STOP = 0x80
PERIOD_S = 0.05                 # 20 Hz
STOP_S = 0.5                    # stop packets after every step
THROTTLE_S = 0.8
THROTTLE_STEPS = (0x84, 0x86, 0x88, 0x8A, 0x8E, 0x94, 0x9A)
STEERING_STEPS = (("Center", 0x80, 1.0),
                  ("Gentle LEFT", 0x60, 1.0), ("Gentle RIGHT", 0xA0, 1.0),
                  ("FULL LEFT", 0x40, 0.8), ("FULL RIGHT", 0xC0, 0.8))
MORE_LEFT_STEPS = (0x40, 0x38, 0x30, 0x28, 0x20)   # below 0x40 the starter never goes: servo only, motor off
REVERSE_STEPS = (0x7C, 0x7A, 0x78, 0x76, 0x74, 0x72)  # backwards, wheels off the ground
FLOOR_REVERSE_STEPS = (0x72, 0x70, 0x6E, 0x6C)       # backwards on the mat at full right lock (0x76 did not move it)
FLOOR_REVERSE_S = 1.0
LOCK_THROTTLE_STEPS = (0x92, 0x96, 0x97, 0x98, 0x9A)  # on the mat at full left lock; 0x92 (63 %) = today's reference
LOCK_THROTTLE_S = 1.5
SWITCH_PAUSE_S = 0.3            # stop packets between forward and backward, as in a three-point turn
FAILSAFE_DRIVE_S = 1.0
FAILSAFE_MAX_SILENCE_S = 5.0    # then we stop the car ourselves


def set_signals(handler) -> None:
    """Ctrl+C, kill, and closing the terminal all go to `handler`."""
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        if hasattr(signal, name):                # no SIGHUP on Windows
            signal.signal(getattr(signal, name), handler)


def interrupt(signum, frame) -> None:
    set_signals(signal.SIG_IGN)                  # a second Ctrl+C must not cut the stop short
    raise KeyboardInterrupt


class EndSection(Exception):
    pass


class Quit(Exception):
    pass


class Bench:
    def __init__(self, host: str, port: int):
        self.addr = (host, port)
        self.protocol = CarProtocol(CarConfig())
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def drive(self, steering: int, throttle: int, seconds: float) -> None:
        """Send one command at 20 Hz for `seconds`."""
        packet = self.protocol.build_packet(steering, throttle)
        start = time.monotonic()
        for i in range(1, round(seconds / PERIOD_S) + 1):
            self.sock.sendto(packet, self.addr)
            time.sleep(max(0.0, start + i * PERIOD_S - time.monotonic()))

    def stop(self, seconds: float = STOP_S) -> None:
        self.drive(CENTER, STOP, seconds)

    def final_stop(self) -> None:
        """Stop packets that nothing interrupts: ignores Ctrl+C and network errors."""
        set_signals(signal.SIG_IGN)
        packet = self.protocol.build_packet(CENTER, STOP)
        error = None
        for _ in range(20):                      # 1 s
            try:
                self.sock.sendto(packet, self.addr)
                error = None
            except OSError as exc:
                error = exc
            time.sleep(PERIOD_S)
        self.sock.close()
        if error:
            print(f"\n!! STOP PACKETS COULD NOT BE SENT ({error}). SWITCH THE CAR OFF.")
        else:
            print("\nStop packets sent (steer=0x80, throttle=0x80). Done.")


# -- keyboard ------------------------------------------------------------------
def flush_keys() -> None:
    """Drop keys pressed earlier, so a double Enter cannot start the next step."""
    if not sys.stdin.isatty():
        return
    if os.name == "nt":
        import msvcrt
        while msvcrt.kbhit():
            msvcrt.getwch()
    else:
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)


def enter_pressed(timeout: float) -> bool:
    """Wait up to `timeout` seconds for Enter."""
    if os.name == "nt":
        import msvcrt
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if msvcrt.kbhit():
                key = msvcrt.getwch()
                if key == "\x03":
                    raise KeyboardInterrupt
                if key == "\r":
                    return True
            time.sleep(0.005)
        return False
    import select
    if select.select([sys.stdin], [], [], timeout)[0]:
        sys.stdin.readline()
        return True
    return False


def confirm(text: str) -> bool:
    """Describe a step and wait. True = run it, False = skip it."""
    print(f"\n  NEXT: {text}")
    while True:
        flush_keys()
        key = input("  [Enter]=run  s=skip  e=end section  q=quit > ").strip().lower()
        if key == "":
            return True
        if key == "s":
            return False
        if key == "e":
            raise EndSection
        if key == "q":
            raise Quit
        print("  Not understood; nothing was sent.")


# -- the four sections ---------------------------------------------------------
def stop_check(b: Bench) -> None:
    if confirm("STOP packets (steer=0x80, throttle=0x80) for 1.5 s. The wheels must stay still."):
        b.stop(1.5)


def steering(b: Bench) -> None:
    for name, value, seconds in STEERING_STEPS:
        if confirm(f"{name}: steer=0x{value:02X}, throttle=0x80 (stopped) for {seconds} s, "
                   f"then center for {STOP_S} s."):
            b.drive(value, STOP, seconds)
            b.stop()


def throttle_sweep(b: Bench) -> None:
    print("  Note the LOWEST value that turns the wheels, and whether they turn FORWARD.")
    for value in THROTTLE_STEPS:
        if confirm(f"MOTOR: throttle=0x{value:02X}, steer=0x80 for {THROTTLE_S} s, "
                   f"then stop packets for {STOP_S} s."):
            b.drive(CENTER, value, THROTTLE_S)
            b.stop()


def ask_throttle() -> int:
    low, high, default = THROTTLE_STEPS[0], THROTTLE_STEPS[-1], 0x8A
    while True:
        flush_keys()
        text = input(f"\n  Throttle for this check, in hex 0x{low:02X}-0x{high:02X} "
                     f"[Enter = 0x{default:02X}] > ").strip()
        try:
            value = int(text, 16) if text else default
        except ValueError:
            value = -1
        if low <= value <= high:
            return value
        print("  Not a value in that range; nothing was sent.")


def failsafe(b: Bench) -> None:
    value = ask_throttle()
    if not confirm(f"MOTOR: throttle=0x{value:02X}, steer=0x80 for {FAILSAFE_DRIVE_S} s, then SILENCE "
                   f"(no stop packet).\n        Press Enter the moment the wheels stop. After "
                   f"{FAILSAFE_MAX_SILENCE_S:.0f} s without Enter, stop packets are sent anyway."):
        return
    b.drive(CENTER, value, FAILSAFE_DRIVE_S)
    silent_since = time.monotonic()
    flush_keys()
    print("  >>> SILENT NOW. Press Enter when the wheels stop <<<", flush=True)
    stopped = enter_pressed(FAILSAFE_MAX_SILENCE_S)
    elapsed = time.monotonic() - silent_since
    b.stop()
    if stopped:
        print(f"  Wheels stopped about {elapsed:.2f} s after sending ended "
              f"(includes your reaction time and motor coasting).")
    else:
        print(f"  No Enter within {FAILSAFE_MAX_SILENCE_S:.0f} s; stop packets sent. If the wheels were "
              f"still turning, the car did NOT stop itself in that time.")


def more_left(b: Bench) -> None:
    print("  The car turns right with ~13 cm radius but left only with ~21 cm. Do smaller bytes help?\n"
          "  Motor stays off. Watch the front wheels: note the LAST value that still turns them further.\n"
          "  If the servo buzzes or the wheels stop moving, press e and use the value before it.")
    for value in MORE_LEFT_STEPS:
        if confirm(f"LEFT: steer=0x{value:02X}, throttle=0x80 (stopped) for 0.8 s, then center for {STOP_S} s."):
            b.drive(value, STOP, 0.8)
            b.stop()


def reverse_sweep(b: Bench) -> None:
    print("  Bytes below 0x80 should drive BACKWARDS (three-point turns). Wheels off the ground:\n"
          "  note the byte closest to 0x80 that still turns the wheels backwards.\n"
          "  If any value turns them FORWARD, press q: throttle_invert or the protocol is not as expected.")
    for value in REVERSE_STEPS:
        if confirm(f"MOTOR BACKWARDS: throttle=0x{value:02X}, steer=0x80 for {THROTTLE_S} s, "
                   f"then stop packets for {STOP_S} s."):
            b.drive(CENTER, value, THROTTLE_S)
            b.stop()
    value = 0x76
    if confirm(f"SWITCH: forward 0x8E for 0.6 s, stop packets {SWITCH_PAUSE_S} s, then backwards 0x{value:02X} "
               f"at full right (steer=0xC0) for 1.0 s. The wheels must turn backwards after the short pause\n"
               f"        (some speed controllers brake first and need a second command to reverse)."):
        b.drive(CENTER, 0x8E, 0.6)
        b.drive(CENTER, STOP, SWITCH_PAUSE_S)
        b.drive(0xC0, value, 1.0)
        b.stop()
    floor_reverse(b)


def reverse_speed_for(value: int) -> float:
    """The controller's reverse_speed (%) that sends ``value``, with the configured reverse bytes."""
    c = CarConfig()
    low, high = c.throttle_stop - c.reverse_min_moving, c.throttle_stop - c.reverse_max
    return 100.0 * (c.throttle_stop - value - low) / (high - low)


def floor_reverse(b: Bench) -> None:
    print("\n  ON THE MAT now, at least 15 cm clear behind the car, wheels straight on the ground. Mark where the\n"
          "  rear bumper is before each step, measure how far it rolled back, and put the car back.\n"
          "  Wanted: the byte closest to 0x80 that rolls it back cleanly ~5-8 cm in 1 s. Press e to stop early.")
    for value in FLOOR_REVERSE_STEPS:
        if value < CarConfig().reverse_max:
            print(f"  0x{value:02X} is below car.reverse_max (0x{CarConfig().reverse_max:02X}); not sent.")
            continue
        if confirm(f"FLOOR BACKWARDS: steer=0xC0 (full right), throttle=0x{value:02X} for {FLOOR_REVERSE_S} s, "
                   f"then stop packets for {STOP_S} s.\n        (= controller.reverse_speed "
                   f"{reverse_speed_for(value):.1f} %)"):
            b.drive(0xC0, STOP, 0.3)                 # wheels to full lock first, standing
            b.drive(0xC0, value, FLOOR_REVERSE_S)
            b.stop()
    print("  Put the chosen byte's speed and the distance (m) per second in my.json, e.g. for 0x6E and 6 cm:\n"
          f'  {{"controller": {{"reverse_speed": {reverse_speed_for(0x6E):.1f}, "reverse_mps": 0.06}}}}')


def speed_for(value: int) -> float:
    """The controller's speed (%) that sends ``value`` forward."""
    c = CarConfig()
    return 100.0 * (value - c.throttle_min_moving) / (c.throttle_max - c.throttle_min_moving)


def lock_throttle(b: Bench) -> None:
    steer = CarConfig().steering_min
    print("\n  ON THE MAT, wheels on the ground, at least 40 cm clear all round: at full left lock the car\n"
          "  circles with a ~16 cm radius. Before each step mark the car's position and heading; after it note\n"
          "  how far round the circle it got (e.g. a quarter = 90 deg ~ 25 cm) and whether it rolled smoothly,\n"
          "  stalled, or the tyres broke loose and it suddenly surged. Put it back between steps.\n"
          f"  Speed in cm/s = degrees / 360 * 100 cm / {LOCK_THROTTLE_S} s. Today 45-58 % gives ~2.5, 63 % ~3.7 cm/s.\n"
          "  Press e to stop early (e.g. after a surge).")
    for value in LOCK_THROTTLE_STEPS:
        if confirm(f"FULL LEFT: steer=0x{steer:02X}, throttle=0x{value:02X} (= speed {speed_for(value):.0f} %) "
                   f"for {LOCK_THROTTLE_S} s, then stop packets for {STOP_S} s."):
            b.drive(steer, STOP, 0.3)                # wheels to full lock first, standing
            b.drive(steer, value, LOCK_THROTTLE_S)
            b.stop()


SECTIONS = (("1. Stop check", stop_check), ("2. Steering", steering),
            ("3. Throttle sweep", throttle_sweep), ("4. Signal-loss failsafe", failsafe),
            ("5. More left lock (servo only)", more_left), ("6. Reverse (three-point turns)", reverse_sweep),
            ("7. Throttle at full lock (on the mat)", lock_throttle))


def main() -> int:
    cfg = CarConfig()
    ap = argparse.ArgumentParser(description="Interactive wheels-off-the-ground bench test")
    ap.add_argument("--host", default=cfg.ip)
    ap.add_argument("--port", type=int, default=cfg.control_port)
    ap.add_argument("--section", type=int, choices=range(1, len(SECTIONS) + 1),
                    help="run only this section, e.g. 6 (reverse) or 7 (full-lock throttle)")
    args = ap.parse_args()

    bench = Bench(args.host, args.port)
    set_signals(interrupt)       # set explicitly: Python skips this if the parent ignored Ctrl+C
    try:
        print(f"Bench test -> UDP {args.host}:{args.port}, 20 Hz")
        print("WHEELS OFF THE GROUND, fingers and cables clear, phone app closed.")
        print("Ctrl+C at any moment = stop the car and exit.")
        for title, section in SECTIONS if args.section is None else SECTIONS[args.section - 1:args.section]:
            print(f"\n=== {title} ===")
            try:
                section(bench)
            except EndSection:
                print("  Section ended.")
        return 0
    except (KeyboardInterrupt, EOFError, Quit):
        return 130
    except OSError as exc:
        print(f"\nNetwork error: {exc}")
        return 1
    finally:
        bench.final_stop()


if __name__ == "__main__":
    sys.exit(main())
