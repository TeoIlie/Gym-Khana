"""Drive the car by hand with an Xbox controller (Linux joystick API, /dev/input/jsN).

Controls:
    Left stick left/right   steering
    Right stick up/down     target speed (forward up to MAX_FWD_SPEED, reverse up to MAX_REV_SPEED)
    Menu (≡)                reset to the start line
    Ctrl+C                  quit

Leaving the track or hitting the env's step limit does not end the run: the car keeps driving
(off-track included) until you reset with Menu or quit. The one automatic reset is a spin past
SPIN_RESET_SLIP: the STD tire model is only valid while the car moves forward relative to its
heading (|slip| < pi/2), and beyond that it gains energy and never settles.

Run from the repo root:
    python -m examples.teleop_example [--device /dev/input/js1] [--map Drift]
"""

import argparse
import os
import struct

import gymnasium as gym
import numpy as np

from examples.controllers import get_config
from train.config.env_config import get_env_id

MAX_FWD_SPEED = 5.0  # [m/s]
MAX_REV_SPEED = 2.0  # [m/s]
SPEED_RATE = 3.0  # [m/s^2] max change of the commanded speed
DEADZONE = 0.1  # fraction of full stick travel ignored around centre
PRINT_EVERY = 50  # steps between status prints
SPIN_RESET_SLIP = np.pi / 2  # [rad] auto-reset when |slip| exceeds this (STD model breaks down past it)

# Joystick axis indices. On the PowerA Xbox Series X controller the physical sticks report swapped
# relative to the standard xpad layout (where 0/1 = left stick, 3/4 = right stick).
AXIS_STEER = 3  # left stick, left/right
AXIS_THROTTLE = 1  # right stick, up/down
BUTTON_MENU = 7

JS_EVENT_BUTTON = 0x01
JS_EVENT_AXIS = 0x02
JS_EVENT_INIT = 0x80
JS_EVENT_FORMAT = "IhBB"  # time [ms], value, type, number
JS_EVENT_SIZE = struct.calcsize(JS_EVENT_FORMAT)


class XboxController:
    """Non-blocking reader for a Linux joystick device."""

    def __init__(self, path: str, deadzone: float = DEADZONE):
        self.fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        self.deadzone = deadzone
        self.axes: dict[int, float] = {}
        self.buttons: dict[int, int] = {}
        self._pressed: set[int] = set()  # buttons pressed since the last poll
        self.poll()  # consume the initial-state events the driver sends on open

    def poll(self) -> None:
        """Read all pending events and update the stored state."""
        self._pressed.clear()
        while True:
            try:
                data = os.read(self.fd, JS_EVENT_SIZE)
            except BlockingIOError:
                return
            if len(data) < JS_EVENT_SIZE:
                return
            _, value, ev_type, number = struct.unpack(JS_EVENT_FORMAT, data)
            is_init = bool(ev_type & JS_EVENT_INIT)
            ev_type &= ~JS_EVENT_INIT
            if ev_type == JS_EVENT_AXIS:
                self.axes[number] = value / 32767.0
            elif ev_type == JS_EVENT_BUTTON:
                self.buttons[number] = value
                if value and not is_init:
                    self._pressed.add(number)

    def axis(self, number: int) -> float:
        """Axis value in [-1, 1] with the deadzone removed and the rest rescaled to full range."""
        v = self.axes.get(number, 0.0)
        if abs(v) < self.deadzone:
            return 0.0
        return float(np.sign(v) * (abs(v) - self.deadzone) / (1.0 - self.deadzone))

    def was_pressed(self, number: int) -> bool:
        return number in self._pressed

    def close(self) -> None:
        os.close(self.fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="/dev/input/js1", help="joystick device (default: /dev/input/js1)")
    parser.add_argument("--map", default="Drift", help="map name (default: Drift)")
    args = parser.parse_args()

    try:
        pad = XboxController(args.device)
    except OSError as e:
        raise SystemExit(
            f"Could not open {args.device}: {e}\nCheck it exists (ls /dev/input/js*) and you are in the 'input' group."
        )

    config = get_config(map=args.map)  # same config as controller_example.py; normalize_act=False
    env = gym.make(get_env_id(), config=config, render_mode="human")
    s_max = config["params"]["s_max"]
    dt = config["timestep"]
    reset_options = {"frenet_states": {"s": 0.0, "v": 0.0}}

    print("Xbox Teleop")
    print("===========")
    print(f"  Left stick X : steering (±{s_max:.2f} rad)")
    print(f"  Right stick Y: speed (+{MAX_FWD_SPEED} / -{MAX_REV_SPEED} m/s, ramp {SPEED_RATE} m/s^2)")
    print("  Menu         : reset")
    print("  Ctrl+C       : quit")
    print()

    try:
        _, info = env.reset(options=reset_options)
        speed_cmd = 0.0
        step = 0
        while True:
            pad.poll()
            if pad.was_pressed(BUTTON_MENU):
                print("Reset")
                _, info = env.reset(options=reset_options)
                speed_cmd = 0.0
                continue

            steer = -pad.axis(AXIS_STEER) * s_max  # stick left (negative) -> positive steer (left turn)
            stick_y = -pad.axis(AXIS_THROTTLE)  # stick up is negative on the device
            target_speed = stick_y * (MAX_FWD_SPEED if stick_y >= 0 else MAX_REV_SPEED)
            max_delta = SPEED_RATE * dt
            speed_cmd += float(np.clip(target_speed - speed_cmd, -max_delta, max_delta))

            # terminated (off track) and truncated (step limit) are ignored: keep driving until Ctrl+C
            _, _, terminated, _, info = env.step(np.array([[steer, speed_cmd]]))
            env.render()
            step += 1

            vs = info["agent_0"]["vehicle_state"]
            if abs(vs["slip"]) > SPIN_RESET_SLIP:
                print(f"Spun out (slip={vs['slip']:+.2f} rad), resetting")
                _, info = env.reset(options=reset_options)
                speed_cmd = 0.0
                continue

            if step % PRINT_EVERY == 0:
                fr = info["agent_0"]["frenet"]
                print(
                    f"cmd v={speed_cmd:5.2f} steer={steer:+.3f} | v_x={vs['v_x']:5.2f} "
                    f"slip={vs['slip']:+.3f} yaw_rate={vs['yaw_rate']:+.3f} | s={fr['s']:6.1f} ey={fr['ey']:+.2f}"
                    f"{'  [OFF TRACK]' if terminated else ''}"
                )
    except KeyboardInterrupt:
        pass
    finally:
        pad.close()
        env.close()


if __name__ == "__main__":
    main()
