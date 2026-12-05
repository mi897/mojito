"""Watch the scripted trot or a learned policy walk in the MuJoCo viewer, with a control window to switch between them live.

    uv run --extra sim python scripts/locomotion/watch_policy.py      (or: just watch)

The control window has a dropdown of controllers (the scripted trot, every weights/locomotion_policy*.npz and every
weights/foot_policy/<arm>/locomotion_policy*.npz), switched on the fly, plus the speed, yaw-rate, roll and pitch commands
(only policies trained with an attitude set point answer to the last two), playback speed, randomisation
and a reset button. Runs the CPU LocomotionEnv (the one the policies are evaluated on). The scripted trot is the zero action of
a residual policy, which adds foot offsets to it; a foot-position policy places the feet itself. Switching between the two
kinds, or between the closed-form and the network IK, restarts the robot; otherwise it keeps walking. Resets when the robot falls. Close either window to quit. Needs mujoco, tkinter and a display; writes no results.
"""
import argparse
import collections
import os
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import mujoco
import mujoco.viewer
import numpy as np

from mojito.locomotion.env import CONTROL_PERIOD, LocomotionEnv
from mojito.locomotion.policy import MLPPolicy
from mojito.locomotion.rollout import config_for
from mojito.results import repo_path

SCRIPTED = "Scripted trot"
# folder in weights/foot_policy/ -> how that arm's policies were trained (docs/STAGE2.md, package 7)
FOOT_POLICY_ARMS = {"network": "PPO from imitation (IK network)", "analytic": "PPO from imitation (closed-form IK)",
                    "scratch": "PPO from random weights, imitation's settings",
                    "scratch_default": "PPO from random weights, default settings",
                    "level_pilot": "level set point, pilot", "level": "level set point", "setpoints": "set points within 5 degrees",
                    "long": "PPO from imitation, long run without the attitude term"}


def controller_names() -> dict:
    """Display name -> weights path (None for the scripted trot)."""
    controllers = {SCRIPTED: None}
    for path in sorted(Path(repo_path("weights")).glob("locomotion_policy*.npz")):
        stem = path.stem.removeprefix("locomotion_policy").strip("_")
        if "imitation" in stem:
            label = "Foot positions, imitation, seed " + stem.rsplit("seed", 1)[-1]
        else:
            label = "ES policy (CPU)" if not stem else (
                "PPO (GPU)" + (", margin reward" if "margin" in stem else "") + ", seed " + stem.rsplit("seed", 1)[-1])
        controllers[label] = path
    for path in sorted(Path(repo_path("weights", "foot_policy")).glob("*/locomotion_policy*.npz")):
        arm = path.parent.name
        tag, seed = path.stem.removeprefix("locomotion_policy_ppo_gpu_foot_").rsplit("_seed", 1)
        variant = tag.removeprefix(arm).strip("_")  # a folder may hold several settings, as the pilots do
        controllers[f"Foot positions, {FOOT_POLICY_ARMS.get(arm, arm)}{f' [{variant}]' if variant else ''}, seed {seed}"] = path
    return controllers


class Controls:
    """The Tk control window. Read by the simulation loop every control step."""

    def __init__(self, names, initial, vx):
        self.root = tk.Tk()
        self.root.title("Mojito controls")
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        self.closed = False
        self.reset_requested = False
        frame = ttk.Frame(self.root, padding=10)
        frame.grid()
        ttk.Label(frame, text="Controller").grid(row=0, column=0, sticky="w")
        self.controller = tk.StringVar(value=initial)
        ttk.Combobox(frame, textvariable=self.controller, values=names, state="readonly", width=68).grid(row=0, column=1, sticky="we")
        ttk.Button(frame, text="Toggle scripted / last policy", command=self.toggle).grid(row=1, column=1, sticky="we", pady=(4, 8))
        self.vx = tk.DoubleVar(value=vx)
        self.yaw = tk.DoubleVar(value=0.0)
        self.roll = tk.DoubleVar(value=0.0)
        self.pitch = tk.DoubleVar(value=0.0)
        self.speed = tk.DoubleVar(value=1.0)
        for row, (text, var, low, high) in enumerate([("Forward command (m/s)", self.vx, 0.0, 0.35),
                                                      ("Yaw rate command (rad/s)", self.yaw, -0.5, 0.5),
                                                      ("Roll set point (deg)", self.roll, -5.0, 5.0),
                                                      ("Pitch set point (deg, + nose down)", self.pitch, -5.0, 5.0),
                                                      ("Playback speed", self.speed, 0.1, 2.0)], start=2):
            ttk.Label(frame, text=text).grid(row=row, column=0, sticky="w")
            tk.Scale(frame, variable=var, from_=low, to=high, resolution=0.01, orient="horizontal", length=260).grid(row=row, column=1)
        self.randomise = tk.BooleanVar(value=False)
        ttk.Checkbutton(frame, text="Randomise mass, friction, servos (on reset)", variable=self.randomise).grid(row=7, column=1, sticky="w")
        ttk.Button(frame, text="Reset robot", command=self.request_reset).grid(row=8, column=1, sticky="we", pady=4)
        self.status = tk.StringVar()
        ttk.Label(frame, textvariable=self.status, font=("TkFixedFont", 10), justify="left").grid(row=9, column=0, columnspan=2, sticky="w")
        self.last_policy = next((name for name in names if name != SCRIPTED), SCRIPTED)

    def attitude(self):
        """(roll, pitch) set point, rad."""
        return np.radians([self.roll.get(), self.pitch.get()])

    def toggle(self):
        current = self.controller.get()
        if current != SCRIPTED:
            self.last_policy = current
        self.controller.set(self.last_policy if current == SCRIPTED else SCRIPTED)

    def request_reset(self):
        self.reset_requested = True

    def quit(self):
        self.closed = True

    def update(self):
        if not self.closed:
            self.root.update()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vx", type=float, default=0.20, help="initial forward speed command, m/s (trained on 0.05 to 0.25)")
    args = parser.parse_args()

    paths = controller_names()
    policies = {name: (MLPPolicy.load(path) if path else None) for name, path in paths.items()}
    initial = next((name for name in policies if "margin" in name), SCRIPTED)
    controls = Controls(list(policies), initial, args.vx)
    environments = {}  # one per (action mode, IK): a policy only makes sense in its own

    def environment_for(name):
        config = config_for(policies[name])
        return environments.setdefault((config.action_mode, config.ik), LocomotionEnv(config))

    seed = 0
    camera = None
    while not controls.closed:
        controls.reset_requested = False
        name = controls.controller.get()
        env = environment_for(name)
        observation = env.reset(seed=seed, command=(controls.vx.get(), 0.0, controls.yaw.get()), randomise=controls.randomise.get(),
                                attitude=controls.attitude())
        seed += 1
        with mujoco.viewer.launch_passive(env.physics.model, env.physics.data) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = 1
            viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = camera or (1.2, -20.0, 120.0)
            positions = collections.deque(maxlen=int(2.0 / CONTROL_PERIOD))  # 2 s window for the speed readout
            while viewer.is_running() and not controls.closed and not controls.reset_requested:
                wall = time.perf_counter()
                controls.update()
                name = controls.controller.get()
                if environment_for(name) is not env:  # the new controller's actions mean something else: start again
                    controls.reset_requested = True
                    break
                policy = policies[name]
                env.command[0], env.command[2] = controls.vx.get(), controls.yaw.get()
                env.attitude_command = controls.attitude()
                action = policy.act(observation) if policy else np.zeros(12)
                observation, _, _, info = env.step(action)
                positions.append(env.physics.origin()[:2].copy())
                if len(positions) > 1:
                    speed = np.linalg.norm(positions[-1] - positions[0]) / ((len(positions) - 1) * CONTROL_PERIOD)
                    controls.status.set(f"t = {env.time:6.1f} s   episode {seed}\n"
                                        f"speed (2 s) = {speed * 1000:5.0f} mm/s   command {env.command[0] * 1000:.0f} mm/s\n"
                                        f"roll = {np.degrees(info['roll_rad']):+5.1f} deg   pitch = {np.degrees(info['pitch_rad']):+5.1f} deg (+ nose down)\n"
                                        f"tilt = {info['tilt_deg']:4.1f} deg   peak torque = {info['peak_torque_fraction'] * 100:3.0f}% stall")
                try:
                    viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, name, ""))
                except (AttributeError, TypeError):
                    pass
                viewer.sync()
                if info["fell"]:
                    print(f"[{name}] fell at t = {env.time:.1f} s, resetting")
                    controls.reset_requested = True
                time.sleep(max(0.0, CONTROL_PERIOD / max(controls.speed.get(), 0.1) - (time.perf_counter() - wall)))
            camera = (viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth)
            if not viewer.is_running():
                controls.closed = True
    # The viewer window is closed by now (its `with` block has exited). Tearing down Tk and GLFW in the same process can
    # crash (exit 139), so hide the controls and leave at once without running library cleanup.
    try:
        controls.root.withdraw()
        controls.root.update()
    except tk.TclError:
        pass
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
