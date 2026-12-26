"""The Go2's body: walks on its legs and follows the last Move command."""

import math
from pathlib import Path

import mujoco
import numpy as np

from go2_sim import walking
from go2_sim.messages import IMUState, SportModeState, TimeSpec

WORLDS = Path(__file__).parent / "worlds"

START_HEIGHT = 0.33
MAX_SPEED = np.array([1.0, 0.5, 1.5])  # forward m/s, left m/s, turn rad/s
# alone, the policy walks slower than asked and ignores slow commands
CORRECTION_GAIN = 2.0
MAX_CORRECTION = 0.5
# Unitree's guide says one Move works for 1 s; not measured on our robot
MOVE_TIMEOUT = 1.0


class Robot:
    def __init__(self, world: str, move_timeout: float = MOVE_TIMEOUT):
        self.model = mujoco.MjModel.from_xml_path(str(WORLDS / f"{world}.xml"))
        self.data = mujoco.MjData(self.model)
        self.base = self.model.body("base_link").id
        # the motors are listed FR first, the joints FL first
        self._motors = np.argsort(self.model.actuator_trnid[:, 0])
        self.data.qpos[2] = START_HEIGHT
        self.data.qpos[7:] = walking.STAND
        mujoco.mj_forward(self.model, self.data)

        self._policy = walking.WalkingPolicy()
        self._legs = walking.STAND
        self._next_decision = 0.0
        self._correction = np.zeros(3)
        self._move_timeout = move_timeout
        self._command = np.zeros(3)
        self._command_time = -math.inf

    def move(self, forward: float, left: float, turn: float) -> None:
        """Sets the walking speed (m/s, m/s, rad/s). It holds for the move timeout."""
        self._command = np.clip([forward, left, turn], -MAX_SPEED, MAX_SPEED)
        self._command_time = self.data.time

    @property
    def command(self) -> np.ndarray:
        """The speeds to walk at now: zero once the last Move has expired."""
        expired = self.data.time - self._command_time >= self._move_timeout
        return np.zeros(3) if expired else self._command

    def velocity(self) -> np.ndarray:
        """Speed forward, left (m/s) and turning left (rad/s)."""
        rotation = self.data.xmat[self.base].reshape(3, 3)
        heading = math.atan2(rotation[1, 0], rotation[0, 0])
        x, y = self.data.qvel[:2]
        return np.array([math.cos(heading) * x + math.sin(heading) * y,
                         math.cos(heading) * y - math.sin(heading) * x,
                         self.data.qvel[5]])

    def step(self) -> None:
        data = self.data
        if data.time >= self._next_decision:
            self._next_decision += walking.PERIOD
            self._decide()
        data.ctrl[self._motors] = (walking.STIFFNESS * (self._legs - data.qpos[7:])
                                   - walking.DAMPING * data.qvel[6:])
        mujoco.mj_step(self.model, data)

    def _decide(self) -> None:
        data = self.data
        command = self.command
        if command.any():
            self._correction += CORRECTION_GAIN * walking.PERIOD * (command - self.velocity())
            self._correction = np.clip(self._correction, -MAX_CORRECTION, MAX_CORRECTION)
        else:
            self._correction = np.zeros(3)
        down = -data.xmat[self.base].reshape(3, 3)[2]
        self._legs = self._policy.leg_positions(command + self._correction, data.qvel[3:6], down,
                                                data.qpos[7:], data.qvel[6:])

    def state(self, stamp_ns: int) -> SportModeState:
        seconds, nanoseconds = divmod(stamp_ns, 1_000_000_000)
        w, x, y, z = quaternion = self.data.sensor("imu_quat").data.tolist()
        rpy = [math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
               math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))),
               math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))]
        gyroscope = self.data.sensor("imu_gyro").data.tolist()
        position = self.data.qpos[:3].tolist()
        return SportModeState(
            stamp=TimeSpec(seconds, nanoseconds), error_code=0,
            imu_state=IMUState(quaternion, gyroscope, self.data.sensor("imu_acc").data.tolist(), rpy),
            mode=3, progress=0.0, gait_type=1, foot_raise_height=0.0,
            position=position, body_height=position[2], velocity=self.data.qvel[:3].tolist(), yaw_speed=gyroscope[2])
