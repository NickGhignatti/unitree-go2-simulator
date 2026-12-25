"""The Go2's body: stands on its legs and follows the last Move command."""

import math
from pathlib import Path

import mujoco
import numpy as np

from go2_sim.messages import IMUState, SportModeState, TimeSpec

WORLDS = Path(__file__).parent / "worlds"

STAND = np.tile([0.0, 0.8, -1.5], 4)
STAND_HEIGHT = 0.33
LEG_STIFFNESS, LEG_DAMPING = 60.0, 3.0
MAX_SPEED = np.array([1.0, 0.5, 1.5])  # forward m/s, left m/s, turn rad/s
SPEED_GAIN = 5.0
MAX_ACCELERATION = np.array([2.0, 2.0, 4.0])
# not measured on the real robot: how long it keeps walking after its last Move
MOVE_TIMEOUT = 1.0


class Robot:
    def __init__(self, world: str):
        self.model = mujoco.MjModel.from_xml_path(str(WORLDS / f"{world}.xml"))
        self.data = mujoco.MjData(self.model)
        self.base = self.model.body("base_link").id
        # shortcut: the feet slide and a force moves the body, until a walking policy moves the legs
        self.model.geom_friction[:] = 0.0

        # the motors are listed FR first, the joints FL first
        motor_joint = self.model.actuator_trnid[:, 0]
        self._motor_qpos = self.model.jnt_qposadr[motor_joint]
        self._motor_qvel = self.model.jnt_dofadr[motor_joint]
        self.data.qpos[2] = STAND_HEIGHT
        self.data.qpos[self._motor_qpos] = STAND
        mujoco.mj_forward(self.model, self.data)

        self._mass = self.model.body_subtreemass[self.base]
        self._yaw_inertia = self.model.dof_M0[5]
        self._command = np.zeros(3)
        self._command_time = -math.inf

    def move(self, forward: float, left: float, turn: float) -> None:
        """Sets the walking speed (m/s, m/s, rad/s). It holds for MOVE_TIMEOUT seconds."""
        self._command = np.clip([forward, left, turn], -MAX_SPEED, MAX_SPEED)
        self._command_time = self.data.time

    def step(self) -> None:
        data = self.data
        command = self._command if data.time - self._command_time < MOVE_TIMEOUT else np.zeros(3)
        rotation = data.xmat[self.base].reshape(3, 3)
        heading = math.atan2(rotation[1, 0], rotation[0, 0])
        to_world = np.array([[math.cos(heading), -math.sin(heading)], [math.sin(heading), math.cos(heading)]])

        speed = np.append(to_world.T @ data.qvel[:2], data.qvel[5])
        acceleration = np.clip(SPEED_GAIN * (command - speed), -MAX_ACCELERATION, MAX_ACCELERATION)
        data.xfrc_applied[self.base, :2] = self._mass * (to_world @ acceleration[:2])
        data.xfrc_applied[self.base, 5] = self._yaw_inertia * acceleration[2]

        data.ctrl[:] = (LEG_STIFFNESS * (STAND - data.qpos[self._motor_qpos])
                        - LEG_DAMPING * data.qvel[self._motor_qvel])
        mujoco.mj_step(self.model, data)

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
