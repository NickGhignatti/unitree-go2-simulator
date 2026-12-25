"""The L1 lidar: 18 fans of rays per cloud, turning around the lidar's z axis."""

import mujoco
import numpy as np

from go2_sim.messages import POINT

# the mount measured on a real Go2: p_base_link = ROTATION * p_lidar + POSITION
ROTATION = np.array([[0.526113914, -0.810135808, 0.258619648],
                     [-0.838668165, -0.544642735, 0.000001580],
                     [0.140854032, -0.216896897, -0.965979233]])
POSITION = np.array([0.282160, 0.0, 0.0])

CLOUD_HZ = 15.4
FANS_PER_CLOUD = 18
RAYS_PER_FAN = 230
TURNS_PER_SECOND = 11.0
MAX_RANGE = 30.0
# the real L1 reads every distance this much too long, and the mapping stack corrects it
RANGE_OFFSET = 0.128
INTENSITY = 150.0
WORLD_GEOMS = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)

FAN_PERIOD = 1.0 / (CLOUD_HZ * FANS_PER_CLOUD)
_TILT = np.linspace(-np.pi / 2, np.pi / 2, RAYS_PER_FAN)


# shortcut: evenly spaced, noiseless rays, until the pattern is compared with a real recording
def fan_directions(time: float) -> np.ndarray:
    """Unit rays of the fan fired at `time`, in the lidar frame: half a circle centred on +z."""
    turn = 2 * np.pi * TURNS_PER_SECOND * time
    return np.stack([np.sin(_TILT) * np.cos(turn), np.sin(_TILT) * np.sin(turn), np.cos(_TILT)], axis=1)


class Lidar:
    def __init__(self, model: mujoco.MjModel, base_body: int):
        self._model = model
        self._base = base_body
        self._fans: list[np.ndarray] = []
        self._cloud_start = 0.0
        self._next_fan = 0.0

    def update(self, data: mujoco.MjData) -> tuple[float, np.ndarray] | None:
        """Fires the fan that is due. Returns (start time, points) when a cloud is complete."""
        if data.time < self._next_fan:
            return None
        self._next_fan += FAN_PERIOD
        if not self._fans:
            self._cloud_start = data.time
        self._fans.append(self._fire(data))
        if len(self._fans) < FANS_PER_CLOUD:
            return None
        # without dtype, numpy drops the gaps between the fields
        points = np.concatenate(self._fans, dtype=POINT)
        self._fans = []
        return self._cloud_start, points

    def _fire(self, data: mujoco.MjData) -> np.ndarray:
        base_rotation = data.xmat[self._base].reshape(3, 3)
        origin = data.xpos[self._base] + base_rotation @ POSITION
        rays = fan_directions(data.time)
        world_rays = rays @ (base_rotation @ ROTATION).T
        distance = np.empty(RAYS_PER_FAN)
        geom = np.empty(RAYS_PER_FAN, dtype=np.int32)
        mujoco.mj_multiRay(self._model, data, origin, world_rays.reshape(-1), WORLD_GEOMS, True, -1,
                           geom, distance, None, RAYS_PER_FAN, MAX_RANGE)

        hit = distance >= 0
        points = np.zeros(np.count_nonzero(hit), dtype=POINT)
        position = rays[hit] * (distance[hit, None] + RANGE_OFFSET)
        points["x"], points["y"], points["z"] = position.T
        points["intensity"] = INTENSITY
        points["ring"] = len(self._fans)
        points["time"] = data.time - self._cloud_start
        return points
