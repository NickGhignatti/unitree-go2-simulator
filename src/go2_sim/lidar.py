"""The L1 lidar: a mirror fires fans of rays from the horizon to the zenith and back, while the head turns.

The geometry is the one of Unitree's unilidar_sdk (parse_range_auxiliary_data_to_cloud.h). Its angles
and the noise were measured on Unitree's public L1 recording, unilidar-2023-09-22-12-42-04.
"""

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
FAN_PERIOD = 1.0 / (CLOUD_HZ * FANS_PER_CLOUD)
HEAD_TURNS_PER_SECOND = 11.06
# the Go2 sends about 4100 points per cloud, twice the standalone L1: more rays per fan is a guess
RAYS_PER_FAN = 240
BEAM_HEIGHT = 0.0445
BEAM_SIDE_OFFSET = 0.0067
BEAM_TILT = np.radians(-0.287)
FAN_ANGLES = np.radians(np.linspace(0.97, 179.5, RAYS_PER_FAN))
# the mirror faces the body of the lidar during the other half of its turn
RAY_TIMES = np.arange(RAYS_PER_FAN) * FAN_PERIOD / 2 / RAYS_PER_FAN

MIN_RANGE, MAX_RANGE = 0.05, 30.0
# the real L1 reads every distance this much too long, and the mapping stack corrects it
RANGE_OFFSET = 0.128
POINT_NOISE = 0.0055  # standard deviation, metres per metre of distance
SCAN_NOISE = 0.007  # the same, but one error shared by a whole fan
MAX_SCAN_NOISE = 0.022
LOST_SHARE = 0.055  # rays that never come back
GHOST_SHARE = 0.4  # edges with a false point between the near and the far surface
GHOST_MIN_GAP = 0.2
INTENSITY = 150.0
# the world and the legs; the body holds the lidar and is left out
VISIBLE_GEOMS = np.array([0, 1, 0, 1, 0, 0], dtype=np.uint8)


def fan_rays(time: float) -> tuple[np.ndarray, np.ndarray]:
    """Origin of the fan fired at `time` and the unit direction of its rays, in the lidar frame."""
    head = 2 * np.pi * HEAD_TURNS_PER_SECOND * (time + RAY_TIMES)
    up = np.sin(FAN_ANGLES)
    side, forward = np.sin(BEAM_TILT) * up, np.cos(FAN_ANGLES)
    directions = np.stack([np.cos(head) * side - np.sin(head) * forward,
                           np.sin(head) * side + np.cos(head) * forward,
                           np.cos(BEAM_TILT) * up], axis=1)
    origin = np.array([BEAM_SIDE_OFFSET * np.cos(head[0]), BEAM_SIDE_OFFSET * np.sin(head[0]), BEAM_HEIGHT])
    return origin, directions


class Lidar:
    def __init__(self, model: mujoco.MjModel, base_body: int, start: float = 0.0):
        self._model = model
        self._base = base_body
        self._fans: list[np.ndarray] = []
        self._cloud_start = start
        self._next_fan = start
        self._random = np.random.default_rng(0)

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
        origin, rays = fan_rays(data.time)
        base_rotation = data.xmat[self._base].reshape(3, 3)
        world_origin = data.xpos[self._base] + base_rotation @ (ROTATION @ origin + POSITION)
        world_rays = rays @ (base_rotation @ ROTATION).T
        distance = np.empty(RAYS_PER_FAN)
        geom = np.empty(RAYS_PER_FAN, dtype=np.int32)
        mujoco.mj_multiRay(self._model, data, world_origin, world_rays.reshape(-1), VISIBLE_GEOMS, True, self._base,
                           geom, distance, None, RAYS_PER_FAN, MAX_RANGE)

        seen = (distance > MIN_RANGE) & (self._random.random(RAYS_PER_FAN) > LOST_SHARE)
        measured = self._add_errors(distance)[seen] + RANGE_OFFSET
        points = np.zeros(len(measured), dtype=POINT)
        points["x"], points["y"], points["z"] = (origin + rays[seen] * measured[:, None]).T
        points["intensity"] = INTENSITY
        points["ring"] = len(self._fans)
        points["time"] = data.time - self._cloud_start + RAY_TIMES[seen]
        return points

    def _add_errors(self, distance: np.ndarray) -> np.ndarray:
        near, far = np.minimum(distance[:-1], distance[1:]), np.maximum(distance[:-1], distance[1:])
        ghosts = np.flatnonzero((near > MIN_RANGE) & (far - near > GHOST_MIN_GAP)
                                & (self._random.random(len(near)) < GHOST_SHARE))
        result = distance.copy()
        result[ghosts] = self._random.uniform(near[ghosts], far[ghosts])
        shared = self._random.normal() * np.minimum(SCAN_NOISE * distance, MAX_SCAN_NOISE)
        return result + shared + self._random.normal(size=len(distance)) * POINT_NOISE * distance
