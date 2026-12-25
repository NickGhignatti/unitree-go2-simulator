"""The walking policy: a trained network that turns a speed into leg positions, 50 times a second.

Joint order everywhere: FL, FR, RL, RR, and for each leg hip, thigh, calf.
"""

from pathlib import Path

import numpy as np
import onnxruntime

POLICY = Path(__file__).parent / "policy" / "walk.onnx"

# the values the network was trained with
PERIOD = 0.02
STAND = np.array([0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5])
STIFFNESS, DAMPING = 20.0, 0.5
SPEED_SCALE = np.array([2.0, 2.0, 0.25])
GYROSCOPE_SCALE = 0.25
JOINT_SPEED_SCALE = 0.05
ACTION_SCALE = 0.25
ACTION_LIMIT = 100.0
HISTORY = 5
PART_ENDS = np.cumsum([3, 3, 3, 12, 12])


class WalkingPolicy:
    def __init__(self):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        self._network = onnxruntime.InferenceSession(str(POLICY), options, providers=["CPUExecutionProvider"])
        self._input = self._network.get_inputs()[0].name
        self._action = np.zeros(len(STAND))
        self._history = np.zeros((HISTORY, 9 + 3 * len(STAND)), dtype=np.float32)

    def leg_positions(self, speed: np.ndarray, gyroscope: np.ndarray, down: np.ndarray,
                      positions: np.ndarray, velocities: np.ndarray) -> np.ndarray:
        """Joint targets for `speed` (forward, left, turn). `down` is the gravity direction in the body frame."""
        observation = np.concatenate([gyroscope * GYROSCOPE_SCALE, down, speed * SPEED_SCALE,
                                      positions - STAND, velocities * JOINT_SPEED_SCALE, self._action])
        self._history = np.roll(self._history, -1, axis=0)
        self._history[-1] = observation
        # the network wants the whole history of the gyroscope, then of the gravity, and so on
        parts = np.split(self._history, PART_ENDS, axis=1)
        flat = np.concatenate([part.ravel() for part in parts])[None]
        self._action = np.clip(self._network.run(None, {self._input: flat})[0][0], -ACTION_LIMIT, ACTION_LIMIT)
        return STAND + ACTION_SCALE * self._action
