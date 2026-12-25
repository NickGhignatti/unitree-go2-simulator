import json

import numpy as np
import pytest

from go2_sim import lidar as l1
from go2_sim.messages import (POINT, PointCloud2, Request, RequestHeader, RequestIdentity, RequestLease, RequestPolicy,
                              cloud_message)
from go2_sim.network import MOVE, STOP_MOVE, parse_move
from go2_sim.robot import Robot


def request(api_id, parameter=""):
    return Request(RequestHeader(RequestIdentity(1, api_id), RequestLease(0), RequestPolicy(0, True)), parameter, [])


def run(robot, seconds):
    while robot.data.time < seconds:
        robot.step()


def test_robot_stands():
    robot = Robot("two_rooms")
    run(robot, 5.0)
    assert robot.data.qpos[2] == pytest.approx(0.32, abs=0.02)
    assert np.linalg.norm(robot.data.qpos[:2]) < 0.02
    accelerometer = robot.state(0).imu_state.accelerometer
    assert accelerometer == pytest.approx([0, 0, 9.81], abs=0.15)


def test_robot_follows_move_then_stops():
    robot = Robot("two_rooms")
    robot.move(0.5, 0.0, 0.0)
    run(robot, 0.9)
    assert robot.data.qvel[0] == pytest.approx(0.5, abs=0.05)
    run(robot, 4.0)
    assert np.linalg.norm(robot.data.qvel[:2]) < 0.02


def test_robot_turns():
    robot = Robot("two_rooms")
    robot.move(0.0, 0.0, 0.8)
    run(robot, 0.9)
    assert robot.data.qvel[5] == pytest.approx(0.8, abs=0.1)


def test_wall_stops_the_robot():
    robot = Robot("two_rooms")
    while robot.data.time < 8.0:
        robot.move(-1.0, 0.0, 0.0)
        robot.step()
    assert -2.0 < robot.data.qpos[0] < -1.3


def test_cloud_lands_on_the_room():
    robot = Robot("two_rooms")
    lidar = l1.Lidar(robot.model, robot.base)
    clouds = []
    while robot.data.time < 1.0:
        robot.step()
        if (cloud := lidar.update(robot.data)) is not None:
            clouds.append(cloud[1])
    assert len(clouds) == pytest.approx(l1.CLOUD_HZ, abs=1)

    assert len(cloud_message(clouds[0], 0).data) == len(clouds[0]) * POINT.itemsize
    points = np.concatenate(clouds)
    assert set(points["ring"]) == set(range(18))
    assert 0 <= points["time"].min() and points["time"].max() < 1 / l1.CLOUD_HZ
    in_lidar = np.stack([points["x"], points["y"], points["z"]], axis=1).astype(float)
    distance = np.linalg.norm(in_lidar, axis=1, keepdims=True)
    in_lidar *= (distance - l1.RANGE_OFFSET) / distance
    in_base = in_lidar @ l1.ROTATION.T + l1.POSITION
    in_world = in_base @ robot.data.xmat[robot.base].reshape(3, 3).T + robot.data.xpos[robot.base]
    # the side walls and the floor; behind, the tilted lidar only sees the floor
    assert in_world[:, 1:].min(axis=0) == pytest.approx([-2, 0], abs=0.03)
    assert in_world[:, 1].max() == pytest.approx(2, abs=0.03)


def test_cloud_message_has_the_fields_of_the_l1():
    points = np.zeros(3, dtype=POINT)
    points["ring"] = [0, 1, 2]
    message = PointCloud2.deserialize(cloud_message(points, 1_500_000_000).serialize())
    assert [field.name for field in message.fields] == ["x", "y", "z", "intensity", "ring", "time"]
    assert (message.header.stamp.sec, message.header.stamp.nanosec) == (1, 500_000_000)
    assert np.frombuffer(bytes(message.data), dtype=POINT)["ring"].tolist() == [0, 1, 2]


@pytest.mark.parametrize(("message", "speeds"), [
    (request(MOVE, json.dumps({"x": 0.3, "y": 0, "z": -0.1})), (0.3, 0.0, -0.1)),
    (request(STOP_MOVE), (0.0, 0.0, 0.0)),
    (request(MOVE, "{oops"), None),
    (request(MOVE, "[1]"), None),
    (request(MOVE, '{"x": NaN, "y": 0, "z": 0}'), None),
    (request(1004), None),
])
def test_parse_move(message, speeds):
    assert parse_move(message) == speeds
