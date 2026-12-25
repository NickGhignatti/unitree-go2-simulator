import json
import math

import numpy as np
import pytest

from go2_sim import lidar as l1
from go2_sim.messages import (POINT, PointCloud2, Request, RequestHeader, RequestIdentity, RequestLease, RequestPolicy,
                              cloud_message)
from go2_sim.network import MOVE, STOP_MOVE, parse_move
from go2_sim.robot import Robot


def request(api_id, parameter=""):
    return Request(RequestHeader(RequestIdentity(1, api_id), RequestLease(0), RequestPolicy(0, True)), parameter, [])


def run(robot, seconds, command=None):
    """Average speed (forward, left, turn) over the last half of the run."""
    end = robot.data.time + seconds
    speeds = []
    while robot.data.time < end:
        if command is not None:
            robot.move(*command)
        robot.step()
        speeds.append(robot.velocity())
    return np.mean(speeds[len(speeds) // 2:], axis=0)


def test_robot_stands_still():
    robot = Robot("two_rooms")
    run(robot, 5.0)
    assert robot.data.qpos[2] == pytest.approx(0.35, abs=0.02)
    assert np.linalg.norm(robot.data.qpos[:2]) < 0.05
    # a tilted body would point the lidar elsewhere than on the real robot
    assert robot.state(0).imu_state.rpy[:2] == pytest.approx([0, 0], abs=math.radians(2))
    assert np.linalg.norm(robot.state(0).imu_state.accelerometer) == pytest.approx(9.81, abs=0.05)


@pytest.mark.parametrize("command", [(0.15, 0, 0), (0.6, 0, 0), (-0.3, 0, 0), (0, 0.3, 0), (0, 0, 0.3), (0, 0, 1.0)])
def test_robot_walks_at_the_commanded_speed(command):
    robot = Robot("two_rooms")
    assert run(robot, 4.0, command) == pytest.approx(command, abs=0.08)


def test_robot_lifts_its_feet():
    robot = Robot("two_rooms")
    foot = robot.model.geom("FL").id
    heights = []
    while robot.data.time < 2.0:
        robot.move(0.5, 0.0, 0.0)
        robot.step()
        heights.append(robot.data.geom_xpos[foot, 2])
    assert max(heights) - min(heights) > 0.03


def test_move_lasts_one_second_like_on_the_real_robot():
    robot = Robot("two_rooms")
    robot.move(0.5, 0.0, 0.0)
    run(robot, 0.9)
    assert robot.velocity()[0] > 0.3
    run(robot, 2.0)
    assert np.abs(robot.velocity()).max() < 0.05


def test_move_can_last_until_the_next_command():
    robot = Robot("two_rooms", move_timeout=math.inf)
    robot.move(0.0, 0.0, 0.5)
    assert run(robot, 6.0)[2] == pytest.approx(0.5, abs=0.08)
    robot.move(0.0, 0.0, 0.0)
    run(robot, 1.5)
    assert np.abs(robot.velocity()).max() < 0.05


def test_wall_stops_the_robot_without_a_fall():
    robot = Robot("two_rooms")
    run(robot, 8.0, (-1.0, 0.0, 0.0))
    assert -2.0 < robot.data.qpos[0] < -1.3
    run(robot, 2.0)
    assert robot.data.qpos[2] > 0.3


def test_cloud_lands_on_the_room():
    robot = Robot("two_rooms")
    lidar = l1.Lidar(robot.model, robot.base)
    clouds = []
    while robot.data.time < 3.0:
        robot.step()
        # the first two seconds are left out: the robot is still settling on its legs
        if (cloud := lidar.update(robot.data)) is not None and robot.data.time > 2.0:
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
