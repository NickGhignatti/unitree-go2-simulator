import json
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest
from cyclonedds.domain import DomainParticipant
from cyclonedds.sub import DataReader
from cyclonedds.topic import Topic
from viser.transforms import SO3

from go2_sim import lidar as l1
from go2_sim import viewer as page
from go2_sim.messages import (POINT, PointCloud2, Request, RequestHeader, RequestIdentity, RequestLease, RequestPolicy,
                              cloud_message)
from go2_sim.network import MOVE, STOP_MOVE, Network, parse_move
from go2_sim.robot import WORLDS, Robot
from go2_sim.viewer import Viewer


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


def scan(robot, seconds=1.0):
    """Clouds of a robot that has settled, and the same points in the world frame with the true distance."""
    run(robot, 2.0)
    lidar = l1.Lidar(robot.model, robot.base, start=robot.data.time)
    clouds = []
    while len(clouds) < seconds * l1.CLOUD_HZ:
        robot.step()
        if (cloud := lidar.update(robot.data)) is not None:
            clouds.append(cloud[1])
    points = np.concatenate(clouds)
    in_lidar = np.stack([points["x"], points["y"], points["z"]], axis=1).astype(float)
    distance = np.linalg.norm(in_lidar, axis=1, keepdims=True)
    in_base = in_lidar * (1 - l1.RANGE_OFFSET / distance) @ l1.ROTATION.T + l1.POSITION
    return clouds, in_base @ robot.data.xmat[robot.base].reshape(3, 3).T + robot.data.xpos[robot.base]


def test_cloud_has_the_size_and_timing_of_the_real_one():
    clouds, _ = scan(Robot("two_rooms"))
    # smallest and largest cloud of 101 logged by a real Go2
    assert all(3759 <= len(cloud) <= 4177 for cloud in clouds)
    assert set(clouds[0]["ring"]) == set(range(18))
    assert 0 <= clouds[0]["time"].min() and clouds[0]["time"].max() < 1 / l1.CLOUD_HZ
    assert len(cloud_message(clouds[0], 0).data) == len(clouds[0]) * POINT.itemsize


def test_cloud_lands_on_the_room(monkeypatch):
    for noise in ("POINT_NOISE", "SCAN_NOISE", "GHOST_SHARE"):
        monkeypatch.setattr(l1, noise, 0.0)
    _, in_world = scan(Robot("two_rooms"))
    # the side walls and the floor; behind, the tilted lidar only sees the floor
    assert in_world[:, 1:].min(axis=0) == pytest.approx([-2, 0], abs=0.03)
    assert in_world[:, 1].max() == pytest.approx(2, abs=0.03)


def test_cloud_is_as_noisy_as_the_real_one():
    _, in_world = scan(Robot("two_rooms"))
    x, y, z = in_world.T
    wall = y[(np.abs(y - 2) < 0.12) & (np.abs(x) < 1) & (z > 0.3)]
    # 10 mm at 1.3 m and 29 mm at 3 m on a real L1; this wall is 2 to 2.5 m away
    assert 0.012 < wall.std() < 0.03


def test_lidar_sees_the_legs_but_not_the_body():
    robot = Robot("two_rooms")
    _, in_world = scan(robot)
    in_base = (in_world - robot.data.xpos[robot.base]) @ robot.data.xmat[robot.base].reshape(3, 3)
    distance = np.linalg.norm(in_base, axis=1)
    legs = (distance < 0.5) & (in_world[:, 2] > 0.08)
    assert 0 < legs.mean() < 0.2
    assert np.linalg.norm(in_base - l1.POSITION, axis=1).min() > 0.05


@pytest.mark.parametrize("world", ["two_rooms", "apartment", "office", "obstacles"])
def test_robot_starts_in_a_free_spot(world):
    robot = Robot(world)
    run(robot, 2.0)
    assert robot.data.qpos[2] > 0.3
    assert np.linalg.norm(robot.data.qpos[:2]) < 0.05
    # room to turn on the spot
    run(robot, 3.0, (0.0, 0.0, 1.0))
    assert np.linalg.norm(robot.data.qpos[:2]) < 0.3


def test_robot_starts_where_asked_if_there_is_room():
    robot = Robot("two_rooms", start=(5.0, 0.5))
    run(robot, 1.0)
    assert robot.data.qpos[:2] == pytest.approx([5.0, 0.5], abs=0.05)
    assert robot.fits_at(1.6, -1.3)  # under the table
    assert not robot.fits_at(-2.05, 0.0)  # in a wall
    apartment = Robot("apartment")
    assert not apartment.fits_at(*apartment.model.geom("bed").pos[:2])


def test_robot_knows_when_it_has_fallen():
    robot = Robot("two_rooms")
    assert not robot.fallen
    robot.data.qpos[3:7] = [0, 1, 0, 0]  # on its back
    run(robot, 0.1)
    assert robot.fallen


def test_world_can_be_a_file_outside_the_package(tmp_path):
    world = tmp_path / "mine.xml"
    world.write_text((WORLDS / "two_rooms.xml").read_text())
    assert Robot(str(world)).model.ngeom == Robot("two_rooms").model.ngeom


def test_network_knows_when_someone_is_connected():
    network = Network(77, "lo")
    assert not network.connected()
    participant = DomainParticipant(77)
    _listener = DataReader(participant, Topic(participant, "rt/utlidar/cloud", PointCloud2))
    deadline = time.monotonic() + 5
    while not network.connected() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert network.connected()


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


@pytest.fixture
def viewer():
    viewer = Viewer(["two_rooms", "office"], "two_rooms")
    yield viewer
    viewer.close()


def test_page_drives_while_a_key_is_held_and_then_stops_once(viewer, monkeypatch):
    now = 100.0
    monkeypatch.setattr(page.time, "monotonic", lambda: now)
    assert viewer.moves() == []
    viewer.drive((-1, 0, 0), hold=0.3)
    assert viewer.moves() == viewer.moves() == [(-0.5, 0, 0)]
    now += 0.4
    assert viewer.moves() == [(0, 0, 0)]
    # from here on, a ROS 2 node can drive
    assert viewer.moves() == []


def test_page_replaces_the_old_world(viewer):
    office, rooms = Robot("office"), Robot("two_rooms")
    last_wall = f"/world/0/{office.model.body_geomnum[0] - 1}"
    viewer.show(office)
    assert viewer._server.scene.get_handle_by_name(last_wall) is not None
    viewer.show(rooms)
    assert viewer._server.scene.get_handle_by_name(last_wall) is None


def test_page_shows_the_robot_and_its_lidar(viewer):
    robot = Robot("two_rooms")
    viewer.show(robot)
    clouds, in_world = scan(robot, seconds=0.1)
    viewer.update(robot)
    viewer.update_cloud(robot, clouds[-1])
    viewer.update_status(robot, connected=True, driver="ROS 2")
    scene = viewer._server.scene
    base = scene.get_handle_by_name(f"/world/{robot.base}")
    assert base.position == pytest.approx(robot.data.xpos[robot.base])
    shown = scene.get_handle_by_name("/world/lidar/0").points
    assert shown == pytest.approx(in_world[-len(shown):], abs=0.02)


def click(viewer, target):
    """Clicks on a point of the floor from above. Returns the titles of the messages shown."""
    shown = []
    origin = np.array([-2.0, -1.7, 3.0])
    on_page = SO3(viewer._ground.wxyz) @ np.array([*target, 0.0]) + viewer._ground.position
    viewer._place_robot(SimpleNamespace(
        ray_origin=tuple(origin), ray_direction=tuple(on_page - origin),
        client=SimpleNamespace(add_notification=lambda title, *_, **__: shown.append(title))))
    return shown


def test_page_places_the_robot_on_a_free_spot(viewer):
    robot = Robot("two_rooms")
    viewer.show(robot)
    robot.data.qpos[:2] = 1.0, -0.5
    robot.data.qpos[3:7] = math.cos(0.5), 0, 0, math.sin(0.5)  # the camera behind it turns the whole world
    run(robot, 0.01)
    viewer._camera.value = "Behind"
    for _ in range(200):
        viewer.update(robot)
    click(viewer, (5.0, 0.5))
    assert not viewer.restart.is_set()  # without the button, a click does nothing
    viewer._set_placing(True)
    assert click(viewer, (3.0, 1.2)) == ["No room here"]
    assert not viewer.restart.is_set()
    assert click(viewer, (5.0, 0.5)) == []
    assert viewer.restart.is_set()
    assert viewer.start == pytest.approx((5.0, 0.5))


def test_page_draws_the_shapes_of_other_worlds(viewer, tmp_path):
    world = tmp_path / "shapes.xml"
    world.write_text("""<mujoco><include file="go2.xml"/><include file="common.xml"/><worldbody>
      <geom name="ball" type="sphere" pos="2 0 1" size="0.2"/>
      <geom name="column" type="cylinder" pos="3 0 1" size="0.2 1"/>
      <geom name="ramp" type="box" pos="4 0 0" size="1 1 0.1" euler="0 0.2 0"/></worldbody></mujoco>""")
    robot = Robot(str(world))
    viewer.show(robot)
    for name in ("ball", "column", "ramp"):
        assert viewer._server.scene.get_handle_by_name(f"/world/0/{robot.model.geom(name).id}") is not None


def test_page_says_what_is_going_on(viewer):
    robot = Robot("two_rooms")
    viewer.show(robot)
    viewer.update_status(robot, connected=False, driver="")
    assert "Running" in viewer._status.content and "Not connected" in viewer._status.content
    viewer.warn_slow()
    viewer.update_status(robot, connected=True, driver="ROS 2")
    assert "Slower" in viewer._status.content and "Nobody" in viewer._status.content
    robot.move(0.5, 0, 0)
    viewer.update_status(robot, connected=True, driver="ROS 2")
    assert "<b>ROS 2</b>" in viewer._status.content


@pytest.mark.parametrize(("camera", "heading"), [("Follow", 1.0), ("Above", 1.0), ("Behind", 0.0)])
def test_camera_keeps_the_robot_in_the_middle(viewer, camera, heading):
    robot = Robot("two_rooms", start=(5.0, 0.5))
    viewer.show(robot)
    robot.data.qpos[:2] = 1.0, -0.5
    robot.data.qpos[3:7] = math.cos(0.5), 0, 0, math.sin(0.5)
    run(robot, 0.01)
    viewer._camera.value = camera
    for _ in range(200):
        viewer.update(robot)
    turned = SO3(viewer._ground.wxyz)
    middle = turned @ robot.data.qpos[:3] + viewer._ground.position
    assert middle[:2] == pytest.approx([0, 0], abs=0.01)
    assert turned.compute_yaw_radians() + robot.heading == pytest.approx(heading, abs=0.02)


def test_walls_can_be_cut_at_any_height(viewer):
    robot = Robot("two_rooms")
    viewer.show(robot)
    wall = viewer._server.scene.get_handle_by_name(f"/world/0/{robot.model.geom('wall_west').id}")
    table = viewer._server.scene.get_handle_by_name(f"/world/0/{robot.model.geom('table_top').id}")
    for height, table_shown in ((2.7, True), (0.5, False)):
        viewer._wall_height.value = height
        viewer.update(robot)
        assert wall.position[2] + wall.dimensions[2] / 2 == pytest.approx(height)
        assert wall.position[2] - wall.dimensions[2] / 2 == pytest.approx(0)
        assert table.visible == table_shown


def test_page_draws_the_path(viewer):
    robot = Robot("two_rooms")
    viewer.show(robot)
    for x in (0.0, 0.1, 0.11, 0.3):
        robot.data.qpos[0] = x
        viewer.update(robot)
    path = viewer._server.scene.get_handle_by_name("/world/path").points
    assert path[:, :, 0] == pytest.approx(np.array([[0.0, 0.1], [0.1, 0.3]]))


def test_page_never_lags_behind_slow_movements(viewer):
    robot = Robot("two_rooms")
    viewer.show(robot)
    frame = viewer._server.scene.get_handle_by_name(f"/world/{robot.base}")
    for _ in range(50):
        robot.data.xpos[robot.base, 0] += 0.0001  # each step alone is too small to see
        viewer.update(robot)
        assert frame.position == pytest.approx(robot.data.xpos[robot.base], abs=0.001)
