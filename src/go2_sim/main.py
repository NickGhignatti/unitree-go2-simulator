"""Run a simulated Go2."""

import argparse
import contextlib
import os
import time

from go2_sim.lidar import Lidar
from go2_sim.messages import cloud_message
from go2_sim.network import Network
from go2_sim.robot import MOVE_TIMEOUT, WORLDS, Robot
from go2_sim.viewer import Viewer

STEPS_PER_STATE = 2  # 250 Hz
STEPS_PER_FRAME = 10  # 50 frames a second
STEPS_PER_STATUS = 100
PAUSE = 0.02
MAX_LAG = 0.25


def main() -> None:
    worlds = sorted(path.stem for path in WORLDS.glob("*.xml") if path.stem not in ("go2", "common"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", choices=worlds, default="two_rooms")
    parser.add_argument("--headless", action="store_true", help="no page in the browser")
    parser.add_argument("--domain", type=int, default=int(os.environ.get("ROS_DOMAIN_ID", 0)), help="ROS_DOMAIN_ID")
    parser.add_argument("--interface", default="lo", help="network interface; lo keeps it away from real robots")
    parser.add_argument("--move-timeout", type=float, default=MOVE_TIMEOUT, metavar="SECONDS",
                        help="how long one Move lasts, as on the real robot; inf: until the next command")
    arguments = parser.parse_args()

    network = Network(arguments.domain, arguments.interface)
    viewer = None if arguments.headless else Viewer(worlds, arguments.world)
    with contextlib.suppress(KeyboardInterrupt):
        if viewer is not None:
            viewer.open()
        while True:
            if viewer is not None:
                viewer.restart.clear()
            robot = Robot(arguments.world if viewer is None else viewer.world, arguments.move_timeout)
            run(robot, network, viewer)
    if viewer is not None:
        viewer.close()


def run(robot: Robot, network: Network, viewer: Viewer | None) -> None:
    """Simulates in real time, until the page asks for a restart."""
    lidar = Lidar(robot.model, robot.base)
    if viewer is not None:
        viewer.show(robot)
    epoch_ns = time.time_ns()
    start = time.perf_counter()
    step = 0
    while viewer is None or not viewer.restart.is_set():
        moves = network.moves()
        if viewer is not None:
            moves += viewer.moves()
            if viewer.paused:
                viewer.update(robot)
                time.sleep(PAUSE)
                start = time.perf_counter() - robot.data.time
                continue
        for move in moves:
            robot.move(*move)
        robot.step()
        step += 1

        if step % STEPS_PER_STATE == 0:
            network.state.write(robot.state(epoch_ns + round(robot.data.time * 1e9)))
        if (cloud := lidar.update(robot.data)) is not None:
            cloud_start, points = cloud
            network.cloud.write(cloud_message(points, epoch_ns + round(cloud_start * 1e9)))
            if viewer is not None:
                viewer.update_cloud(robot, points)
        if viewer is not None:
            if step % STEPS_PER_FRAME == 0:
                viewer.update(robot)
            if step % STEPS_PER_STATUS == 0:
                viewer.update_status(robot)

        lag = time.perf_counter() - start - robot.data.time
        if lag < 0:
            time.sleep(-lag)
        elif lag > MAX_LAG:
            print(f"too slow: {lag:.2f} s behind real time, slowing the simulation down", flush=True)
            start += lag


if __name__ == "__main__":
    main()
