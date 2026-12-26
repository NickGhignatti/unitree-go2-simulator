"""Run a simulated Go2."""

import argparse
import contextlib
import os
import threading
import time

# on Wayland the window thread can block forever, and then the program cannot exit
if "DISPLAY" in os.environ:
    os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")

import mujoco.viewer

from go2_sim.lidar import Lidar
from go2_sim.messages import cloud_message
from go2_sim.network import Network
from go2_sim.robot import MOVE_TIMEOUT, WORLDS, Robot

STEPS_PER_STATE = 2  # 250 Hz
STEPS_PER_FRAME = 16  # about 30 frames a second
MAX_LAG = 0.25


def main() -> None:
    worlds = sorted(path.stem for path in WORLDS.glob("*.xml") if path.stem not in ("go2", "common"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", choices=worlds, default="two_rooms")
    parser.add_argument("--headless", action="store_true", help="no window")
    parser.add_argument("--domain", type=int, default=int(os.environ.get("ROS_DOMAIN_ID", 0)), help="ROS_DOMAIN_ID")
    parser.add_argument("--interface", default="lo", help="network interface; lo keeps it away from real robots")
    parser.add_argument("--move-timeout", type=float, default=MOVE_TIMEOUT, metavar="SECONDS",
                        help="how long one Move lasts, as on the real robot; inf: until the next command")
    arguments = parser.parse_args()

    robot = Robot(arguments.world, arguments.move_timeout)
    network = Network(arguments.domain, arguments.interface)
    window = contextlib.nullcontext() if arguments.headless else mujoco.viewer.launch_passive(robot.model, robot.data)
    with contextlib.suppress(KeyboardInterrupt), window as viewer:
        run(robot, network, viewer)
    # the window closes in its own thread, and exiting before it is done crashes
    for thread in threading.enumerate():
        if thread is not threading.current_thread():
            thread.join(timeout=2)


def run(robot: Robot, network: Network, viewer: mujoco.viewer.Handle | None) -> None:
    lidar = Lidar(robot.model, robot.base)
    epoch_ns = time.time_ns()
    start = time.perf_counter()
    step = 0
    while viewer is None or viewer.is_running():
        for move in network.moves():
            robot.move(*move)
        robot.step()
        step += 1

        if step % STEPS_PER_STATE == 0:
            network.state.write(robot.state(epoch_ns + round(robot.data.time * 1e9)))
        if (cloud := lidar.update(robot.data)) is not None:
            cloud_start, points = cloud
            network.cloud.write(cloud_message(points, epoch_ns + round(cloud_start * 1e9)))
        if viewer is not None and step % STEPS_PER_FRAME == 0:
            viewer.sync()

        lag = time.perf_counter() - start - robot.data.time
        if lag < 0:
            time.sleep(-lag)
        elif lag > MAX_LAG:
            print(f"too slow: {lag:.2f} s behind real time, slowing the simulation down", flush=True)
            start += lag


if __name__ == "__main__":
    main()
