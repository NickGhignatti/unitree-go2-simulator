# go2_sim

A simulated Unitree Go2 that speaks the real robot's ROS 2 topics, so software written for the
robot can run without it. It runs on a laptop CPU, without an NVIDIA GPU.

```mermaid
flowchart LR
  sim["go2-sim (MuJoCo)"] -->|"/utlidar/cloud, 15.4 Hz"| stack["your ROS 2 stack"]
  sim -->|"/sportmodestate, 250 Hz"| stack
  stack -->|"/api/sport/request"| sim
```

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[test]'
.venv/bin/go2-sim                # opens the page in your browser; --headless runs without it
.venv/bin/go2-sim --world apartment
.venv/bin/pytest
```

![The page: the robot walks in the apartment while the lidar draws the walls](docs/page.webp)

On the page you can drive the robot, change world, pause and restart. Hold a button, or its key: `I` `K`
forward and back, `J` `L` turn, `U` `O` slide sideways. `P` pauses. Drag to look around, scroll to zoom. `Camera`
follows the robot, stays behind it, looks from above or stays still. The walls are drawn only up to `Wall height`, so
that you can see into the rooms; the robot and the lidar meet them at full height.

The top of the panel tells whether a ROS 2 node is connected, who drives the robot, and if the robot has fallen or the
computer is too slow. To start from another spot, press `Place robot` and click on the floor.

`Restart`, `Place robot` and a new world start again from zero: restart your ROS 2 stack too, or its map breaks.
The page answers only on this computer. From another one, use `ssh -L 8080:localhost:8080`.

ROS 2 is not needed by the simulator. On the ROS 2 side (tested with Foxy, CycloneDDS and
[unitree_ros2](https://github.com/unitreerobotics/unitree_ros2) messages):

```bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file://$PWD/ros2_loopback.xml
ros2 launch stack_bringup stack.launch.py calibration_file:=$PWD/calibration.yaml   # the unitree_go2 stack
```

In Docker, add `--network host`. The simulator and ROS 2 must use the same `ROS_DOMAIN_ID`.

> **Keep the simulator away from a real Go2.** By default it only talks on this machine (`lo`).
> With `--interface` on the robot's network, both publish the same topics and your stack mixes them.

## What is simulated

| Part | State |
|---|---|
| `/utlidar/cloud` | Same fields, rate, mount, ray pattern and noise as the L1 (see below). It also sees the robot's legs |
| `/sportmodestate` | IMU, position and speed. Foot data and `range_obstacle` are zero |
| `/api/sport/request` | `Move` and `StopMove`. Other requests are ignored, and no response is sent |
| Walking | Real steps, from a trained network. It is not Unitree's own controller, so the gait differs |

One `Move` lasts 1 s, as described for the real robot (not measured on ours): keep sending it, for
example 10 times a second. If the sender crashes, the robot stops. To make one `Move` last until
the next command, only in simulation, run `go2-sim --move-timeout inf`.

`calibration.yaml` holds the values the `calibration` package would measure on this robot.

## Worlds

| `--world` | What it is for |
|---|---|
| `two_rooms` | The quick check: two rooms, a door, a table |
| `apartment` | Six rooms on a corridor, furniture, doors from 0.7 to 1.4 m, two ways into one room |
| `office` | A ring of bare corridors, a dead end, a glass wall the lidar cannot see. Point-LIO drifts here |
| `obstacles` | Gaps of 0.9, 0.7 and 0.6 m, chairs, low boxes, a hanging bar, a U-shaped trap |

A world is a MuJoCo XML file. To make your own, copy one from `src/go2_sim/worlds` to any folder, keep its two `include`
lines, and run `go2-sim --world path/to/mine.xml`. The robot starts at x 0, y 0, facing +x. The lidar does not see the class
`glass`; it sees the others (`room`, `wood`, `fabric`, `ceramic`, `metal`, `cardboard`, `plant`), which differ only in
colour. For a shape without a class, set `group="1"`, or the lidar misses it. The page does not draw ellipsoids.

## How real is the lidar

The ray geometry is the formula of Unitree's [unilidar_sdk](https://github.com/unitreerobotics/unilidar_sdk).
Its angles and the noise were measured on Unitree's public L1 recording
([170 MB](https://oss-global-cdn.unitree.com/static/unilidar-2023-09-22-12-42-04.zip)).

| | Real | Simulated |
|---|---|---|
| Points per cloud, median (range) | 4081 (3759 to 4177), a Go2 | 4081 (3988 to 4124) |
| Spread of the points on a wall at 1.3 m / 3 m / 5.7 m | 10 / 29 / 38 mm, a standalone L1 | noise set to match |
| Spread of the floor in the final map | 46 to 59 mm, four Go2 maps | 36 to 48 mm |

Not checked against raw clouds of a Go2: how its 4100 points are spread over the 18 rings (a
standalone L1 sends half as many), and dark or shiny surfaces, which are noisier. Intensity is constant.

## Why it is built this way

- **MuJoCo as a library, not a fork:** ray casting and contacts are already there.
- **DDS without ROS 2:** MuJoCo needs a recent Python and Foxy has 3.8. Writing the messages
  straight to DDS lets each side keep its own version.
- **A page in the browser, with [viser](https://viser.studio):** the simulator stays in Python, and there is no
  graphics library to install. MuJoCo's own Studio is made for people who work on the physics, and it uses more CPU.
- **A trained network for walking:** it runs in 0.2 ms on a CPU. Alone it ignores slow commands, so
  `robot.py` corrects the speed it asks for with the speed it measures.

## Licences

Apache-2.0. The walking network (`policy/walk.onnx`) is `go2_moe_cts_164k_0.6715` from
[go2_rl_gym](https://github.com/wty-yy/go2_rl_gym/tree/gym), MIT. The Go2 model (`worlds/go2.xml`, `worlds/assets`) comes from
[unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco), BSD-3-Clause.
