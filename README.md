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
.venv/bin/go2-sim                # add --headless for no window
.venv/bin/pytest
```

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
| `/utlidar/cloud` | Same fields, rate and mount as the L1. Evenly spaced rays without noise. Every distance is 0.128 m too long, as on the real L1 |
| `/sportmodestate` | IMU, position and speed. Foot data and `range_obstacle` are zero |
| `/api/sport/request` | `Move` and `StopMove`. Other requests are ignored, and no response is sent |
| Walking | The body slides on stiff legs. No steps, so no gait vibration |

`calibration.yaml` holds the values the `calibration` package would measure on this robot.
Worlds are MuJoCo XML files in `src/go2_sim/worlds`. Room geometry goes in `group="1"`: the lidar
sees only that group.

## Why it is built this way

- **MuJoCo as a library, not a fork:** ray casting, contacts and the window are already there.
- **DDS without ROS 2:** MuJoCo needs a recent Python and Foxy has 3.8. Writing the messages
  straight to DDS lets each side keep its own version.

## Licences

Apache-2.0. The Go2 model (`worlds/go2.xml`, `worlds/assets`) comes from
[unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco), BSD-3-Clause.
