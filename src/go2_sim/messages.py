"""The robot's messages, as they travel on DDS. The names match what ROS 2 expects."""

from dataclasses import dataclass, field

import numpy as np
from cyclonedds.idl import IdlStruct
from cyclonedds.idl.types import array, float32, int8, int16, int32, int64, sequence, uint8, uint32

POINT = np.dtype({
    "names": ["x", "y", "z", "intensity", "ring", "time"],
    "formats": ["<f4", "<f4", "<f4", "<f4", "<u2", "<f4"],
    "offsets": [0, 4, 8, 16, 20, 24],
    "itemsize": 32,
})
ROS_FIELD_TYPE = {"<f4": 7, "<u2": 4}


@dataclass
class Time(IdlStruct, typename="builtin_interfaces::msg::dds_::Time_"):
    sec: int32
    nanosec: uint32


@dataclass
class Header(IdlStruct, typename="std_msgs::msg::dds_::Header_"):
    stamp: Time
    frame_id: str


@dataclass
class PointField(IdlStruct, typename="sensor_msgs::msg::dds_::PointField_"):
    name: str
    offset: uint32
    datatype: uint8
    count: uint32


@dataclass
class PointCloud2(IdlStruct, typename="sensor_msgs::msg::dds_::PointCloud2_"):
    header: Header
    height: uint32
    width: uint32
    fields: sequence[PointField]
    is_bigendian: bool
    point_step: uint32
    row_step: uint32
    data: sequence[uint8]
    is_dense: bool


@dataclass
class TimeSpec(IdlStruct, typename="unitree_go::msg::dds_::TimeSpec_"):
    sec: int32
    nanosec: uint32


@dataclass
class IMUState(IdlStruct, typename="unitree_go::msg::dds_::IMUState_"):
    quaternion: array[float32, 4]
    gyroscope: array[float32, 3]
    accelerometer: array[float32, 3]
    rpy: array[float32, 3]
    temperature: int8 = 0


@dataclass
class SportModeState(IdlStruct, typename="unitree_go::msg::dds_::SportModeState_"):
    stamp: TimeSpec
    error_code: uint32
    imu_state: IMUState
    mode: uint8
    progress: float32
    gait_type: uint8
    foot_raise_height: float32
    position: array[float32, 3]
    body_height: float32
    velocity: array[float32, 3]
    yaw_speed: float32
    range_obstacle: array[float32, 4] = field(default_factory=lambda: [0.0] * 4)
    foot_force: array[int16, 4] = field(default_factory=lambda: [0] * 4)
    foot_position_body: array[float32, 12] = field(default_factory=lambda: [0.0] * 12)
    foot_speed_body: array[float32, 12] = field(default_factory=lambda: [0.0] * 12)


@dataclass
class RequestIdentity(IdlStruct, typename="unitree_api::msg::dds_::RequestIdentity_"):
    id: int64
    api_id: int64


@dataclass
class RequestLease(IdlStruct, typename="unitree_api::msg::dds_::RequestLease_"):
    id: int64


@dataclass
class RequestPolicy(IdlStruct, typename="unitree_api::msg::dds_::RequestPolicy_"):
    priority: int32
    noreply: bool


@dataclass
class RequestHeader(IdlStruct, typename="unitree_api::msg::dds_::RequestHeader_"):
    identity: RequestIdentity
    lease: RequestLease
    policy: RequestPolicy


@dataclass
class Request(IdlStruct, typename="unitree_api::msg::dds_::Request_"):
    header: RequestHeader
    parameter: str
    binary: sequence[uint8]


def cloud_message(points: np.ndarray, stamp_ns: int) -> PointCloud2:
    """Packs an array of POINT into the cloud of /utlidar/cloud."""
    seconds, nanoseconds = divmod(stamp_ns, 1_000_000_000)
    fields = [PointField(name, POINT.fields[name][1], ROS_FIELD_TYPE[POINT[name].str], 1) for name in POINT.names]
    return PointCloud2(
        header=Header(Time(seconds, nanoseconds), "utlidar_lidar"),
        height=1, width=len(points), fields=fields, is_bigendian=False,
        point_step=POINT.itemsize, row_step=POINT.itemsize * len(points),
        data=points.tobytes(), is_dense=True)
