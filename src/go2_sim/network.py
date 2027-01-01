"""The robot's topics on DDS."""

import json
import math

from cyclonedds.domain import Domain, DomainParticipant
from cyclonedds.pub import DataWriter
from cyclonedds.qos import Policy, Qos
from cyclonedds.sub import DataReader
from cyclonedds.topic import Topic
from cyclonedds.util import duration

from go2_sim.messages import PointCloud2, Request, SportModeState

STOP_MOVE = 1003
MOVE = 1008

CONFIG = """<CycloneDDS><Domain><General><Interfaces>
  <NetworkInterface name="{interface}" multicast="{multicast}"/>
</Interfaces></General>
<Discovery><ParticipantIndex>auto</ParticipantIndex><MaxAutoParticipantIndex>100</MaxAutoParticipantIndex>{peers}</Discovery>
</Domain></CycloneDDS>"""
# ROS 2 reads the first version of the DDS byte format only
ROS_FORMAT = Policy.DataRepresentation(use_cdrv0_representation=True)


def parse_move(request: Request) -> tuple[float, float, float] | None:
    """The speeds of a Move or StopMove request, or None for any other or malformed request."""
    if request.header.identity.api_id == STOP_MOVE:
        return 0.0, 0.0, 0.0
    if request.header.identity.api_id != MOVE:
        return None
    try:
        parameter = json.loads(request.parameter)
        speeds = float(parameter["x"]), float(parameter["y"]), float(parameter["z"])
    except (ValueError, KeyError, TypeError):
        return None
    return speeds if all(map(math.isfinite, speeds)) else None


class Network:
    def __init__(self, domain_id: int, interface: str):
        loopback = interface == "lo"
        self._domain = Domain(domain_id, CONFIG.format(
            interface=interface, multicast="false" if loopback else "default",
            peers='<Peers><Peer address="localhost"/></Peers>' if loopback else ""))
        participant = DomainParticipant(domain_id)
        output = Qos(Policy.Reliability.Reliable(duration(milliseconds=10)), Policy.History.KeepLast(5), ROS_FORMAT)
        self.cloud = DataWriter(participant, Topic(participant, "rt/utlidar/cloud", PointCloud2), qos=output)
        self.state = DataWriter(participant, Topic(participant, "rt/sportmodestate", SportModeState), qos=output)
        self._requests = DataReader(participant, Topic(participant, "rt/api/sport/request", Request),
                                    qos=Qos(Policy.Reliability.BestEffort, Policy.History.KeepLast(10), ROS_FORMAT))

    def connected(self) -> bool:
        """Whether any other program listens to the robot or can command it."""
        return bool(self.cloud.get_matched_subscriptions() or self.state.get_matched_subscriptions()
                    or self._requests.get_matched_publications())

    def moves(self) -> list[tuple[float, float, float]]:
        samples = self._requests.take(N=10)
        moves = [parse_move(sample) for sample in samples if isinstance(sample, Request)]
        return [move for move in moves if move is not None]
