"""ROS2 simulator node — samples agent behavior and publishes observations."""

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, String

from attitude_inference.configs.sim_params import (
    LATENCY_PARAMS,
    LENGTH_PARAMS,
    SENTIMENT_PARAMS,
    TAU_HIGH,
    TAU_LOW,
    WC,
    WP,
)


def get_attitude(content: float, politeness: float) -> str:
    q = WC * content + WP * politeness
    if q > TAU_HIGH:
        return "friendly"
    if q > TAU_LOW:
        return "indifferent"
    return "hostile"


def generate_behavior(attitude: str) -> tuple[float, float, float]:
    lat_p = LATENCY_PARAMS[attitude]
    len_p = LENGTH_PARAMS[attitude]
    sen_p = SENTIMENT_PARAMS[attitude]

    latency   = float(np.random.lognormal(lat_p["mu"], lat_p["sigma"]))
    length    = float(np.random.lognormal(len_p["mu"], len_p["sigma"]))
    sentiment = float(np.random.beta(sen_p["alpha"], sen_p["beta"]))

    return latency, length, sentiment


class SimulatorNode(Node):
    def __init__(self) -> None:
        super().__init__("simulator")
        self._pub    = self.create_publisher(Float32MultiArray, "/agent_observations", 10)
        self._gt_pub = self.create_publisher(String, "/agent_ground_truth", 10)
        self.create_timer(1.0, self._timer_cb)
        self.get_logger().info("SimulatorNode started — publishing to /agent_observations at 1 Hz")

    def _timer_cb(self) -> None:
        content    = float(np.random.uniform(-1.0, 1.0))
        politeness = float(np.random.uniform(0.0, 1.0))

        attitude               = get_attitude(content, politeness)
        latency, length, sentiment = generate_behavior(attitude)

        self.get_logger().info(f"Ground truth attitude: {attitude}")

        msg = Float32MultiArray()
        msg.data = [latency, length, sentiment]
        self._pub.publish(msg)

        gt_msg = String()
        gt_msg.data = attitude
        self._gt_pub.publish(gt_msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SimulatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
