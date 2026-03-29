"""ROS2 inference node — subscribes to observations and infers attitude."""

import os
import joblib
import numpy as np

import torch
import torch.nn as nn
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, String
from ament_index_python.packages import get_package_share_directory


LABELS = {0: "Friendly", 1: "Hostile", 2: "Indifferent"}


class AttitudeMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class InferenceNode(Node):
    def __init__(self) -> None:
        super().__init__("inference_node")

        share_dir  = get_package_share_directory("attitude_inference")
        models_dir = os.path.join(share_dir, "models")

        # load scaler
        self._scaler = joblib.load(os.path.join(models_dir, "scaler.pkl"))

        # load model
        self._model = AttitudeMLP()
        self._model.load_state_dict(
            torch.load(os.path.join(models_dir, "phase1_baseline.pth"), map_location="cpu")
        )
        self._model.eval()

        self._pred_pub = self.create_publisher(String, "/agent_prediction", 10)
        self.create_subscription(
            Float32MultiArray, "/agent_observations", self._obs_cb, 10
        )
        self.get_logger().info("InferenceNode ready — subscribed to /agent_observations")

    def _obs_cb(self, msg: Float32MultiArray) -> None:
        latency, length, sentiment = msg.data[0], msg.data[1], msg.data[2]

        features = np.array([[length, latency, sentiment]], dtype=np.float32)
        features = self._scaler.transform(features)

        with torch.no_grad():
            logits    = self._model(torch.tensor(features))
            class_idx = int(torch.argmax(logits, dim=1).item())

        label = LABELS[class_idx]
        self.get_logger().info(
            f"[{latency:.3f}, {length:.3f}, {sentiment:.3f}] → Predicted: {label}"
        )

        pred_msg = String()
        pred_msg.data = label.lower()
        self._pred_pub.publish(pred_msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = InferenceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
