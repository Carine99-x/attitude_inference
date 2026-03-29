"""ROS2 diagnostic node — matches ground truth and predictions to compute accuracy."""

from collections import deque

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class DiagnosticNode(Node):
    def __init__(self) -> None:
        super().__init__("diagnostic_node")

        self._gt_queue   = deque()
        self._pred_queue = deque()

        self._total       = 0
        self._correct     = 0
        self._class_total = {"friendly": 0, "indifferent": 0, "hostile": 0}
        self._class_correct = {"friendly": 0, "indifferent": 0, "hostile": 0}
        self._window_correct = 0

        self.create_subscription(String, "/agent_ground_truth", self._gt_cb, 10)
        self.create_subscription(String, "/agent_prediction",   self._pred_cb, 10)
        self.get_logger().info("DiagnosticNode ready — matching ground truth and predictions")

    def _gt_cb(self, msg: String) -> None:
        self._gt_queue.append(msg.data.lower())
        self._try_match()

    def _pred_cb(self, msg: String) -> None:
        self._pred_queue.append(msg.data.lower())
        self._try_match()

    def _try_match(self) -> None:
        while self._gt_queue and self._pred_queue:
            gt   = self._gt_queue.popleft()
            pred = self._pred_queue.popleft()

            self._total += 1
            self._class_total[gt] += 1

            if gt == pred:
                self._correct += 1
                self._window_correct += 1
                self._class_correct[gt] += 1

            if self._total % 10 == 0:
                window_acc = self._window_correct / 10 * 100
                total_acc  = self._correct / self._total * 100
                self.get_logger().info(
                    f"Sample {self._total} | "
                    f"Acc: {self._window_correct}/10 ({window_acc:.1f}%) | "
                    f"Total: {self._correct}/{self._total} ({total_acc:.1f}%)"
                )
                self.get_logger().info(
                    f"Correct: "
                    f"friendly={self._class_correct['friendly']}/{self._class_total['friendly']}  "
                    f"indifferent={self._class_correct['indifferent']}/{self._class_total['indifferent']}  "
                    f"hostile={self._class_correct['hostile']}/{self._class_total['hostile']}"
                )
                self._window_correct = 0


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DiagnosticNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
