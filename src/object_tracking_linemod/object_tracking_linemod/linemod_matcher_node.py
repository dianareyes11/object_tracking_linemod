#!/usr/bin/env python3
import os

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

import numpy as np
import cv2


class LinemodMatcherNode(Node):
    def __init__(self):
        super().__init__("linemod_matcher_node")

        # ---------------- Parameters ----------------
        self.declare_parameter("color_topic", "/camera/color/image_raw/compressed")
        self.declare_parameter(
            "templates_dir",
            "/home/diana/ws_object_tracking/src/object_tracking_linemod/assets/templates",
        )
        self.declare_parameter("class_id", "milk_carton")
        self.declare_parameter("match_threshold", 55.0)
        self.declare_parameter("debug_cv_window", True)

        self.color_topic = self.get_parameter("color_topic").value
        self.templates_dir = self.get_parameter("templates_dir").value
        self.class_id = self.get_parameter("class_id").value
        self.match_threshold = float(self.get_parameter("match_threshold").value)
        self.debug_cv_window = bool(self.get_parameter("debug_cv_window").value)

        # ---------------- LINEMOD detector ----------------
        modalities = [cv2.linemod.Modality.create("ColorGradient")]
        T_pyramid = [5, 8]
        self.detector = cv2.linemod.Detector(modalities, T_pyramid)

        # OpenCV expects a format string with %s for class_id
        self.classes_format = os.path.join(self.templates_dir, "linemod_%s.yml.gz")
        expected_file = self.classes_format % self.class_id

        if not os.path.exists(expected_file):
            self.get_logger().error(f"Expected LINEMOD file not found: {expected_file}")
        else:
            try:
                self.detector.readClasses([self.class_id], self.classes_format)
                self.get_logger().info(f"Loaded LINEMOD class '{self.class_id}'")
                self.get_logger().info(f"numTemplates = {self.detector.numTemplates()}")
            except Exception as e:
                self.get_logger().error(f"readClasses failed: {e}")

        # ---------------- ROS I/O ----------------
        self.status_pub = self.create_publisher(String, "/object_tracking/status", 10)
        self.sub = self.create_subscription(
            CompressedImage, self.color_topic, self.cb_color, 10
        )

        if self.debug_cv_window:
            cv2.namedWindow("LINEMOD Matcher", cv2.WINDOW_NORMAL)

    def _decode(self, msg: CompressedImage):
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)

    def cb_color(self, msg: CompressedImage):
        color = self._decode(msg)
        if color is None:
            return

        # Ensure BGR
        if color.ndim == 3 and color.shape[2] == 4:
            color = cv2.cvtColor(color, cv2.COLOR_BGRA2BGR)

        # ---------------- Match on FULL IMAGE ----------------
        matches = self.detector.match([color], self.match_threshold)

        # Unwrap OpenCV Python weirdness: (<Match>,) or ((<Match>,),)
        def unwrap(m):
            while isinstance(m, tuple) and len(m) == 1:
                m = m[0]
            return m

        flat_matches = [unwrap(m) for m in matches] if matches else []
        flat_matches = [
            m for m in flat_matches
            if hasattr(m, "similarity") and hasattr(m, "x") and hasattr(m, "y")
        ]

        best = max(flat_matches, key=lambda m: m.similarity) if flat_matches else None

        # ---------------- Visualization ----------------
        if not self.debug_cv_window:
            return

        view = color.copy()

        if best is not None:
            x = int(best.x)
            y = int(best.y)
            sim = float(best.similarity)
            class_id = str(best.class_id)
            template_id = int(best.template_id)

            try:
                templ = self.detector.getTemplates(class_id, template_id)[0]
                w = int(templ.width)
                h = int(templ.height)
            except Exception:
                w, h = 80, 80

            cv2.rectangle(view, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                view,
                f"{class_id} sim={sim:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
            )
            self.status_pub.publish(String(data=f"MATCH sim={sim:.1f}"))
        else:
            cv2.putText(
                view,
                "NO MATCH",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2,
            )
            self.status_pub.publish(String(data="NO_MATCH"))

        cv2.imshow("LINEMOD Matcher", view)
        cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = LinemodMatcherNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
