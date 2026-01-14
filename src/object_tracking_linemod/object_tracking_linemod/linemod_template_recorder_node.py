#!/usr/bin/env python3
import os
import json

import rclpy
from rclpy.node import Node

from std_msgs.msg import String
from sensor_msgs.msg import CompressedImage, CameraInfo

from message_filters import Subscriber, ApproximateTimeSynchronizer

import numpy as np
import cv2


class LinemodTemplateRecorderNode(Node):
    def __init__(self):
        super().__init__("linemod_template_recorder_node")

        # --- Topics ---
        self.declare_parameter("color_topic", "/camera/color/image_raw/compressed")
        self.declare_parameter("depth_topic", "/camera/depth/image_raw/compressed")
        self.declare_parameter("camera_info_topic", "/camera/color/camera_info")

        # --- Sync ---
        self.declare_parameter("sync_queue_size", 20)
        self.declare_parameter("sync_slop", 0.05)

        # --- Template recording ---
        self.declare_parameter("templates_dir", "assets/templates")
        self.declare_parameter("class_id", "object")
        self.declare_parameter("record_mode", "manual")  # "manual" or "auto"
        self.declare_parameter("record_max_templates", 15)
        self.declare_parameter("record_every_n_frames", 60)

        # --- ROI ---
        self.declare_parameter("interactive_roi", True)
        self.declare_parameter("roi_x", 0)
        self.declare_parameter("roi_y", 0)
        self.declare_parameter("roi_w", 0)
        self.declare_parameter("roi_h", 0)
        self.declare_parameter("roi_each_capture", True)

        #OpenCV
        self.declare_parameter("classes_file", "linemod_classes.yaml")

        # --- Debug window ---
        self.declare_parameter("debug_cv_window", True)

        # Load params
        self.color_topic = self.get_parameter("color_topic").value
        self.depth_topic = self.get_parameter("depth_topic").value
        self.camera_info_topic = self.get_parameter("camera_info_topic").value

        self.sync_queue_size = int(self.get_parameter("sync_queue_size").value)
        self.sync_slop = float(self.get_parameter("sync_slop").value)

        self.templates_dir = self.get_parameter("templates_dir").value
        self.class_id = self.get_parameter("class_id").value
        self.classes_file = self.get_parameter("classes_file").value
        self.classes_file_abs = os.path.join(self.templates_dir, self.classes_file)

        self.roi_each_capture = bool(self.get_parameter("roi_each_capture").value)

        self.record_mode = str(self.get_parameter("record_mode").value).strip().lower()
        if self.record_mode not in ("manual", "auto"):
            self.get_logger().warn(f"record_mode='{self.record_mode}' invalid. Falling back to 'manual'.")
            self.record_mode = "manual"

        self.record_max_templates = int(self.get_parameter("record_max_templates").value)
        self.record_every_n_frames = int(self.get_parameter("record_every_n_frames").value)

        self.interactive_roi = bool(self.get_parameter("interactive_roi").value)
        self.roi_x = int(self.get_parameter("roi_x").value)
        self.roi_y = int(self.get_parameter("roi_y").value)
        self.roi_w = int(self.get_parameter("roi_w").value)
        self.roi_h = int(self.get_parameter("roi_h").value)

        self.debug_cv_window = bool(self.get_parameter("debug_cv_window").value)

        self.meta_file_abs = os.path.join(self.templates_dir, "templates_meta.json")

        # Status publisher (optional but handy)
        self.status_pub = self.create_publisher(String, "/object_tracking/status", 10)

        # LINEMOD detector (RGB-only for now to make template extraction reliable)
        modalities = [cv2.linemod.Modality.create("ColorGradient")]
        T_pyramid = [5, 8]  # common default pyramid steps
        self.detector = cv2.linemod.Detector(modalities, T_pyramid)
        self.get_logger().info("Using RGB-only LINEMOD (ColorGradient modality).")

        # State
        self._frame_count = 0
        self._roi_selected_this_run = False

        # Subscribers (synced)
        self.sub_color = Subscriber(self, CompressedImage, self.color_topic)
        self.sub_depth = Subscriber(self, CompressedImage, self.depth_topic)
        self.sub_cinfo = Subscriber(self, CameraInfo, self.camera_info_topic)

        self.sync = ApproximateTimeSynchronizer(
            [self.sub_color, self.sub_depth, self.sub_cinfo],
            queue_size=self.sync_queue_size,
            slop=self.sync_slop,
        )
        self.sync.registerCallback(self.synced_callback)

        self.get_logger().info("Template recorder node ready.")
        self.get_logger().info(f"templates_dir: {self.templates_dir}")
        self.get_logger().info(f"class_id: {self.class_id}")
        self.get_logger().info(f"record_mode: {self.record_mode} | max_templates: {self.record_max_templates}")

        if self.record_mode == "manual":
            self.get_logger().info("Manual keys: c=capture, r=reselect ROI, q=quit")

    def _publish_status(self, text: str):
        msg = String()
        msg.data = text
        self.status_pub.publish(msg)

    def _decode_compressed_image(self, msg: CompressedImage):
        np_arr = np.frombuffer(msg.data, dtype=np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
        return img

    def _ensure_roi_selected(self, color_bgr):
        if not self.interactive_roi or self._roi_selected_this_run:
            return
        if not self.debug_cv_window:
            self.get_logger().warn("interactive_roi=true but debug_cv_window=false; cannot show ROI selector.")
            self._roi_selected_this_run = True
            return

        self.get_logger().info("Select ROI around the object, press ENTER to confirm.")
        roi = cv2.selectROI("Select ROI (ENTER to confirm)", color_bgr, fromCenter=False, showCrosshair=True)
        cv2.destroyWindow("Select ROI (ENTER to confirm)")

        x, y, w, h = [int(v) for v in roi]
        if w > 0 and h > 0:
            self.roi_x, self.roi_y, self.roi_w, self.roi_h = x, y, w, h
            self.get_logger().info(f"ROI set: x={x}, y={y}, w={w}, h={h}")
        else:
            self.get_logger().warn("ROI selection cancelled/invalid; using previous ROI (or full image).")

        self._roi_selected_this_run = True

    def _make_roi_mask(self, height: int, width: int) -> np.ndarray:
        if self.roi_w > 0 and self.roi_h > 0:
            x0 = max(0, self.roi_x)
            y0 = max(0, self.roi_y)
            x1 = min(width, x0 + self.roi_w)
            y1 = min(height, y0 + self.roi_h)
            mask = np.zeros((height, width), dtype=np.uint8)
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = 255
                return mask
        return np.full((height, width), 255, dtype=np.uint8)

    def _save_template_sample(self, color_bgr, depth_u16, mask_u8, template_id: int):
        os.makedirs(self.templates_dir, exist_ok=True)
        idx = int(template_id)

        color_path = os.path.join(self.templates_dir, f"color_{idx:03d}.png")
        depth_path = os.path.join(self.templates_dir, f"depth_{idx:03d}.png")
        mask_path = os.path.join(self.templates_dir, f"mask_{idx:03d}.png")

        cv2.imwrite(color_path, color_bgr)
        cv2.imwrite(depth_path, depth_u16)
        cv2.imwrite(mask_path, mask_u8)

        meta = {"class_id": self.class_id, "samples": []}
        if os.path.exists(self.meta_file_abs):
            try:
                with open(self.meta_file_abs, "r") as f:
                    meta = json.load(f)
            except Exception:
                pass

        meta.setdefault("samples", [])
        meta["samples"].append({
            "template_id": idx,
            "color": os.path.basename(color_path),
            "depth": os.path.basename(depth_path),
            "mask": os.path.basename(mask_path),
        })

        with open(self.meta_file_abs, "w") as f:
            json.dump(meta, f, indent=2)

        self.get_logger().info(f"Saved template files for template_id={idx}")

    def synced_callback(self, color_msg: CompressedImage, depth_msg: CompressedImage, _cinfo_msg: CameraInfo):
        self._frame_count += 1

        color = self._decode_compressed_image(color_msg)
        depth = self._decode_compressed_image(depth_msg)

        if color is None or depth is None:
            self.get_logger().warn("Failed to decode color/depth compressed images.")
            return

        # Ensure color is BGR 3-channel for ColorGradient
        if color.ndim == 3 and color.shape[2] == 4:
            color = cv2.cvtColor(color, cv2.COLOR_BGRA2BGR)

        # Depth expectation (we're not using it for addTemplate right now, but we save it)
        if depth.dtype != np.uint16:
            self.get_logger().warn(f"Depth dtype is {depth.dtype}, expected uint16. (Saving anyway)")

        self._ensure_roi_selected(color)

        # Stop once we have enough templates
        if self.detector.numTemplates() >= self.record_max_templates:
            self._publish_status(f"TEMPLATES_READY total={self.detector.numTemplates()}")
            return

        # Decide capture
        capture_now = False
        debug_this_frame = False  # only print debug when we actually capture

        if self.record_mode == "auto":
            capture_now = (self._frame_count % self.record_every_n_frames == 0)
            if capture_now:
                debug_this_frame = True
        else:
            # manual
            if not self.debug_cv_window:
                return

            view = color.copy()
            if self.roi_w > 0 and self.roi_h > 0:
                x, y, w, h = self.roi_x, self.roi_y, self.roi_w, self.roi_h
                cv2.rectangle(view, (x, y), (x + w, y + h), (255, 0, 0), 2)

            cv2.putText(view, "c=capture | r=reselect ROI | q=quit",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("LINEMOD Template Capture", view)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('r'):
                self._roi_selected_this_run = False
                self._ensure_roi_selected(color)
            elif key == ord('c'):
                # If enabled, choose ROI on-demand for this capture
                if self.roi_each_capture and self.debug_cv_window:
                    roi = cv2.selectROI("Select ROI for capture (ENTER to confirm)", color, fromCenter=False, showCrosshair=True)
                    cv2.destroyWindow("Select ROI for capture (ENTER to confirm)")
                    x, y, w, h = [int(v) for v in roi]
                    if w > 0 and h > 0:
                        self.roi_x, self.roi_y, self.roi_w, self.roi_h = x, y, w, h
                        self._roi_selected_this_run = True
                        self.get_logger().info(f"Capture ROI: x={x}, y={y}, w={w}, h={h}")
                    else:
                        self.get_logger().warn("Capture ROI invalid/cancelled; skipping capture.")
                        return
                capture_now = True
                debug_this_frame = True
                
            elif key == ord('q'):
                self.get_logger().info("Quitting template recording (node still running).")
                self._publish_status("RECORDING_STOPPED")
                try:
                    cv2.destroyWindow("LINEMOD Template Capture")
                except Exception:
                    pass
                return

        if not capture_now:
            return

        # Debug prints ONLY when capturing
        if debug_this_frame:
            self.get_logger().warn(
                f"COLOR dtype={color.dtype} shape={color.shape} min={int(np.min(color))} max={int(np.max(color))}"
            )
            self.get_logger().warn(
                f"DEPTH format='{depth_msg.format}' dtype={depth.dtype} shape={depth.shape} "
                f"min={int(np.min(depth))} max={int(np.max(depth))}"
            )

            # depth ROI validity (just for sanity)
            if self.roi_w > 0 and self.roi_h > 0:
                x0 = max(0, self.roi_x)
                y0 = max(0, self.roi_y)
                x1 = min(depth.shape[1], x0 + self.roi_w)
                y1 = min(depth.shape[0], y0 + self.roi_h)
                depth_roi = depth[y0:y1, x0:x1]
            else:
                depth_roi = depth
            roi_valid = int(np.count_nonzero(depth_roi > 0))
            roi_total = int(depth_roi.size)
            self.get_logger().warn(f"DEPTH ROI valid={roi_valid}/{roi_total} ({(100.0*roi_valid/max(1,roi_total)):.1f}%)")

        # Crop to ROI so we don't need a mask (workaround for mask-related failures in some OpenCV Python builds)
        if self.roi_w > 0 and self.roi_h > 0:
            x0 = max(0, self.roi_x)
            y0 = max(0, self.roi_y)
            x1 = min(color.shape[1], x0 + self.roi_w)
            y1 = min(color.shape[0], y0 + self.roi_h)
            color_crop = color[y0:y1, x0:x1]
        else:
            color_crop = color

        # Call addTemplate WITHOUT a mask
        tid = self.detector.addTemplate([color_crop], self.class_id, None)
        if isinstance(tid, tuple):
            tid = tid[0]

        if tid == -1:
            self.get_logger().warn("addTemplate failed (-1).")
            self._publish_status("TEMPLATE_CAPTURE_FAILED")
            return

        self.get_logger().info(
            f"Captured template_id={tid} total={self.detector.numTemplates()}/{self.record_max_templates}"
        )

        dummy_mask = np.full(color_crop.shape[:2], 255, dtype=np.uint8)
        self._save_template_sample(color_crop, depth, dummy_mask, int(tid))
        # Save detector templates in OpenCV-native format for easy loading later
        try:
            # Save detector templates in OpenCV-native format (expects a *format* string with %s for class_id)
            classes_format = os.path.join(self.templates_dir, "linemod_%s.yml.gz")
            try:
                self.detector.writeClasses(classes_format)
                self.get_logger().info(f"Wrote LINEMOD classes using format: {classes_format}")
            except Exception as e:
                self.get_logger().warn(f"Failed to writeClasses(): {e}")


            self.get_logger().info(f"Wrote LINEMOD classes to: {self.classes_file_abs}")
        except Exception as e:
            self.get_logger().warn(f"Failed to writeClasses(): {e}")

        self._publish_status(f"TEMPLATE_CAPTURED tid={tid} total={self.detector.numTemplates()}")

def main(args=None):
    rclpy.init(args=args)
    node = LinemodTemplateRecorderNode()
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
