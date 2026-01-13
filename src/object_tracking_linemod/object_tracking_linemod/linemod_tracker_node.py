#!/usr/bin/env python3
import os
import json
from dataclasses import dataclass

import rclpy
from rclpy.node import Node

from std_msgs.msg import String
from sensor_msgs.msg import CompressedImage, CameraInfo
from geometry_msgs.msg import PoseStamped, TransformStamped
from tf2_ros import TransformBroadcaster

from message_filters import Subscriber, ApproximateTimeSynchronizer

import numpy as np
import cv2


@dataclass
class MatchInfo:
    has_match: bool
    template_id: int = -1
    class_id: str = ""
    similarity: float = 0.0
    x: int = 0
    y: int = 0


class LinemodTrackerNode(Node):
    def __init__(self):
        super().__init__("linemod_tracker_node")

        # =========================
        # 1) Camera/topic parameters
        # =========================
        self.declare_parameter("color_topic", "/camera/color/image_raw/compressed")
        self.declare_parameter("depth_topic", "/camera/depth/image_raw/compressed")
        self.declare_parameter("camera_info_topic", "/camera/color/camera_info")
        self.declare_parameter("camera_frame", "camera_color_optical_frame")
        self.declare_parameter("object_frame", "tracked_object")

        self.declare_parameter("sync_queue_size", 20)
        self.declare_parameter("sync_slop", 0.05)
        self.declare_parameter("log_every_n_frames", 30)

        self.color_topic = self.get_parameter("color_topic").value
        self.depth_topic = self.get_parameter("depth_topic").value
        self.camera_info_topic = self.get_parameter("camera_info_topic").value
        self.camera_frame = self.get_parameter("camera_frame").value
        self.object_frame = self.get_parameter("object_frame").value

        self.sync_queue_size = int(self.get_parameter("sync_queue_size").value)
        self.sync_slop = float(self.get_parameter("sync_slop").value)
        self.log_every_n_frames = int(self.get_parameter("log_every_n_frames").value)

        # =========================
        # 2) LINEMOD/tracker parameters
        # =========================
        self.declare_parameter("templates_dir", "assets/templates")
        self.declare_parameter("class_id", "object")
        self.declare_parameter("match_threshold", 80.0)

        # Template recording parameters
        self.declare_parameter("record_templates", False)
        self.declare_parameter("record_max_templates", 15)
        self.declare_parameter("record_every_n_frames", 60)

        # ROI (static fallback) + interactive ROI
        self.declare_parameter("roi_x", 0)
        self.declare_parameter("roi_y", 0)
        self.declare_parameter("roi_w", 0)
        self.declare_parameter("roi_h", 0)
        self.declare_parameter("interactive_roi", True)     # if True, shows selectROI once when recording begins

        # Record mode: "auto" or "manual"
        self.declare_parameter("record_mode", "auto")        # manual: press 'c' to capture, 'q' to exit record mode

        # Depth sampling around target pixel
        self.declare_parameter("depth_window", 9)
        self.declare_parameter("min_depth_m", 0.1)
        self.declare_parameter("max_depth_m", 2.0)

        # Publishing / gating behavior
        self.declare_parameter("publish_pose_when_no_match", False)  # if False, pose only published when match exists
        self.declare_parameter("publish_status", True)

        # Debug UI window behavior (OpenCV)
        self.declare_parameter("debug_cv_window", True)  # show a small window during manual capture/ROI selection

        # Load parameters
        self.templates_dir = self.get_parameter("templates_dir").value
        self.class_id = self.get_parameter("class_id").value
        self.match_threshold = float(self.get_parameter("match_threshold").value)

        self.record_templates = bool(self.get_parameter("record_templates").value)
        self.record_max_templates = int(self.get_parameter("record_max_templates").value)
        self.record_every_n_frames = int(self.get_parameter("record_every_n_frames").value)

        self.roi_x = int(self.get_parameter("roi_x").value)
        self.roi_y = int(self.get_parameter("roi_y").value)
        self.roi_w = int(self.get_parameter("roi_w").value)
        self.roi_h = int(self.get_parameter("roi_h").value)
        self.interactive_roi = bool(self.get_parameter("interactive_roi").value)

        self.record_mode = str(self.get_parameter("record_mode").value).strip().lower()
        if self.record_mode not in ("auto", "manual"):
            self.get_logger().warn(f"record_mode='{self.record_mode}' invalid. Falling back to 'auto'.")
            self.record_mode = "auto"

        self.depth_window = int(self.get_parameter("depth_window").value)
        self.min_depth_m = float(self.get_parameter("min_depth_m").value)
        self.max_depth_m = float(self.get_parameter("max_depth_m").value)

        self.publish_pose_when_no_match = bool(self.get_parameter("publish_pose_when_no_match").value)
        self.publish_status = bool(self.get_parameter("publish_status").value)
        self.debug_cv_window = bool(self.get_parameter("debug_cv_window").value)

        # Meta file inside templates dir
        self.meta_file_abs = os.path.join(self.templates_dir, "templates_meta.json")

        # =========================
        # 3) Publishers
        # =========================
        self.pose_pub = self.create_publisher(PoseStamped, "/tracked_object/pose", 10)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.debug_pub = self.create_publisher(
            CompressedImage, "/object_tracking/debug_image/compressed", 10
        )
        self.status_pub = self.create_publisher(String, "/object_tracking/status", 10)

        # =========================
        # 4) State variables
        # =========================
        self._frame_count = 0
        self._roi_selected_this_run = False
        self._last_status_text = ""
        self._last_match = MatchInfo(has_match=False)

        # =========================
        # 5) Create LINEMOD detector + load templates
        # =========================
        self.detector = cv2.linemod.getDefaultLINEMOD()
        self._have_templates = self._load_templates_from_disk()
        self.get_logger().info(f"_have_templates after load: {self._have_templates} | detector.numTemplates()={self.detector.numTemplates()}")

        # =========================
        # 6) Logging summary
        # =========================
        self.get_logger().info("Starting LINEMOD tracker node...")
        self.get_logger().info(f"color_topic: {self.color_topic}")
        self.get_logger().info(f"depth_topic: {self.depth_topic}")
        self.get_logger().info(f"camera_info_topic: {self.camera_info_topic}")
        self.get_logger().info(f"camera_frame: {self.camera_frame}")
        self.get_logger().info(f"object_frame: {self.object_frame}")
        self.get_logger().info(f"templates_dir: {self.templates_dir}")
        self.get_logger().info(f"templates_meta: {self.meta_file_abs}")
        self.get_logger().info(f"match_threshold: {self.match_threshold}")
        self.get_logger().info(f"depth_window: {self.depth_window} | depth range: [{self.min_depth_m}, {self.max_depth_m}] m")
        self.get_logger().info(f"record_templates: {self.record_templates} | record_mode: {self.record_mode}")
        self.get_logger().info(f"interactive_roi: {self.interactive_roi} | static ROI: x={self.roi_x} y={self.roi_y} w={self.roi_w} h={self.roi_h}")
        self.get_logger().info(f"publish_pose_when_no_match: {self.publish_pose_when_no_match}")
        self.get_logger().info(f"debug_cv_window: {self.debug_cv_window}")

        if self._have_templates:
            self.get_logger().info(
                f"Loaded templates into detector: templates={self.detector.numTemplates()} classes={self.detector.numClasses()}"
            )
        else:
            self.get_logger().warn(
                "No templates loaded yet. (Enable record_templates to record templates.)"
            )

        # =========================
        # 7) message_filters sync subscribers
        # =========================
        self.sub_color = Subscriber(self, CompressedImage, self.color_topic)
        self.sub_depth = Subscriber(self, CompressedImage, self.depth_topic)
        self.sub_cinfo = Subscriber(self, CameraInfo, self.camera_info_topic)

        self.sync = ApproximateTimeSynchronizer(
            [self.sub_color, self.sub_depth, self.sub_cinfo],
            queue_size=self.sync_queue_size,
            slop=self.sync_slop,
        )
        self.sync.registerCallback(self.synced_callback)

        self.get_logger().info("Node ready. Waiting for synced frames...")

    # ============================================================
    # Utility: decode CompressedImage -> numpy
    # ============================================================
    def _decode_compressed_image(self, msg: CompressedImage):
        np_arr = np.frombuffer(msg.data, dtype=np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
        return img

    # ============================================================
    # Utility: robust depth at pixel (u,v) median in window (mm->m)
    # ============================================================
    def _depth_at_pixel_m(self, depth_u16, u: int, v: int, win: int):
        h, w = depth_u16.shape[:2]
        r = max(1, win // 2)

        u0 = max(0, u - r)
        u1 = min(w, u + r + 1)
        v0 = max(0, v - r)
        v1 = min(h, v + r + 1)

        patch = depth_u16[v0:v1, u0:u1].astype(np.float32)
        valid = patch[patch > 0]
        if valid.size == 0:
            return None

        z_m = float(np.median(valid)) / 1000.0
        if z_m < self.min_depth_m or z_m > self.max_depth_m:
            return None
        return z_m

    # ============================================================
    # ROI handling
    # ============================================================
    def _ensure_roi_selected(self, color_bgr):
        """
        If interactive ROI is enabled and recording is enabled, ask user once to select ROI.
        """
        if not self.interactive_roi:
            return

        if self._roi_selected_this_run:
            return

        # Only do interactive selection when recording is enabled
        if not self.record_templates:
            return

        if not self.debug_cv_window:
            self.get_logger().warn("interactive_roi is true but debug_cv_window is false; skipping ROI selection.")
            self._roi_selected_this_run = True
            return

        self.get_logger().info("Interactive ROI selection: A window will open. Draw a rectangle around the object and press ENTER.")
        self.get_logger().info("Tip: keep a little margin around the milk carton.")

        # OpenCV expects BGR image
        roi = cv2.selectROI("Select ROI (press ENTER to confirm)", color_bgr, fromCenter=False, showCrosshair=True)
        cv2.destroyWindow("Select ROI (press ENTER to confirm)")

        x, y, w, h = [int(v) for v in roi]
        if w <= 0 or h <= 0:
            self.get_logger().warn("ROI selection cancelled or invalid. Using existing static ROI (or full image if ROI not set).")
        else:
            self.roi_x, self.roi_y, self.roi_w, self.roi_h = x, y, w, h
            self.get_logger().info(f"Selected ROI: x={x}, y={y}, w={w}, h={h}")
            self.get_logger().info("Copy these into tracker.yaml if you want a fixed ROI:")
            self.get_logger().info(f"  roi_x: {x}\n  roi_y: {y}\n  roi_w: {w}\n  roi_h: {h}")

        self._roi_selected_this_run = True

    def _make_roi_mask(self, height: int, width: int) -> np.ndarray:
        """
        Returns uint8 mask 0/255. If roi_w/roi_h <= 0 -> full image.
        """
        if self.roi_w > 0 and self.roi_h > 0:
            x0 = max(0, self.roi_x)
            y0 = max(0, self.roi_y)
            x1 = min(width, x0 + self.roi_w)
            y1 = min(height, y0 + self.roi_h)
            mask = np.zeros((height, width), dtype=np.uint8)
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = 255
            else:
                mask[:, :] = 255
            return mask
        else:
            return np.full((height, width), 255, dtype=np.uint8)

    # ============================================================
    # Debug image publisher (Compressed JPEG)
    # ============================================================
    def _publish_debug_image(self, header, bgr_img, overlay_lines, target_u: int, target_v: int, roi_box=None):
        """
        overlay_lines: list[str]
        roi_box: (x,y,w,h) or None
        """
        h, w = bgr_img.shape[:2]
        cx, cy = w // 2, h // 2

        # Center cross (green)
        cv2.drawMarker(
            bgr_img, (cx, cy), (0, 255, 0),
            markerType=cv2.MARKER_CROSS, markerSize=20, thickness=2
        )

        # Target pixel circle (red)
        cv2.circle(bgr_img, (int(target_u), int(target_v)), 8, (0, 0, 255), 2)

        # ROI rectangle (blue)
        if roi_box is not None:
            x, y, rw, rh = roi_box
            if rw > 0 and rh > 0:
                cv2.rectangle(bgr_img, (x, y), (x + rw, y + rh), (255, 0, 0), 2)

        # Text overlay
        cv2.putText(
            bgr_img, "object_tracking_linemod (debug)",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2
        )
        y0 = 65
        for i, line in enumerate(overlay_lines[:6]):  # avoid too much text
            cv2.putText(
                bgr_img, line,
                (10, y0 + i * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
            )

        ok, encoded = cv2.imencode(".jpg", bgr_img)
        if not ok:
            self.get_logger().warn("Failed to encode debug image.")
            return

        msg = CompressedImage()
        msg.header = header
        msg.format = "jpeg"
        msg.data = encoded.tobytes()
        self.debug_pub.publish(msg)

    # ============================================================
    # Templates save/load
    # ============================================================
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
                meta = {"class_id": self.class_id, "samples": []}

        meta.setdefault("samples", [])
        meta["samples"].append({
            "template_id": idx,
            "color": os.path.basename(color_path),
            "depth": os.path.basename(depth_path),
            "mask": os.path.basename(mask_path),
        })

        with open(self.meta_file_abs, "w") as f:
            json.dump(meta, f, indent=2)

        self.get_logger().info(f"Saved template sample files for template_id={idx}")

    def _load_templates_from_disk(self) -> bool:
        if not os.path.exists(self.meta_file_abs):
            return False

        try:
            with open(self.meta_file_abs, "r") as f:
                meta = json.load(f)
        except Exception as e:
            self.get_logger().warn(f"Failed to read templates meta JSON: {e}")
            return False

        samples = meta.get("samples", [])
        if not samples:
            return False

        loaded = 0
        for s in samples:
            color_path = os.path.join(self.templates_dir, s["color"])
            depth_path = os.path.join(self.templates_dir, s["depth"])
            mask_path = os.path.join(self.templates_dir, s["mask"])

            color = cv2.imread(color_path, cv2.IMREAD_COLOR)
            depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            if color is None or depth is None or mask is None:
                self.get_logger().warn(f"Skipping sample with missing files: {s}")
                continue

            tid = self.detector.addTemplate([color, depth], self.class_id, mask)
            if isinstance(tid, tuple):
                tid = tid[0]
            if tid == -1:
                self.get_logger().warn(f"addTemplate failed while loading sample: {s}")
                continue

            loaded += 1

        if loaded > 0:
            self.get_logger().info(f"Loaded {loaded} templates from disk into LINEMOD detector.")
        return loaded > 0

    # ============================================================
    # Status publishing
    # ============================================================
    def _publish_status(self, text: str, force: bool = False):
        if not self.publish_status:
            return

        # Force publish every N status calls (or when text changes)
        if (not force) and (text == self._last_status_text) and (self._frame_count % self.log_every_n_frames != 0):
            return

        msg = String()
        msg.data = text
        self.status_pub.publish(msg)
        self._last_status_text = text

    # ============================================================
    # Matching
    # ============================================================
    def _do_match(self, color_bgr, depth_u16) -> MatchInfo:
        if not self._have_templates:
            return MatchInfo(has_match=False)

        matches = self.detector.match([color_bgr, depth_u16], self.match_threshold)
        if matches and len(matches) > 0:
            best = matches[0]
            return MatchInfo(
                has_match=True,
                template_id=int(best.template_id),
                class_id=str(best.class_id),
                similarity=float(best.similarity),
                x=int(best.x),
                y=int(best.y),
            )
        return MatchInfo(has_match=False)

    # ============================================================
    # Main callback
    # ============================================================
    def synced_callback(self, color_msg: CompressedImage, depth_msg: CompressedImage, cinfo_msg: CameraInfo):
        self._frame_count += 1

        color = self._decode_compressed_image(color_msg)
        depth = self._decode_compressed_image(depth_msg)

        if color is None or depth is None:
            self.get_logger().warn("Failed to decode one of the compressed images.")
            return

        # Ensure ROI selection when recording begins
        if self.record_templates:
            self._ensure_roi_selected(color)

        # Decide if we run processing this frame
        run_this_frame = False
        if self.record_templates and self.record_mode == "manual":
            # Manual mode: process every frame so cv2.waitKey works
            run_this_frame = True
        else:
            # Auto mode / tracking: throttle using log_every_n_frames
            run_this_frame = (self._frame_count % self.log_every_n_frames == 0)

        if not run_this_frame:
            return

        h, w = depth.shape[:2]
        cy, cx = h // 2, w // 2

        # ============================================================
        # A) Template recording (AUTO or MANUAL)
        # ============================================================
        overlay_lines = []
        roi_box = (self.roi_x, self.roi_y, self.roi_w, self.roi_h) if (self.roi_w > 0 and self.roi_h > 0) else None

        if self.record_templates and (self.detector.numTemplates() < self.record_max_templates):
            overlay_lines.append(f"RECORDING templates ({self.record_mode}) {self.detector.numTemplates()}/{self.record_max_templates}")
            overlay_lines.append("Keys: c=capture, q=stop (manual)" if self.record_mode == "manual" else "Auto capture active")

            # Show a small window for manual capture / confirmation
            key = -1
            
        if self.debug_cv_window and self.record_mode == "manual":
            view = color.copy()

            # draw ROI box for the operator
            if roi_box is not None:
                x, y, rw, rh = roi_box
                cv2.rectangle(view, (x, y), (x + rw, y + rh), (255, 0, 0), 2)

            cv2.putText(
                view,
                "MANUAL: c=capture, r=reselect ROI, q=stop",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            cv2.imshow("LINEMOD Template Capture", view)
            key = cv2.waitKey(1) & 0xFF

            # --- NEW: allow ROI reselection during manual capture ---
            if key == ord('r'):
                self._roi_selected_this_run = False
                self._ensure_roi_selected(color)
                roi_box = (
                    (self.roi_x, self.roi_y, self.roi_w, self.roi_h)
                    if (self.roi_w > 0 and self.roi_h > 0)
                    else None
                )

            capture_now = False
            if self.record_mode == "auto":
                capture_now = (self._frame_count % self.record_every_n_frames == 0)
            else:
                # manual
                if key == ord('c'):
                    capture_now = True
                elif key == ord('q'):
                    # Stop recording mode for this run (requires relaunch or param change to re-enable)
                    self.record_templates = False
                    self.get_logger().info("Manual capture: stopping record_templates for this run (set record_templates:=true again to record).")
                    try:
                        cv2.destroyWindow("LINEMOD Template Capture")
                    except Exception:
                        pass

            if capture_now:
                mask = self._make_roi_mask(h, w)
                tid = self.detector.addTemplate([color, depth], self.class_id, mask)
                if isinstance(tid, tuple):
                    tid = tid[0]

                if tid == -1:
                    self.get_logger().warn("addTemplate failed (-1). ROI/mask may not contain enough features.")
                    self._publish_status("TEMPLATE_CAPTURE_FAILED")
                else:
                    self.get_logger().info(f"Recorded template_id={tid} ({self.detector.numTemplates()}/{self.record_max_templates})")
                    self._save_template_sample(color, depth, mask, int(tid))
                    self._have_templates = True
                    self._publish_status(f"TEMPLATE_CAPTURED tid={tid} total={self.detector.numTemplates()}")

        elif self.record_templates and (self.detector.numTemplates() >= self.record_max_templates):
            overlay_lines.append(f"RECORD DONE: {self.detector.numTemplates()}/{self.record_max_templates}")
            self._publish_status(f"TEMPLATES_READY total={self.detector.numTemplates()}")

        # ============================================================
        # B) Matching (tracking)
        # ============================================================
        match = self._do_match(color, depth)
        self._last_match = match

        if match.has_match:
            overlay_lines.append(f"match tid={match.template_id} sim={match.similarity:.1f} (x={match.x},y={match.y})")
            self._publish_status(f"MATCH tid={match.template_id} sim={match.similarity:.1f} x={match.x} y={match.y}")
            target_u, target_v = match.x, match.y
        else:
            overlay_lines.append("NO_MATCH" if self._have_templates else "NO_TEMPLATES")
            self._publish_status("NO_MATCH" if self._have_templates else "NO_TEMPLATES", force=True)
            target_u, target_v = cx, cy

        # Clamp target pixel
        target_u = max(0, min(w - 1, int(target_u)))
        target_v = max(0, min(h - 1, int(target_v)))

        # ============================================================
        # C) Compute 3D from depth at target pixel
        # ============================================================
        Z = self._depth_at_pixel_m(depth, target_u, target_v, self.depth_window)
        if Z is None:
            overlay_lines.append(f"DEPTH_INVALID at (u={target_u},v={target_v})")
            self.get_logger().warn(f"No valid depth at target pixel (u={target_u}, v={target_v}).")

            # Debug image always
            self._publish_debug_image(color_msg.header, color.copy(), overlay_lines, target_u, target_v, roi_box=roi_box)
            return

        fx = cinfo_msg.k[0]
        fy = cinfo_msg.k[4]
        cx0 = cinfo_msg.k[2]
        cy0 = cinfo_msg.k[5]

        X = (float(target_u) - cx0) * Z / fx
        Y = (float(target_v) - cy0) * Z / fy

        # ============================================================
        # D) Publish pose (with gating)
        # ============================================================
        should_publish_pose = self.publish_pose_when_no_match or match.has_match

        if should_publish_pose:
            pose = PoseStamped()
            pose.header = color_msg.header
            pose.header.frame_id = self.camera_frame
            pose.pose.position.x = float(X)
            pose.pose.position.y = float(Y)
            pose.pose.position.z = float(Z)

            # Orientation not estimated yet -> identity (we’ll add yaw later)
            pose.pose.orientation.x = 0.0
            pose.pose.orientation.y = 0.0
            pose.pose.orientation.z = 0.0
            pose.pose.orientation.w = 1.0

            self.pose_pub.publish(pose)

            tf_msg = TransformStamped()
            tf_msg.header = pose.header
            tf_msg.child_frame_id = self.object_frame
            tf_msg.transform.translation.x = float(X)
            tf_msg.transform.translation.y = float(Y)
            tf_msg.transform.translation.z = float(Z)
            tf_msg.transform.rotation = pose.pose.orientation
            self.tf_broadcaster.sendTransform(tf_msg)

        # ============================================================
        # E) Log + debug image
        # ============================================================
        stamp = color_msg.header.stamp
        self.get_logger().info(
            f"t={stamp.sec}.{stamp.nanosec:09d} | target(u={target_u},v={target_v}) | "
            f"XYZ=({X:.3f},{Y:.3f},{Z:.3f})m | publish_pose={should_publish_pose} | "
            f"{'match' if match.has_match else 'no_match'}"
        )

        self._publish_debug_image(color_msg.header, color.copy(), overlay_lines, target_u, target_v, roi_box=roi_box)


def main(args=None):
    rclpy.init(args=args)
    node = LinemodTrackerNode()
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
