# object_tracking_linemod (ROS 2 Jazzy)

Template-based 3D object tracking using OpenCV LINEMOD with RGB-D data.
Designed for a wrist-mounted camera and real-time robot interaction (e.g., Franka Panda).

---

## Features
- RGB-D template-based object tracking (no CAD model required)
- OpenCV LINEMOD detector (opencv_contrib)
- ROI-based template recording
- Manual and automatic template capture modes
- Continuous pose publishing (`PoseStamped`) and TF broadcasting
- Debug image output for visualization
- Status topic for monitoring tracker state
- Designed for later integration with MoveIt Servo (object following)

---

## Requirements
- ROS 2 Jazzy
- OpenCV with opencv_contrib (LINEMOD available)
- message_filters
- tf2_ros
- sensor_msgs, geometry_msgs, std_msgs

---

## Package Structure

```
ws_object_tracking/
├── src/
│   └── object_tracking_linemod/
│       ├── object_tracking_linemod/
│       │   └── linemod_tracker_node.py
│       ├── config/
│       │   ├── camera_topics.yaml
│       │   └── tracker.yaml
│       ├── launch/
│       │   └── track_object.launch.py
│       ├── assets/
│       │   └── templates/        # recorded templates (not committed)
│       ├── package.xml
│       └── setup.py
└── README.md
```

---

## Building

```bash
cd ~/ws_object_tracking
colcon build --symlink-install
source install/setup.bash
```

---

## Running with a Bag File

Play a bag file containing RGB-D data (use_sim_time enabled):

```bash
ros2 bag play <path_to_bag> --loop --clock
```

Launch the tracker:

```bash
ros2 launch object_tracking_linemod track_object.launch.py \
  camera_params:=config/camera_topics.yaml \
  tracker_params:=config/tracker.yaml
```

---

## Template Recording (Manual Mode – Recommended)

Edit `tracker.yaml`:

```yaml
record_templates: true
record_mode: "manual"
interactive_roi: true
debug_cv_window: true
```

Workflow:
1. Launch the node.
2. An OpenCV window opens – draw a rectangle around the object (ROI) and press **ENTER**.
3. Press **`c`** to capture a template (repeat ~15–25 times while rotating the object or camera).
4. Press **`q`** to stop recording mode.
5. Set `record_templates: false` and relaunch to start tracking.

Recorded templates are saved to:
```
assets/templates/
```

---

## Tracking Mode

With templates recorded:

- The node continuously matches templates using LINEMOD.
- Publishes the object pose:
  - Topic: `/tracked_object/pose`
  - Frame: `camera_color_optical_frame`
- Broadcasts TF:
  - `camera_frame → tracked_object`

---

## Debug & Monitoring Topics

- Debug image:
  ```
  /object_tracking/debug_image/compressed
  ```
- Tracker status:
  ```
  /object_tracking/status
  ```
  Example messages:
  - `NO_TEMPLATES`
  - `NO_MATCH`
  - `MATCH tid=3 sim=92.4 x=640 y=360`

---

## Notes
- Best results are obtained with:
  - A single object on a clear table
  - Good lighting
  - Stable camera motion during template recording
- Orientation estimation is currently limited; yaw alignment is planned for future work.
- Servo-based object following is intended as a next step.

---

## Author
Diana Reyes
