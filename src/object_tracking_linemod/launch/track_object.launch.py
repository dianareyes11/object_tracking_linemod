from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    pkg_share = get_package_share_directory("object_tracking_linemod")

    camera_params_arg = DeclareLaunchArgument(
        "camera_params",
        default_value=os.path.join(pkg_share, "config", "camera_topics.yaml"),
        description="YAML with camera topics/frames/sync settings.",
    )

    tracker_params_arg = DeclareLaunchArgument(
        "tracker_params",
        default_value=os.path.join(pkg_share, "config", "tracker.yaml"),
        description="YAML with LINEMOD tracker parameters (template paths, thresholds).",
    )

    tracker_node = Node(
        package="object_tracking_linemod",
        executable="linemod_tracker_node",
        name="linemod_tracker_node",
        output="screen",
        parameters=[
            LaunchConfiguration("camera_params"),
            LaunchConfiguration("tracker_params"),
        ],
    )

    return LaunchDescription([
        camera_params_arg,
        tracker_params_arg,
        tracker_node,
    ])
