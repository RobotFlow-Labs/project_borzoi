"""ROS2 launch description for BORZOI."""

from __future__ import annotations

try:
    from launch import LaunchDescription  # type: ignore
    from launch_ros.actions import Node  # type: ignore
except ImportError:  # pragma: no cover
    LaunchDescription = None  # type: ignore
    Node = None  # type: ignore


def generate_launch_description():  # pragma: no cover - requires ros2
    if LaunchDescription is None:
        raise ImportError("ros2 launch packages are required to generate a description")
    return LaunchDescription(
        [
            Node(
                package="anima_borzoi",
                executable="borzoi_node",
                name="borzoi",
                output="screen",
                parameters=[{"backend": "auto"}],
            )
        ]
    )
