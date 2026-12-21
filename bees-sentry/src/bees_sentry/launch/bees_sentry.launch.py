import math
import os
import tempfile

from bees_sentry import world
from bees_sentry.sentry_core import target_at, decoy_at

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

ACTIVE = 8
CORNERS = [(-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0)]
ROBOTS = ACTIVE + len(CORNERS)
K_GAP = 2.5
RADIUS = 1.9

DUTY_COLOUR, SPARE_COLOUR = "Gazebo/Orange", "Gazebo/Black"
SENTRY_BODY = CONTACT_BODY = "0.30 0.22 0.10"

FIRST_SPAWN, SPAWN_GAP = 4.0, 0.8

URDF = """<?xml version="1.0"?>
<robot name="{name}">
  <link name="base_link">
    <inertial>
      <mass value="2.0"/>
      <inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.03"/>
    </inertial>
    <visual>
      <geometry><box size="{body}"/></geometry>
      <material name="body"><color rgba="0.2 0.6 0.9 1"/></material>
    </visual>
    <collision><geometry><box size="{body}"/></geometry></collision>
  </link>

  <link name="left_wheel">
    <inertial><mass value="0.2"/>
      <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/>
    </inertial>
    <visual><origin rpy="1.5708 0 0"/>
      <geometry><cylinder radius="0.05" length="0.04"/></geometry></visual>
    <collision><origin rpy="1.5708 0 0"/>
      <geometry><cylinder radius="0.05" length="0.04"/></geometry></collision>
  </link>
  <joint name="left_wheel_joint" type="continuous">
    <parent link="base_link"/><child link="left_wheel"/>
    <origin xyz="0 0.13 -0.02"/><axis xyz="0 1 0"/>
  </joint>

  <link name="right_wheel">
    <inertial><mass value="0.2"/>
      <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/>
    </inertial>
    <visual><origin rpy="1.5708 0 0"/>
      <geometry><cylinder radius="0.05" length="0.04"/></geometry></visual>
    <collision><origin rpy="1.5708 0 0"/>
      <geometry><cylinder radius="0.05" length="0.04"/></geometry></collision>
  </link>
  <joint name="right_wheel_joint" type="continuous">
    <parent link="base_link"/><child link="right_wheel"/>
    <origin xyz="0 -0.13 -0.02"/><axis xyz="0 1 0"/>
  </joint>

  <link name="caster">
    <inertial><mass value="0.05"/>
      <inertia ixx="0.0001" ixy="0" ixz="0" iyy="0.0001" iyz="0" izz="0.0001"/>
    </inertial>
    <visual><geometry><sphere radius="0.03"/></geometry></visual>
    <collision><geometry><sphere radius="0.03"/></geometry></collision>
  </link>
  <joint name="caster_joint" type="fixed">
    <parent link="base_link"/><child link="caster"/>
    <origin xyz="-0.11 0 -0.04"/>
  </joint>
  <gazebo reference="caster">
    <mu1>0.0</mu1><mu2>0.0</mu2>
  </gazebo>

  <!-- Gazebo does not read the URDF materials above, so colour it here too -->
  <gazebo reference="base_link"><material>{colour}</material></gazebo>
  <gazebo reference="left_wheel"><material>Gazebo/FlatBlack</material></gazebo>
  <gazebo reference="right_wheel"><material>Gazebo/FlatBlack</material></gazebo>

  <gazebo>
    <plugin name="diff_drive" filename="libgazebo_ros_diff_drive.so">
      <ros><namespace>/{ns}</namespace></ros>
      <left_joint>left_wheel_joint</left_joint>
      <right_joint>right_wheel_joint</right_joint>
      <wheel_separation>0.26</wheel_separation>
      <wheel_diameter>0.10</wheel_diameter>
      <max_wheel_torque>10.0</max_wheel_torque>
      <max_wheel_acceleration>20.0</max_wheel_acceleration>
      <publish_odom>true</publish_odom>
      <publish_odom_tf>true</publish_odom_tf>
      <publish_wheel_tf>false</publish_wheel_tf>
      <odometry_frame>{ns}/odom</odometry_frame>
      <robot_base_frame>{ns}/base_link</robot_base_frame>
    </plugin>
  </gazebo>
</robot>
"""


def generate_launch_description():
    QUALITY = [0.9, 0.2]
    CONTACTS = [("target", "Gazebo/Red", *target_at(0.0)),
                ("decoy", "Gazebo/Blue", *decoy_at(0.0))]
    sx = [-2.8 + 5.6 * i / (ACTIVE - 1) for i in range(ACTIVE)] + \
         [c[0] for c in CORNERS]
    sy = [-5.6] * ACTIVE + [c[1] for c in CORNERS]

    tmp = tempfile.mkdtemp(prefix="bees_sentry_")
    world_file = world.build(RADIUS, os.path.join(tmp, "bees_sentry.world"))

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory("gazebo_ros"), "launch", "gazebo.launch.py")),
        launch_arguments={"world": world_file, "verbose": "false"}.items())

    spawns = []
    for i in range(ROBOTS):
        path = os.path.join(tmp, f"sentry{i}.urdf")
        with open(path, "w") as f:
            f.write(URDF.format(name=f"sentry{i}", ns=f"robot{i}",
                                colour=DUTY_COLOUR if i < ACTIVE
                                else SPARE_COLOUR, body=SENTRY_BODY))
        spawns.append(TimerAction(
            period=FIRST_SPAWN + SPAWN_GAP * len(spawns),
            actions=[Node(
                package="gazebo_ros", executable="spawn_entity.py",
                arguments=["-entity", f"sentry{i}", "-file", path,
                           "-x", f"{sx[i]:.3f}", "-y", f"{sy[i]:.3f}",
                           "-z", "0.1", "-Y", f"{math.pi / 2:.3f}"],
                output="screen")]))

    for name, colour, cx, cy in CONTACTS:
        cpath = os.path.join(tmp, f"{name}.urdf")
        with open(cpath, "w") as f:
            f.write(URDF.format(name=name, ns=name, colour=colour,
                                body=CONTACT_BODY))
        spawns.append(TimerAction(
            period=FIRST_SPAWN + SPAWN_GAP * len(spawns),
            actions=[Node(
                package="gazebo_ros", executable="spawn_entity.py",
                arguments=["-entity", name, "-file", cpath,
                           "-x", f"{cx:.3f}", "-y", f"{cy:.3f}", "-z", "0.1",
                           "-Y", "0.0"],
                output="screen")]))

    controller = Node(
        package="bees_sentry", executable="sentry_node", output="screen",
        parameters=[{"use_sim_time": True,
                     "robots": ROBOTS, "radius": RADIUS,
                     "k_gap": ParameterValue(
                         LaunchConfiguration("k_gap"),
                         value_type=float),
                     "events": ["65,lose,clear", "78,back,near",
                                "95,lose,clear", "98,lose,clear",
                                "112,back,near", "128,back,near"],
                     "active": ACTIVE, "quality": QUALITY}])

    start = FIRST_SPAWN + SPAWN_GAP * len(spawns) + 3.0
    return LaunchDescription(
        [DeclareLaunchArgument("robots", default_value=str(ROBOTS)),
         DeclareLaunchArgument("k_gap", default_value=str(K_GAP)),
         gazebo]
        + spawns
        + [TimerAction(period=start, actions=[controller])])
