cmake_minimum_required(VERSION 3.0.2)
project(franka)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  geometry_msgs
  sensor_msgs
  franka_msgs
  tf2_ros
)

catkin_python_setup()

catkin_package(
  CATKIN_DEPENDS
    rospy
    std_msgs
    geometry_msgs
    sensor_msgs
    franka_msgs
    tf2_ros
)

catkin_install_python(PROGRAMS
  scripts/online_filter.py
  scripts/rosbag_to_npz.py
  scripts/run_e1_trials.py
  scripts/run_e2_perturbation.py
  scripts/run_e3_wipe.py
  scripts/ee_trajectory_visualizer.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
