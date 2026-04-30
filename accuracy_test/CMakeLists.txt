cmake_minimum_required(VERSION 3.0.2)
project(accuracy_test)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  sensor_msgs
  geometry_msgs
  tf
  tf2_ros
)

catkin_package()

catkin_install_python(
  PROGRAMS
    scripts/calibrate_intrinsics.py
    scripts/capture_charuco.py
    scripts/handeye_collect_fk.py
    scripts/handeye_collect.py
    scripts/solve_handeye.py
    scripts/solve_handeye_fk.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
