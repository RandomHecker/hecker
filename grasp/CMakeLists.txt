cmake_minimum_required(VERSION 3.0.2)
project(grasp)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  sensor_msgs
  geometry_msgs
  tf
  tm_msgs
)

catkin_python_setup()

catkin_package()

catkin_install_python(
  PROGRAMS
    scripts/preview_handeye_grasp.py
    scripts/run_auto_grasp.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
