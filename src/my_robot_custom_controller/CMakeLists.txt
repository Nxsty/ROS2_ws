cmake_minimum_required(VERSION 3.8)
project(my_robot_custom_controller)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(tf2_ros REQUIRED)

install(DIRECTORY
  launch
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/mecanum_drive_controller.py
  scripts/vio_odometry.py
  scripts/tuning_gui.py
  scripts/viz_relay.py
  scripts/mpc_controller.py
  scripts/trajectory_generator.py
  scripts/evaluate_trajectory_metrics.py
  scripts/live_trajectory_plotter.py
  scripts/calibrate_sensor_covariances.py
  scripts/mecanum_teleop_keyboard.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
