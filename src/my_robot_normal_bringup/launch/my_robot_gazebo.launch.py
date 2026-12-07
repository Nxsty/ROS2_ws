import os
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable, DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch_ros.parameter_descriptions import ParameterValue

def generate_launch_description():
    # Launch configuration
    headless_arg = DeclareLaunchArgument(
        'headless',
        default_value='False',
        description='Run Gazebo in server-only (headless) mode'
    )
    headless = LaunchConfiguration('headless')

    use_rviz_arg = DeclareLaunchArgument(
        'use_rviz',
        default_value='false',
        description='Whether to launch RViz2 window'
    )
    use_rviz = LaunchConfiguration('use_rviz')

    use_vio_arg = DeclareLaunchArgument(
        'use_vio',
        default_value='true',
        description='Whether to use EKF Visual-Inertial Odometry to filter IMU and encoders'
    )
    use_vio = LaunchConfiguration('use_vio')

    enable_vision_arg = DeclareLaunchArgument(
        'enable_vision',
        default_value='true',
        description='Enable monocular camera optical flow in EKF (set to false to use IMU + Wheel Encoders only)'
    )
    enable_vision = LaunchConfiguration('enable_vision')

    enable_wheel_odom_arg = DeclareLaunchArgument(
        'enable_wheel_odom',
        default_value='true',
        description='Enable wheel encoders in EKF (set to false for VIO + IMU only ablation)'
    )
    enable_wheel_odom = LaunchConfiguration('enable_wheel_odom')

    enable_imu_arg = DeclareLaunchArgument(
        'enable_imu',
        default_value='true',
        description='Enable IMU gyro and yaw in EKF (set to false for Wheel + VIO only ablation)'
    )
    enable_imu = LaunchConfiguration('enable_imu')


    motor_tau_arg = DeclareLaunchArgument(
        'motor_tau',
        default_value='0.08',
        description='Design time constant tau [s] of the simulated wheel motors (Gazebo PI gains)'
    )
    motor_tau = LaunchConfiguration('motor_tau')

    ekf_tau_x_arg = DeclareLaunchArgument(
        'ekf_tau_x',
        default_value='0.044',
        description='EKF command model time constant tau_x [s] (identified in Gazebo)'
    )
    ekf_tau_x = LaunchConfiguration('ekf_tau_x')

    ekf_tau_y_arg = DeclareLaunchArgument(
        'ekf_tau_y',
        default_value='0.090',
        description='EKF command model time constant tau_y [s] (identified in Gazebo)'
    )
    ekf_tau_y = LaunchConfiguration('ekf_tau_y')

    ekf_tau_w_arg = DeclareLaunchArgument(
        'ekf_tau_w',
        default_value='0.085',
        description='EKF command model time constant tau_w [s] (identified in Gazebo)'
    )
    ekf_tau_w = LaunchConfiguration('ekf_tau_w')

    enable_zupt_arg = DeclareLaunchArgument(
        'enable_zupt',
        default_value='true',
        description='Enable zero-velocity update (ZUPT) in the EKF when the robot is stationary'
    )
    enable_zupt = LaunchConfiguration('enable_zupt')

    q_v_lin_arg = DeclareLaunchArgument(
        'q_v_lin',
        default_value='0.035',
        description='EKF process noise Q for vx and vy'
    )
    q_v_lin = LaunchConfiguration('q_v_lin')

    q_v_ang_arg = DeclareLaunchArgument(
        'q_v_ang',
        default_value='0.02',
        description='EKF process noise Q for omega'
    )
    q_v_ang = LaunchConfiguration('q_v_ang')

    q_v_lin_slip_arg = DeclareLaunchArgument(
        'q_v_lin_slip',
        default_value='2.5',
        description='EKF process noise Q for vx and vy while wheel slip is detected'
    )
    q_v_lin_slip = LaunchConfiguration('q_v_lin_slip')

    q_v_ang_slip_arg = DeclareLaunchArgument(
        'q_v_ang_slip',
        default_value='1.8',
        description='EKF process noise Q for omega while wheel slip is detected'
    )
    q_v_ang_slip = LaunchConfiguration('q_v_ang_slip')

    tuning_gui_arg = DeclareLaunchArgument('tuning_gui', default_value='true', description='Open the live tuning menu (knobs and switches)')

    slip_threshold_arg = DeclareLaunchArgument('slip_threshold', default_value='0.15', description='Wheel slip detection threshold [m/s]')
    slip_threshold = LaunchConfiguration('slip_threshold')
    image_noise_std_arg = DeclareLaunchArgument('image_noise_std', default_value='0.0', description='Gaussian image noise std (gray levels) for camera degradation tests')
    image_noise_std = LaunchConfiguration('image_noise_std')
    image_drop_prob_arg = DeclareLaunchArgument('image_drop_prob', default_value='0.0', description='Probability of dropping a camera frame')
    image_drop_prob = LaunchConfiguration('image_drop_prob')
    blackout_start_arg = DeclareLaunchArgument('blackout_start', default_value='-1.0', description='Camera blackout start [s after first command], -1 disables')
    blackout_start = LaunchConfiguration('blackout_start')
    vio_delay_comp_arg = DeclareLaunchArgument('vio_delay_comp', default_value='false', description='Compensate VIO measurement delay (rotation and acceleration)')
    vio_delay_comp = LaunchConfiguration('vio_delay_comp')
    vio_scale_arg = DeclareLaunchArgument('vio_scale', default_value='1.0', description='Calibrated scale factor applied to VIO velocities')
    vio_scale = LaunchConfiguration('vio_scale')
    vio_camera_height_arg = DeclareLaunchArgument('vio_camera_height', default_value='0.35', description='Camera height assumed by the VIO [m]')
    vio_camera_height = LaunchConfiguration('vio_camera_height')
    use_imu_yaw_arg = DeclareLaunchArgument('use_imu_yaw', default_value='true', description='Use IMU absolute yaw in the EKF')
    use_imu_yaw = LaunchConfiguration('use_imu_yaw')
    gyro_bias_arg = DeclareLaunchArgument('gyro_bias', default_value='0.0', description='Constant gyro z bias added in the EKF input [rad/s]')
    gyro_bias = LaunchConfiguration('gyro_bias')
    gyro_noise_std_arg = DeclareLaunchArgument('gyro_noise_std', default_value='0.0', description='Extra gyro z white noise std [rad/s]')
    gyro_noise_std = LaunchConfiguration('gyro_noise_std')
    wheel_scale_x_arg = DeclareLaunchArgument('wheel_scale_x', default_value='1.0', description='Scale factor on wheel vx measurement')
    wheel_scale_x = LaunchConfiguration('wheel_scale_x')
    wheel_scale_y_arg = DeclareLaunchArgument('wheel_scale_y', default_value='1.0', description='Scale factor on wheel vy measurement')
    wheel_scale_y = LaunchConfiguration('wheel_scale_y')
    wheel_scale_w_arg = DeclareLaunchArgument('wheel_scale_w', default_value='1.0', description='Scale factor on wheel wz measurement')
    wheel_scale_w = LaunchConfiguration('wheel_scale_w')
    roller_ripple_arg = DeclareLaunchArgument('roller_ripple', default_value='0.0', description='Relative effective wheel radius ripple from roller contact (e.g. 0.025)')
    roller_ripple = LaunchConfiguration('roller_ripple')
    roller_count_arg = DeclareLaunchArgument('roller_count', default_value='7', description='Number of rollers per Mecanum wheel')
    roller_count = LaunchConfiguration('roller_count')
    wheel_var_v_arg = DeclareLaunchArgument('wheel_var_v', default_value='0.0001', description='EKF wheel vx/vy measurement variance')
    wheel_var_v = LaunchConfiguration('wheel_var_v')
    wheel_var_omega_arg = DeclareLaunchArgument('wheel_var_omega', default_value='0.0001', description='EKF wheel wz measurement variance')
    wheel_var_omega = LaunchConfiguration('wheel_var_omega')
    vio_var_vx_arg = DeclareLaunchArgument('vio_var_vx', default_value='0.0009', description='EKF VIO vx base variance')
    vio_var_vx = LaunchConfiguration('vio_var_vx')
    vio_var_vy_arg = DeclareLaunchArgument('vio_var_vy', default_value='0.0005', description='EKF VIO vy base variance')
    vio_var_vy = LaunchConfiguration('vio_var_vy')

    wheel_friction_arg = DeclareLaunchArgument(
        'wheel_friction',
        default_value='1.2',
        description='Mecanum wheel tangential friction (1.2 for normal, 0.15 for low-friction surface slip)'
    )
    wheel_friction = LaunchConfiguration('wheel_friction')

    wheel_friction_lat_arg = DeclareLaunchArgument(
        'wheel_friction_lat',
        default_value='0.15',
        description='Mecanum wheel lateral roller friction (0.15 for normal, 0.05 for low-friction slip)'
    )
    wheel_friction_lat = LaunchConfiguration('wheel_friction_lat')

    world_arg = DeclareLaunchArgument(
        'world',
        default_value='warehouse_world.sdf',
        description='World file name under worlds/'
    )
    world = LaunchConfiguration('world')

    # Get the package share directories
    my_robot_description_pkg = FindPackageShare(package='my_robot_normal_description').find('my_robot_normal_description')
    my_robot_bringup_pkg = FindPackageShare(package='my_robot_normal_bringup').find('my_robot_normal_bringup')
    ros_gz_sim_pkg = FindPackageShare(package='ros_gz_sim').find('ros_gz_sim')

    # Add the parent directory of the packages to GZ_SIM_RESOURCE_PATH
    # This allows Gazebo to find models using model://package_name/
    set_gz_resource_path = SetEnvironmentVariable(
        name='GZ_SIM_RESOURCE_PATH',
        value=[os.path.dirname(my_robot_bringup_pkg)]
    )

    # File paths
    urdf_path = os.path.join(my_robot_description_pkg, 'urdf/my_robot.urdf.xacro')
    gazebo_config_path = os.path.join(my_robot_bringup_pkg, 'config/mecanum_gazebo_bridge.yaml')
    rviz_config_path = os.path.join(my_robot_description_pkg, 'rviz/urdf_config.rviz')
    world_path = PathJoinSubstitution([my_robot_bringup_pkg, 'worlds', world])

    # Robot state publisher
    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{
            'robot_description': ParameterValue(
                Command(['xacro ', urdf_path, ' wheel_friction:=', wheel_friction, ' wheel_friction_lat:=', wheel_friction_lat, ' motor_tau:=', motor_tau]),
                value_type=str
            ),
            'use_sim_time': True
        }]
    )

    # Gazebo GUI configuration with camera pose & zoom
    default_gui_config = os.path.join(my_robot_bringup_pkg, 'config/gazebo_gui.config')
    gui_config_arg = DeclareLaunchArgument(
        'gui_config',
        default_value=default_gui_config,
        description='Path to Gazebo GUI config file specifying camera pose and widgets'
    )
    gui_config = LaunchConfiguration('gui_config')

    # Gazebo - Pass '--gui-config' if GUI is enabled, or '-s' if headless is true
    gz_args = PythonExpression([
        "'", world_path, " -r --gui-config ' + '", gui_config, "'", 
        " if '", headless, "' == 'False' else ",
        "'", world_path, " -r -s'"
    ])

    gazebo_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(ros_gz_sim_pkg, 'launch', 'gz_sim.launch.py')),
        launch_arguments={'gz_args': gz_args}.items()
    )

    # Spawn coordinates
    spawn_x_arg = DeclareLaunchArgument('spawn_x', default_value='0.0', description='Robot spawn X')
    spawn_y_arg = DeclareLaunchArgument('spawn_y', default_value='0.0', description='Robot spawn Y')
    spawn_z_arg = DeclareLaunchArgument('spawn_z', default_value='0.1', description='Robot spawn Z')
    spawn_yaw_arg = DeclareLaunchArgument('spawn_yaw', default_value='0.0', description='Robot spawn Yaw')

    spawn_x = LaunchConfiguration('spawn_x')
    spawn_y = LaunchConfiguration('spawn_y')
    spawn_z = LaunchConfiguration('spawn_z')
    spawn_yaw = LaunchConfiguration('spawn_yaw')

    # Spawn robot
    spawn_robot_node = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-topic', 'robot_description',
            '-name', 'my_robot',
            '-x', spawn_x,
            '-y', spawn_y,
            '-z', spawn_z,
            '-Y', spawn_yaw
        ],
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    # Gazebo Bridge
    gazebo_bridge_node = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        parameters=[{
            'config_file': gazebo_config_path,
            'use_sim_time': True
        }],
        output='screen'
    )

    # RViz (Disabled by default to maximize CPU/GPU efficiency unless use_rviz:=true)
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', rviz_config_path],
        output='screen',
        condition=IfCondition(use_rviz),
        parameters=[{'use_sim_time': True}]
    )

    # Mecanum Drive Controller (Standard Encoder Mode - active when use_vio:=false)
    mecanum_drive_controller_node = Node(
        package='my_robot_custom_controller',
        executable='mecanum_drive_controller.py',
        output='screen',
        condition=UnlessCondition(use_vio),
        parameters=[{
            'wheel_radius': 0.1,
            'wheel_separation_x': 0.272,
            'wheel_separation_y': 0.225,
            'left_front_wheel_joint': 'base_left_front_wheel_joint',
            'right_front_wheel_joint': 'base_right_front_wheel_joint',
            'left_back_wheel_joint': 'base_left_back_wheel_joint',
            'right_back_wheel_joint': 'base_right_back_wheel_joint',
            'left_front_wheel_topic': '/base_left_front_wheel_joint/cmd_vel',
            'right_front_wheel_topic': '/base_right_front_wheel_joint/cmd_vel',
            'left_back_wheel_topic': '/base_left_back_wheel_joint/cmd_vel',
            'right_back_wheel_topic': '/base_right_back_wheel_joint/cmd_vel',
            'base_frame': 'base_footprint',
            'odom_frame': 'odom',
            'cmd_vel_timeout': 1.0,
            'wheel_scale_x': ParameterValue(wheel_scale_x, value_type=float),
            'wheel_scale_y': ParameterValue(wheel_scale_y, value_type=float),
            'wheel_scale_w': ParameterValue(wheel_scale_w, value_type=float),
            'roller_ripple': ParameterValue(roller_ripple, value_type=float),
            'roller_count': ParameterValue(roller_count, value_type=int),
            'publish_odom': True,
            'publish_tf': True,
            'use_sim_time': True
        }]
    )

    # Mecanum Drive Controller (VIO Actuator-only Mode - active when use_vio:=true)
    mecanum_drive_controller_vio_mode_node = Node(
        package='my_robot_custom_controller',
        executable='mecanum_drive_controller.py',
        output='screen',
        condition=IfCondition(use_vio),
        parameters=[{
            'wheel_radius': 0.1,
            'wheel_separation_x': 0.272,
            'wheel_separation_y': 0.225,
            'left_front_wheel_joint': 'base_left_front_wheel_joint',
            'right_front_wheel_joint': 'base_right_front_wheel_joint',
            'left_back_wheel_joint': 'base_left_back_wheel_joint',
            'right_back_wheel_joint': 'base_right_back_wheel_joint',
            'left_front_wheel_topic': '/base_left_front_wheel_joint/cmd_vel',
            'right_front_wheel_topic': '/base_right_front_wheel_joint/cmd_vel',
            'left_back_wheel_topic': '/base_left_back_wheel_joint/cmd_vel',
            'right_back_wheel_topic': '/base_right_back_wheel_joint/cmd_vel',
            'base_frame': 'base_footprint',
            'odom_frame': 'odom',
            'cmd_vel_timeout': 1.0,
            'wheel_scale_x': ParameterValue(wheel_scale_x, value_type=float),
            'wheel_scale_y': ParameterValue(wheel_scale_y, value_type=float),
            'wheel_scale_w': ParameterValue(wheel_scale_w, value_type=float),
            'roller_ripple': ParameterValue(roller_ripple, value_type=float),
            'roller_count': ParameterValue(roller_count, value_type=int),
            'publish_odom': False,
            'publish_tf': False,
            'use_sim_time': True
        }]
    )

    # VIO Odometry Node (Active when use_vio:=true)
    vio_odometry_node = Node(
        package='my_robot_custom_controller',
        executable='vio_odometry.py',
        output='screen',
        condition=IfCondition(use_vio),
        parameters=[{
            'odom_frame': 'odom',
            'base_frame': 'base_footprint',
            'camera_x': 0.36,
            'camera_y': 0.0,
            'camera_height': ParameterValue(vio_camera_height, value_type=float),
            'camera_pitch': 0.7854,
            'max_ground_range': 1.8,
            'wheel_var_v': ParameterValue(wheel_var_v, value_type=float),
            'wheel_var_omega': ParameterValue(wheel_var_omega, value_type=float),
            'wheel_var_omega_slip': 0.8,
            'slip_threshold': ParameterValue(slip_threshold, value_type=float),
            'image_noise_std': ParameterValue(image_noise_std, value_type=float),
            'image_drop_prob': ParameterValue(image_drop_prob, value_type=float),
            'blackout_start': ParameterValue(blackout_start, value_type=float),
            'use_imu_yaw': ParameterValue(use_imu_yaw, value_type=bool),
            'vio_delay_comp': ParameterValue(vio_delay_comp, value_type=bool),
            'vio_scale': ParameterValue(vio_scale, value_type=float),
            'gyro_bias': ParameterValue(gyro_bias, value_type=float),
            'gyro_noise_std': ParameterValue(gyro_noise_std, value_type=float),
            'vio_var_vx': ParameterValue(vio_var_vx, value_type=float),
            'vio_var_vy': ParameterValue(vio_var_vy, value_type=float),
            'publish_tf': True,
            'enable_vision': enable_vision,
            'enable_wheel_odom': enable_wheel_odom,
            'enable_imu': enable_imu,
            'motor_tau_x': ParameterValue(ekf_tau_x, value_type=float),
            'motor_tau_y': ParameterValue(ekf_tau_y, value_type=float),
            'motor_tau_w': ParameterValue(ekf_tau_w, value_type=float),
            'enable_zupt': ParameterValue(enable_zupt, value_type=bool),
            'q_v_lin': ParameterValue(q_v_lin, value_type=float),
            'q_v_ang': ParameterValue(q_v_ang, value_type=float),
            'q_v_lin_slip': ParameterValue(q_v_lin_slip, value_type=float),
            'q_v_ang_slip': ParameterValue(q_v_ang_slip, value_type=float),
            'publish_raw_vio': True,
            'publish_debug_image': False,
            'use_sim_time': True
        }]
    )

    tuning_gui_node = Node(
        package='my_robot_custom_controller',
        executable='tuning_gui.py',
        output='screen',
        condition=IfCondition(LaunchConfiguration('tuning_gui'))
    )

    return LaunchDescription([
        tuning_gui_arg,
        slip_threshold_arg,
        image_noise_std_arg,
        image_drop_prob_arg,
        blackout_start_arg,
        vio_delay_comp_arg,
        vio_scale_arg,
        vio_camera_height_arg,
        use_imu_yaw_arg,
        gyro_bias_arg,
        gyro_noise_std_arg,
        wheel_scale_x_arg,
        wheel_scale_y_arg,
        wheel_scale_w_arg,
        roller_ripple_arg,
        roller_count_arg,
        wheel_var_v_arg,
        wheel_var_omega_arg,
        vio_var_vx_arg,
        vio_var_vy_arg,
        headless_arg,
        gui_config_arg,
        use_rviz_arg,
        use_vio_arg,
        enable_vision_arg,
        enable_wheel_odom_arg,
        enable_imu_arg,
        motor_tau_arg,
        ekf_tau_x_arg,
        ekf_tau_y_arg,
        ekf_tau_w_arg,
        enable_zupt_arg,
        q_v_lin_arg,
        q_v_ang_arg,
        q_v_lin_slip_arg,
        q_v_ang_slip_arg,
        wheel_friction_arg,
        wheel_friction_lat_arg,
        world_arg,
        spawn_x_arg,
        spawn_y_arg,
        spawn_z_arg,
        spawn_yaw_arg,
        set_gz_resource_path,
        robot_state_publisher_node,
        gazebo_sim,
        spawn_robot_node,
        gazebo_bridge_node,
        rviz_node,
        mecanum_drive_controller_node,
        mecanum_drive_controller_vio_mode_node,
        vio_odometry_node,
        tuning_gui_node
    ])