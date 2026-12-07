from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch.conditions import IfCondition
from launch_ros.actions import Node

def generate_launch_description():
    # Launch Arguments
    controller_type_arg = DeclareLaunchArgument(
        'controller_type',
        default_value='mpc',
        description='Controller type to use: "mpc" (Model Predictive Control) or "pose" (Legacy PID)'
    )
    controller_type = LaunchConfiguration('controller_type')

    trajectory_mode_arg = DeclareLaunchArgument(
        'mode',
        default_value='spline',
        description='Trajectory mission mode: "spline" (warehouse loop), "figure8" (lemniscata C^2 loop), "slalom" (high-dynamic S-curves), "spline_stations", "stations", "square", or "circle"'
    )
    trajectory_mode = LaunchConfiguration('mode')

    heading_mode_arg = DeclareLaunchArgument(
        'heading_mode',
        default_value='face_travel',
        description='Heading mode: "face_travel", "fixed" (0 yaw strafe), or "face_stations"'
    )
    heading_mode = LaunchConfiguration('heading_mode')

    side_length_arg = DeclareLaunchArgument(
        'side_length',
        default_value='4.5',
        description='Side length in meters for holonomic square mode'
    )
    side_length = LaunchConfiguration('side_length')

    circle_radius_arg = DeclareLaunchArgument(
        'circle_radius',
        default_value='3.5',
        description='Radius in meters for holonomic circle mode'
    )
    circle_radius = LaunchConfiguration('circle_radius')

    max_vel_arg = DeclareLaunchArgument(
        'max_velocity',
        default_value='0.6',
        description='Maximum trajectory cruising velocity (m/s)'
    )
    max_vel = LaunchConfiguration('max_velocity')

    max_accel_arg = DeclareLaunchArgument(
        'max_acceleration',
        default_value='0.5',
        description='Maximum trajectory acceleration (m/s^2)'
    )
    max_accel = LaunchConfiguration('max_acceleration')

    max_lat_accel_arg = DeclareLaunchArgument(
        'max_lateral_accel',
        default_value='0.4',
        description='Maximum lateral centripetal acceleration on curves (m/s^2)'
    )
    max_lat_accel = LaunchConfiguration('max_lateral_accel')

    max_ang_vel_arg = DeclareLaunchArgument(
        'max_angular_vel',
        default_value='1.2',
        description='Maximum angular velocity (rad/s)'
    )
    max_ang_vel = LaunchConfiguration('max_angular_vel')

    max_ang_accel_arg = DeclareLaunchArgument(
        'max_angular_accel',
        default_value='1.5',
        description='Maximum angular acceleration (rad/s^2)'
    )
    max_ang_accel = LaunchConfiguration('max_angular_accel')

    mpc_max_linear_vel_arg = DeclareLaunchArgument(
        'mpc_max_linear_vel',
        default_value='1.0',
        description='MPC max linear velocity constraint (m/s)'
    )
    mpc_max_linear_vel = LaunchConfiguration('mpc_max_linear_vel')

    mpc_max_lateral_vel_arg = DeclareLaunchArgument(
        'mpc_max_lateral_vel',
        default_value='0.8',
        description='MPC max lateral velocity constraint (m/s)'
    )
    mpc_max_lateral_vel = LaunchConfiguration('mpc_max_lateral_vel')

    mpc_max_linear_accel_arg = DeclareLaunchArgument(
        'mpc_max_linear_accel',
        default_value='0.8',
        description='MPC max linear acceleration constraint (m/s^2)'
    )
    mpc_max_linear_accel = LaunchConfiguration('mpc_max_linear_accel')

    mpc_max_wheel_speed_arg = DeclareLaunchArgument(
        'mpc_max_wheel_speed',
        default_value='25.0',
        description='MPC max individual wheel speed constraint (rad/s)'
    )
    mpc_max_wheel_speed = LaunchConfiguration('mpc_max_wheel_speed')

    dwell_time_arg = DeclareLaunchArgument(
        'dwell_time',
        default_value='2.0',
        description='Dwell time at each warehouse station (seconds)'
    )
    dwell_time = LaunchConfiguration('dwell_time')

    eval_arg = DeclareLaunchArgument(
        'eval',
        default_value='false',
        description='Whether to run automated ATE/RMSE quantitative trajectory evaluator'
    )
    use_eval = LaunchConfiguration('eval')

    scenario_name_arg = DeclareLaunchArgument(
        'scenario_name',
        default_value='nominal',
        description='Scenario name tag for the evaluation report (e.g. nominal, slip_low_friction, vision_degraded)'
    )
    scenario_name = LaunchConfiguration('scenario_name')

    friction_arg = DeclareLaunchArgument(
        'friction',
        default_value='auto',
        description='Surface friction condition tag: auto, nominal, or slip (mu=0.035)'
    )
    surface_friction = LaunchConfiguration('friction')

    # Condition checks
    use_mpc = PythonExpression(["'", controller_type, "' == 'mpc'"])
    use_pose = PythonExpression(["'", controller_type, "' == 'pose'"])

    # -------------------------------------------------------------
    # 1. Advanced Model Predictive Controller (MPC) Stack
    # -------------------------------------------------------------
    mpc_controller_node = Node(
        package='my_robot_custom_controller',
        executable='mpc_controller.py',
        name='mpc_controller',
        output='screen',
        condition=IfCondition(use_mpc),
        parameters=[{
            'horizon': 10,
            'dt': 0.05,
            'max_linear_vel': mpc_max_linear_vel,
            'max_lateral_vel': mpc_max_lateral_vel,
            'max_angular_vel': max_ang_vel,
            'max_linear_accel': mpc_max_linear_accel,
            'max_angular_accel': max_ang_accel,
            'max_wheel_speed': mpc_max_wheel_speed,
            'wheel_radius': 0.10,
            'wheel_separation_x': 0.272,
            'wheel_separation_y': 0.225,
            'q_x': 18.0,
            'q_y': 18.0,
            'q_yaw': 12.0,
            'r_vx': 0.8,
            'r_vy': 1.0,
            'r_wz': 0.5,
            's_vx': 5.0,
            's_vy': 5.5,
            's_wz': 3.0,
            'q_terminal_mult': 2.0,
            'use_sim_time': True
        }]
    )

    trajectory_generator_node = Node(
        package='my_robot_custom_controller',
        executable='trajectory_generator.py',
        name='trajectory_generator',
        output='screen',
        condition=IfCondition(use_mpc),
        parameters=[{
            'mode': trajectory_mode,
            'heading_mode': heading_mode,
            'max_velocity': max_vel,
            'max_acceleration': max_accel,
            'max_lateral_accel': max_lat_accel,
            'max_angular_vel': max_ang_vel,
            'max_angular_accel': max_ang_accel,
            'dwell_time': dwell_time,
            'fillet_radius': 2.2,
            'side_length': side_length,
            'circle_radius': circle_radius,
            'dt': 0.05,
            'auto_start': True,
            'use_sim_time': True
        }]
    )

    # -------------------------------------------------------------
    # 2. Quantitative Trajectory Evaluator Node (ATE / RMSE)
    # -------------------------------------------------------------
    evaluator_node = Node(
        package='my_robot_custom_controller',
        executable='evaluate_trajectory_metrics.py',
        name='trajectory_evaluator',
        output='screen',
        condition=IfCondition(use_eval),
        parameters=[{
            'scenario_name': scenario_name,
            'surface_friction': surface_friction,
            'use_sim_time': True
        }]
    )

    return LaunchDescription([
        controller_type_arg,
        trajectory_mode_arg,
        heading_mode_arg,
        side_length_arg,
        circle_radius_arg,
        max_vel_arg,
        max_accel_arg,
        max_lat_accel_arg,
        max_ang_vel_arg,
        max_ang_accel_arg,
        mpc_max_linear_vel_arg,
        mpc_max_lateral_vel_arg,
        mpc_max_linear_accel_arg,
        mpc_max_wheel_speed_arg,
        dwell_time_arg,
        eval_arg,
        scenario_name_arg,
        friction_arg,
        mpc_controller_node,
        trajectory_generator_node,
        evaluator_node
    ])
