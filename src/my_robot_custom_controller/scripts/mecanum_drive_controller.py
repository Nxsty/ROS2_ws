#!/usr/bin/env python3
"""
Mecanum Drive Controller Node (Python).

Full-featured Mecanum Kinematics Controller with Forward Euler Integration:
  1. Inverse Kinematics: Translates /cmd_vel (Twist) into 4 wheel velocities (Float64) for Gazebo.
  2. Forward Kinematics: Reads /joint_states and computes chassis body velocity (/robot_measured_vel).
  3. Dead-Reckoning Odometry:
     - Forward Euler numerical integration:
       dx = (vx * cos(theta) - vy * sin(theta)) * dt
       dy = (vx * sin(theta) + vy * cos(theta)) * dt
       dtheta = omega_z * dt
     Publishes /odom and broadcasts TF (odom -> base_footprint) when publish_odom / publish_tf is True.
"""

import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import SetParametersResult
from geometry_msgs.msg import Twist, TransformStamped
from std_msgs.msg import Float64
from sensor_msgs.msg import JointState
from nav_msgs.msg import Odometry
import tf2_ros

import math


def normalize_angle(angle):
    """Normalize angle to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def quaternion_from_yaw(yaw):
    """Return (x, y, z, w) for pure yaw rotation."""
    half = yaw * 0.5
    return 0.0, 0.0, math.sin(half), math.cos(half)


class MecanumDriveController(Node):

    def __init__(self):
        super().__init__('mecanum_drive_controller')

        # --- Parameters ---
        self.declare_parameter('wheel_radius', 0.10)
        self.declare_parameter('wheel_separation_x', 0.272)  # Half wheelbase (Lx)
        self.declare_parameter('wheel_separation_y', 0.225)  # Half trackwidth (Ly)

        self.declare_parameter('left_front_wheel_joint', 'base_left_front_wheel_joint')
        self.declare_parameter('right_front_wheel_joint', 'base_right_front_wheel_joint')
        self.declare_parameter('left_back_wheel_joint', 'base_left_back_wheel_joint')
        self.declare_parameter('right_back_wheel_joint', 'base_right_back_wheel_joint')

        self.declare_parameter('left_front_wheel_topic', '/base_left_front_wheel_joint/cmd_vel')
        self.declare_parameter('right_front_wheel_topic', '/base_right_front_wheel_joint/cmd_vel')
        self.declare_parameter('left_back_wheel_topic', '/base_left_back_wheel_joint/cmd_vel')
        self.declare_parameter('right_back_wheel_topic', '/base_right_back_wheel_joint/cmd_vel')

        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_frame', 'base_footprint')
        self.declare_parameter('publish_odom', True)
        self.declare_parameter('publish_tf', True)
        self.declare_parameter('cmd_vel_timeout', 0.4)
        self.declare_parameter('wheel_scale_x', 1.0)
        self.declare_parameter('wheel_scale_y', 1.0)
        self.declare_parameter('wheel_scale_w', 1.0)
        self.declare_parameter('roller_ripple', 0.0)
        self.declare_parameter('roller_count', 7)

        # Get Parameters
        gp = lambda n: self.get_parameter(n).value
        self.r_wheel = float(gp('wheel_radius'))
        self.lx = float(gp('wheel_separation_x'))
        self.ly = float(gp('wheel_separation_y'))
        self.lx_ly = self.lx + self.ly
        self.wheel_scale = (float(gp('wheel_scale_x')), float(gp('wheel_scale_y')), float(gp('wheel_scale_w')))
        self.roller_ripple = float(gp('roller_ripple'))
        self.roller_count = int(gp('roller_count'))
        self.add_on_set_parameters_callback(self._on_params)

        self.lf_joint = gp('left_front_wheel_joint')
        self.rf_joint = gp('right_front_wheel_joint')
        self.lb_joint = gp('left_back_wheel_joint')
        self.rb_joint = gp('right_back_wheel_joint')

        lf_topic = gp('left_front_wheel_topic')
        rf_topic = gp('right_front_wheel_topic')
        lb_topic = gp('left_back_wheel_topic')
        rb_topic = gp('right_back_wheel_topic')

        self.odom_frame = gp('odom_frame')
        self.base_frame = gp('base_frame')
        self.publish_odom = bool(gp('publish_odom'))
        self.publish_tf = bool(gp('publish_tf'))
        self.cmd_vel_timeout = float(gp('cmd_vel_timeout'))

        # State Variables
        self.cmd_vx = 0.0
        self.cmd_vy = 0.0
        self.cmd_wz = 0.0
        self.last_cmd_time = self.get_clock().now()
        self.last_odom_time = self.get_clock().now()

        # Pose integration state
        self.pose_x = 0.0
        self.pose_y = 0.0
        self.pose_theta = 0.0

        # --- Publishers ---
        self.fl_wheel_pub = self.create_publisher(Float64, lf_topic, 10)
        self.fr_wheel_pub = self.create_publisher(Float64, rf_topic, 10)
        self.bl_wheel_pub = self.create_publisher(Float64, lb_topic, 10)
        self.br_wheel_pub = self.create_publisher(Float64, rb_topic, 10)

        # Forward kinematics feedback publisher (consumed by EKF)
        self.measured_vel_pub = self.create_publisher(Twist, '/robot_measured_vel', 10)
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)

        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)

        # --- Subscriptions ---
        self.cmd_vel_sub = self.create_subscription(
            Twist, '/cmd_vel', self.cmd_vel_callback, 10
        )
        self.joint_states_sub = self.create_subscription(
            JointState, '/joint_states', self.joint_states_callback, 10
        )

        # --- Control Loop Timer (50 Hz = 20 ms) ---
        self.control_timer = self.create_timer(0.02, self.control_loop)

        self.get_logger().info(
            f'MecanumDriveController (Forward Euler) Initialized: R={self.r_wheel:.3f}, '
            f'Lx+Ly={self.lx_ly:.3f}, publish_odom={self.publish_odom}, publish_tf={self.publish_tf}'
        )

    def _on_params(self, params):
        ws = list(self.wheel_scale)
        for p in params:
            if p.name in ('wheel_scale_x', 'wheel_scale_y', 'wheel_scale_w'):
                ws['xyw'.index(p.name[-1])] = float(p.value)
            elif p.name == 'roller_ripple':
                self.roller_ripple = float(p.value)
        self.wheel_scale = tuple(ws)
        return SetParametersResult(successful=True)

    def cmd_vel_callback(self, msg: Twist):
        self.cmd_vx = msg.linear.x
        self.cmd_vy = msg.linear.y
        self.cmd_wz = msg.angular.z
        self.last_cmd_time = self.get_clock().now()

    def joint_states_callback(self, msg: JointState):
        w_fl = None
        w_fr = None
        w_bl = None
        w_br = None

        for i, name in enumerate(msg.name):
            if len(msg.velocity) > i:
                vel = msg.velocity[i]
                if self.roller_ripple != 0.0 and len(msg.position) > i:
                    vel *= 1.0 + self.roller_ripple * math.sin(self.roller_count * msg.position[i])
                if self.lf_joint in name:
                    w_fl = vel
                elif self.rf_joint in name:
                    w_fr = vel
                elif self.lb_joint in name:
                    w_bl = vel
                elif self.rb_joint in name:
                    w_br = vel

        if w_fl is not None and w_fr is not None and w_bl is not None and w_br is not None:
            # --- Forward Kinematics ---
            R = self.r_wheel
            LxLy = self.lx_ly

            vx = (R / 4.0) * (w_fl + w_fr + w_bl + w_br)
            vy = (R / 4.0) * (-w_fl + w_fr + w_bl - w_br)
            wz = (R / (4.0 * LxLy)) * (-w_fl + w_fr - w_bl + w_br)

            # Publish measured chassis body velocity for EKF sensor fusion
            measured_vel = Twist()
            measured_vel.linear.x = vx * self.wheel_scale[0]
            measured_vel.linear.y = vy * self.wheel_scale[1]
            measured_vel.angular.z = wz * self.wheel_scale[2]
            self.measured_vel_pub.publish(measured_vel)

            # --- Dead-Reckoning Odometry & TF Integration ---
            if self.publish_odom or self.publish_tf:
                current_time = self.get_clock().now()
                dt = (current_time - self.last_odom_time).nanoseconds * 1e-9
                self.last_odom_time = current_time

                if 0.0 < dt < 1.0:
                    # Forward Euler numerical integration: evaluated at start of time step
                    delta_x = (vx * math.cos(self.pose_theta) - vy * math.sin(self.pose_theta)) * dt
                    delta_y = (vx * math.sin(self.pose_theta) + vy * math.cos(self.pose_theta)) * dt
                    delta_theta = wz * dt

                    self.pose_x += delta_x
                    self.pose_y += delta_y
                    self.pose_theta = normalize_angle(self.pose_theta + delta_theta)

                    qx, qy, qz, qw = quaternion_from_yaw(self.pose_theta)
                    stamp = current_time.to_msg()

                    # TF Broadcast
                    if self.publish_tf:
                        t = TransformStamped()
                        t.header.stamp = stamp
                        t.header.frame_id = self.odom_frame
                        t.child_frame_id = self.base_frame
                        t.transform.translation.x = self.pose_x
                        t.transform.translation.y = self.pose_y
                        t.transform.translation.z = 0.0
                        t.transform.rotation.x = qx
                        t.transform.rotation.y = qy
                        t.transform.rotation.z = qz
                        t.transform.rotation.w = qw
                        self.tf_broadcaster.sendTransform(t)

                    # Odometry Publication
                    if self.publish_odom:
                        odom = Odometry()
                        odom.header.stamp = stamp
                        odom.header.frame_id = self.odom_frame
                        odom.child_frame_id = self.base_frame

                        odom.pose.pose.position.x = self.pose_x
                        odom.pose.pose.position.y = self.pose_y
                        odom.pose.pose.position.z = 0.0
                        odom.pose.pose.orientation.x = qx
                        odom.pose.pose.orientation.y = qy
                        odom.pose.pose.orientation.z = qz
                        odom.pose.pose.orientation.w = qw

                        odom.pose.covariance[0] = 0.001
                        odom.pose.covariance[7] = 0.001
                        odom.pose.covariance[35] = 0.001

                        odom.twist.twist.linear.x = vx
                        odom.twist.twist.linear.y = vy
                        odom.twist.twist.angular.z = wz

                        odom.twist.covariance[0] = 0.001
                        odom.twist.covariance[7] = 0.001
                        odom.twist.covariance[35] = 0.001

                        self.odom_pub.publish(odom)

    def control_loop(self):
        # Safety timeout: stop wheels if no recent cmd_vel received
        time_since_cmd = (self.get_clock().now() - self.last_cmd_time).nanoseconds * 1e-9
        if time_since_cmd > self.cmd_vel_timeout:
            vx, vy, wz = 0.0, 0.0, 0.0
        else:
            vx, vy, wz = self.cmd_vx, self.cmd_vy, self.cmd_wz

        # --- Inverse Kinematics ---
        R = self.r_wheel
        LxLy = self.lx_ly

        w_fl = (vx - vy - LxLy * wz) / R
        w_fr = (vx + vy + LxLy * wz) / R
        w_bl = (vx + vy - LxLy * wz) / R
        w_br = (vx - vy + LxLy * wz) / R

        # Publish wheel speed commands to Gazebo
        msg_fl = Float64(data=float(w_fl))
        msg_fr = Float64(data=float(w_fr))
        msg_bl = Float64(data=float(w_bl))
        msg_br = Float64(data=float(w_br))

        self.fl_wheel_pub.publish(msg_fl)
        self.fr_wheel_pub.publish(msg_fr)
        self.bl_wheel_pub.publish(msg_bl)
        self.br_wheel_pub.publish(msg_br)


def main(args=None):
    rclpy.init(args=args)
    node = MecanumDriveController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
