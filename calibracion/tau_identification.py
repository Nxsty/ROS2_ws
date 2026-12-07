#!/usr/bin/env python3
"""
Motor time constant (tau) identification for the Mecanum robot.

Applies velocity steps on /cmd_vel (x, y and wz, alternating sign to keep the robot in place),
records the ground-truth twist and fits  v(t) = A * (1 - exp(-(t - t0) / tau))  to each step.

Before running:
  - Stop the MPC (nothing else may publish /cmd_vel).
  - Run with simulated time:  --ros-args -p use_sim_time:=true
  - Leave free space around the robot.
"""

import math
from collections import deque

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from scipy.optimize import curve_fit

AXES = ['x', 'y', 'wz']


def step_model(t, A, tau, t0):
    return np.where(t > t0, A * (1.0 - np.exp(-(t - t0) / tau)), 0.0)


def fit_step(t, v, amp):
    """Fit one step response. t: seconds from the step start, v: velocity (sign-normalised)."""
    p0 = [amp, 0.08, 0.02]
    lo = [0.0, 0.005, 0.0]
    hi = [2.0 * abs(amp), 2.0, 0.5]
    popt, _ = curve_fit(step_model, t, v, p0=p0, bounds=(lo, hi))
    rmse = float(np.sqrt(np.mean((step_model(t, *popt) - v) ** 2)))
    return popt, rmse


class TauIdentification(Node):

    def __init__(self):
        super().__init__('tau_identification')

        self.declare_parameter('cmd_topic', '/cmd_vel')
        self.declare_parameter('odom_topic', '/model/my_robot/odometry')
        self.declare_parameter('twist_frame', 'child')   # 'child' (body) or 'world'
        self.declare_parameter('lin_amplitude', 0.4)     # [m/s]
        self.declare_parameter('ang_amplitude', 0.8)     # [rad/s]
        self.declare_parameter('step_duration', 2.0)     # [s]
        self.declare_parameter('rest_duration', 2.0)     # [s]
        self.declare_parameter('repetitions', 4)         # steps per axis (alternating sign)
        self.declare_parameter('pre_window', 0.3)        # [s] of rest samples kept before each step

        gp = lambda n: self.get_parameter(n).value
        self.twist_frame = str(gp('twist_frame'))
        self.lin_amp = float(gp('lin_amplitude'))
        self.ang_amp = float(gp('ang_amplitude'))
        self.step_duration = float(gp('step_duration'))
        self.rest_duration = float(gp('rest_duration'))
        self.pre_window = float(gp('pre_window'))
        reps = int(gp('repetitions'))

        self.schedule = [(ax, 1.0 if r % 2 == 0 else -1.0) for ax in range(3) for r in range(reps)]
        self.idx = 0
        self.phase = 'rest'
        self.phase_start = None
        self.step_t0 = None
        self.buf = deque(maxlen=5000)                    # (t, vx, vy, wz) in the body frame
        self.results = {ax: [] for ax in range(3)}
        self.done = False

        self.cmd_pub = self.create_publisher(Twist, gp('cmd_topic'), 10)
        self.odom_sub = self.create_subscription(Odometry, gp('odom_topic'), self.odom_callback, 50)
        self.timer = self.create_timer(0.05, self.tick)   # 20 Hz, faster than the controller timeout

        self.get_logger().info(
            f'Tau identification: {len(self.schedule)} steps '
            f'(~{len(self.schedule) * (self.rest_duration + self.step_duration):.0f} s)')

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def odom_callback(self, msg: Odometry):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if t == 0.0:
            t = self._now()
        tw = msg.twist.twist
        vx, vy, wz = tw.linear.x, tw.linear.y, tw.angular.z
        if self.twist_frame == 'world':
            q = msg.pose.pose.orientation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            c, s = math.cos(yaw), math.sin(yaw)
            vx, vy = c * vx + s * vy, -s * vx + c * vy
        self.buf.append((t, vx, vy, wz))

    def tick(self):
        if self.done:
            return
        now = self._now()
        if self.phase_start is None:
            self.phase_start = now

        ax, sign = self.schedule[self.idx]
        cmd = Twist()

        if self.phase == 'rest' and now - self.phase_start >= self.rest_duration:
            self.phase = 'step'
            self.phase_start = now
            self.step_t0 = now

        if self.phase == 'step':
            amp = self.ang_amp if ax == 2 else self.lin_amp
            if ax == 0:
                cmd.linear.x = sign * amp
            elif ax == 1:
                cmd.linear.y = sign * amp
            else:
                cmd.angular.z = sign * amp

            if now - self.phase_start >= self.step_duration:
                cmd = Twist()
                self._finish_step(ax, sign, amp)
                self.idx += 1
                self.phase = 'rest'
                self.phase_start = now
                if self.idx >= len(self.schedule):
                    self.cmd_pub.publish(cmd)
                    self._report()
                    self.done = True
                    return

        self.cmd_pub.publish(cmd)

    def _finish_step(self, ax, sign, amp):
        data = np.array([d for d in self.buf
                         if self.step_t0 - self.pre_window <= d[0] <= self.step_t0 + self.step_duration])
        if len(data) < 10:
            self.get_logger().warn(f'Axis {AXES[ax]}: too few odometry samples, step skipped')
            return
        t = data[:, 0] - self.step_t0
        v = sign * data[:, 1 + ax]
        try:
            (A, tau, t0), rmse = fit_step(t, v, amp)
        except (RuntimeError, ValueError) as e:
            self.get_logger().warn(f'Axis {AXES[ax]}: fit failed ({e})')
            return
        self.results[ax].append((A, tau, t0, rmse))
        self.get_logger().info(
            f'[{AXES[ax]}] step {sign * amp:+.2f}: A={A:.3f} tau={tau:.3f} s t0={t0:.3f} s rmse={rmse:.4f}')

    def _report(self):
        self.get_logger().info('================ RESULTS ================')
        for ax in range(3):
            r = np.array(self.results[ax])
            if len(r) == 0:
                self.get_logger().info(f'[{AXES[ax]}] no valid fits')
                continue
            self.get_logger().info(
                f'[{AXES[ax]}] tau = {r[:, 1].mean():.3f} +/- {r[:, 1].std():.3f} s | '
                f'A = {r[:, 0].mean():.3f} | t0 = {r[:, 2].mean():.3f} s | n = {len(r)}')
        self.get_logger().info('Use the mean tau as motor_tau; A should be close to the commanded amplitude.')


def main(args=None):
    rclpy.init(args=args)
    node = TauIdentification()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.cmd_pub.publish(Twist())
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
