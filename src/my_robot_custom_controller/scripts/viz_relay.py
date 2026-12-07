#!/usr/bin/env python3
"""Reenvía a /viz/... los tópicos que se observan desde otra máquina.

Así los nodos de cómputo (EKF, MPC, controlador de ruedas) solo publican localmente y el envío
por la red lo hace este proceso.
"""
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Bool, Float64MultiArray

STREAMS = [('/model/my_robot/odometry', Odometry), ('/odom', Odometry), ('/odom/raw_vio', Odometry),
           ('/robot_measured_vel', Twist), ('/ekf/state', Float64MultiArray), ('/cmd_vel', Twist),
           ('/mission_completed', Bool)]
LATCHED = [('/reference_path', Path)]


def _forward(pub):
    return lambda msg: pub.publish(msg)


class VizRelay(Node):
    def __init__(self):
        super().__init__('viz_relay')
        self.declare_parameter('clock_hz', 50.0)
        self.clock_period = 1.0 / float(self.get_parameter('clock_hz').value)
        self.last_clock = None
        self._keep = []
        for topic, typ in STREAMS:
            pub = self.create_publisher(typ, '/viz' + topic, 10)
            self._keep.append(self.create_subscription(typ, topic, _forward(pub), 10))
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for topic, typ in LATCHED:
            pub = self.create_publisher(typ, '/viz' + topic, latched)
            self._keep.append(self.create_subscription(typ, topic, _forward(pub), latched))
        self.clock_pub = self.create_publisher(Clock, '/viz/clock', 10)
        self._keep.append(self.create_subscription(Clock, '/clock', self._on_clock, 10))

    def _on_clock(self, msg):
        t = msg.clock.sec + msg.clock.nanosec * 1e-9
        if self.last_clock is None or t - self.last_clock >= self.clock_period or t < self.last_clock:
            self.last_clock = t
            self.clock_pub.publish(msg)


def main():
    rclpy.init()
    node = VizRelay()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.try_shutdown()


if __name__ == '__main__':
    main()
