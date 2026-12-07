import sys, signal
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from std_msgs.msg import Float32MultiArray

OUT = sys.argv[1]


class Rec(Node):
    def __init__(self):
        super().__init__('r_recorder')
        be = QoSProfile(depth=50, reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE)
        self.cmd, self.gt, self.mv, self.vio = [], [], [], []
        self.create_subscription(Twist, '/cmd_vel', lambda m: self.cmd.append([self.t(), m.linear.x, m.linear.y, m.angular.z]), 50)
        self.create_subscription(Twist, '/robot_measured_vel', lambda m: self.mv.append([self.t(), m.linear.x, m.linear.y, m.angular.z]), 50)
        self.create_subscription(Float32MultiArray, '/vio/diagnostics', lambda m: self.vio.append([self.t()] + list(m.data)), 50)
        self.create_subscription(Odometry, '/model/my_robot/odometry', self.gt_cb, be)

    def t(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def gt_cb(self, m):
        tw = m.twist.twist
        self.gt.append([m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, tw.linear.x, tw.linear.y, tw.angular.z])


rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true'])
n = Rec()
stop = [False]
signal.signal(signal.SIGINT, lambda *a: stop.__setitem__(0, True))
signal.signal(signal.SIGTERM, lambda *a: stop.__setitem__(0, True))
while not stop[0]:
    rclpy.spin_once(n, timeout_sec=0.01)
np.savez(OUT, cmd=np.array(n.cmd), gt=np.array(n.gt), mv=np.array(n.mv), vio=np.array(n.vio))
print(f'saved {len(n.cmd)} cmd, {len(n.gt)} gt, {len(n.mv)} mv, {len(n.vio)} vio')
