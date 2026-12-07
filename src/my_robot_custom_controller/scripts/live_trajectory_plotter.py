#!/usr/bin/env python3
"""
Live Real-Time Trajectory & Odometry Plotter Node.

Visualizes in real-time:
  1. Ground Truth Robot Pose (/model/my_robot/odometry)
  2. EKF Filtered Estimated Pose (/odom)
  3. Mecanum Wheel Encoders Dead-Reckoning (/robot_measured_vel)
  4. Raw Monocular VIO (/odom/raw_vio, if available)
  5. Planned Reference Path (/reference_path)

Displays:
  - 2D XY Real-time Trajectory with vehicle footprint & heading arrows
  - Real-time Instantaneous Position Tracking Error (m vs time)
  - Real-time Orientation (Yaw) & Angular Error (deg vs time)
  - Live HUD with ATE, RMSE, Traveled Distance, and Wheel Drift %

Gracefully supports both GUI (X11/Wayland window) and Headless modes
(periodically saving evaluation_results/live_trajectory_realtime.png).
"""

import sys
import os
import math
import time
import threading
import numpy as np

# Select appropriate matplotlib backend
has_display = bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))
import matplotlib
if not has_display or '--headless' in sys.argv:
    matplotlib.use('Agg')
else:
    # Prefer TkAgg or Qt5Agg for interactive window
    try:
        matplotlib.use('TkAgg')
    except Exception:
        try:
            matplotlib.use('Qt5Agg')
        except Exception:
            matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool


def euler_from_quaternion(q):
    """Extract yaw angle in radians from geometry_msgs Quaternion."""
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def normalize_angle(angle):
    """Normalize angle to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


class LiveTrajectoryPlotterNode(Node):

    def __init__(self):
        super().__init__('live_trajectory_plotter')

        # Parameters
        self.declare_parameter('update_hz', 10.0)
        self.declare_parameter('save_live_png', True)
        self.declare_parameter('png_output_path', os.path.expanduser('~/ros2_ws/evaluation_results/live_trajectory_realtime.png'))
        self.declare_parameter('scenario_name', 'Mecanum Odometry Real-Time Tracking')
        self.declare_parameter('view_span', 24.0)
        self.declare_parameter('scale', 1.0)

        self.update_hz = float(self.get_parameter('update_hz').value)
        self.save_live_png = bool(self.get_parameter('save_live_png').value)
        self.png_output_path = os.path.expanduser(self.get_parameter('png_output_path').value)
        self.scenario_name = self.get_parameter('scenario_name').value
        self.view_span = float(self.get_parameter('view_span').value)
        self.scale = float(self.get_parameter('scale').value)

        os.makedirs(os.path.dirname(self.png_output_path), exist_ok=True)

        # Thread-safe data buffers
        self.lock = threading.Lock()
        self.t0 = None
        self.last_sim_time = None

        # Data series: dict of lists [t, x, y, yaw]
        self.gt_history = []     # Ground Truth
        self.ekf_history = []    # Estimated pose (/odom)
        self.wheel_history = []  # Dead-reckoning wheels
        self.vio_history = []    # Raw VIO
        self.ref_path_xy = None  # Reference path points (N, 2)

        # Wheel dead-reckoning state
        self.wheel_x = 0.0
        self.wheel_y = 0.0
        self.wheel_yaw = 0.0
        self.last_wheel_time = None

        # Live performance metrics
        self.curr_gt_dist = 0.0
        self.curr_ekf_ate = 0.0
        self.curr_ekf_rmse_pos = 0.0
        self.curr_ekf_rmse_yaw = 0.0
        self.curr_wheel_error = 0.0
        self.curr_drift_pct = 0.0

        # QoS for sensor topics
        sensor_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE
        )
        reliable_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL
        )

        # Subscriptions
        self.gt_sub = self.create_subscription(
            Odometry, '/model/my_robot/odometry', self.gt_callback, sensor_qos
        )
        self.ekf_sub = self.create_subscription(
            Odometry, '/odom', self.ekf_callback, sensor_qos
        )
        self.wheel_sub = self.create_subscription(
            Twist, '/robot_measured_vel', self.wheel_callback, sensor_qos
        )
        self.vio_sub = self.create_subscription(
            Odometry, '/odom/raw_vio', self.vio_callback, sensor_qos
        )
        self.ref_sub = self.create_subscription(
            Path, '/reference_path', self.ref_callback, reliable_qos
        )
        self.mission_sub = self.create_subscription(
            Bool, '/mission_completed', self.mission_callback, 10
        )

        self.mission_completed = False
        self.get_logger().info(
            f'📈 Live Real-Time Trajectory Plotter initialized at {self.update_hz} Hz. '
            f'Display: {"GUI Active" if has_display else "Headless (PNG Mode)"}'
        )

    def _get_time(self, header_stamp):
        return header_stamp.sec + header_stamp.nanosec * 1e-9

    def gt_callback(self, msg: Odometry):
        t = self._get_time(msg.header.stamp)
        p = msg.pose.pose.position
        yaw = euler_from_quaternion(msg.pose.pose.orientation)

        with self.lock:
            if self.t0 is None:
                self.t0 = t
            t_rel = t - self.t0
            self.last_sim_time = t

            if len(self.gt_history) > 0:
                prev_x, prev_y = self.gt_history[-1][1], self.gt_history[-1][2]
                self.curr_gt_dist += math.hypot(p.x - prev_x, p.y - prev_y)

            self.gt_history.append((t_rel, p.x, p.y, yaw))

    def ekf_callback(self, msg: Odometry):
        t = self._get_time(msg.header.stamp)
        p = msg.pose.pose.position
        yaw = euler_from_quaternion(msg.pose.pose.orientation)

        with self.lock:
            if self.t0 is None:
                self.t0 = t
            t_rel = t - self.t0
            self.ekf_history.append((t_rel, p.x, p.y, yaw))
            self._update_metrics_locked()

    def wheel_callback(self, msg: Twist):
        curr_t = self.last_sim_time if self.last_sim_time is not None else time.time()
        with self.lock:
            if self.last_wheel_time is not None:
                dt = curr_t - self.last_wheel_time
                if 0.0 < dt < 0.5:
                    vx = msg.linear.x
                    vy = msg.linear.y
                    wz = msg.angular.z
                    self.wheel_x += (vx * math.cos(self.wheel_yaw) - vy * math.sin(self.wheel_yaw)) * dt
                    self.wheel_y += (vx * math.sin(self.wheel_yaw) + vy * math.cos(self.wheel_yaw)) * dt
                    self.wheel_yaw = normalize_angle(self.wheel_yaw + wz * dt)

                    t_rel = (curr_t - self.t0) if self.t0 is not None else 0.0
                    self.wheel_history.append((t_rel, self.wheel_x, self.wheel_y, self.wheel_yaw))
            self.last_wheel_time = curr_t

    def vio_callback(self, msg: Odometry):
        t = self._get_time(msg.header.stamp)
        p = msg.pose.pose.position
        yaw = euler_from_quaternion(msg.pose.pose.orientation)
        with self.lock:
            if self.t0 is not None:
                self.vio_history.append((t - self.t0, p.x, p.y, yaw))

    def ref_callback(self, msg: Path):
        with self.lock:
            pts = [(pose.pose.position.x, pose.pose.position.y) for pose in msg.poses]
            if pts:
                self.ref_path_xy = np.array(pts)

    def mission_callback(self, msg: Bool):
        if msg.data:
            self.mission_completed = True
            self.get_logger().info('🏆 Misión completada detectada en el graficador en tiempo real.')

    def _update_metrics_locked(self):
        """Compute real-time ATE and RMSE using synchronized nearest-in-time poses."""
        if len(self.gt_history) < 2 or len(self.ekf_history) < 2:
            return

        # Last poses
        gt_last = self.gt_history[-1]
        ekf_last = self.ekf_history[-1]

        # Instantaneous error
        err_pos = math.hypot(ekf_last[1] - gt_last[1], ekf_last[2] - gt_last[2])

        # Subsample for fast running ATE (last 200 samples)
        n = min(len(self.gt_history), len(self.ekf_history), 200)
        gt_slice = np.array(self.gt_history[-n:])
        ekf_slice = np.array(self.ekf_history[-n:])
        diffs = np.hypot(gt_slice[:, 1] - ekf_slice[:, 1], gt_slice[:, 2] - ekf_slice[:, 2])

        self.curr_ekf_ate = float(np.mean(diffs))
        self.curr_ekf_rmse_pos = float(np.sqrt(np.mean(diffs**2)))

        yaw_diffs = np.abs(np.arctan2(np.sin(gt_slice[:, 3] - ekf_slice[:, 3]), np.cos(gt_slice[:, 3] - ekf_slice[:, 3])))
        self.curr_ekf_rmse_yaw = float(np.degrees(np.sqrt(np.mean(yaw_diffs**2))))

        if len(self.wheel_history) > 0:
            wh_last = self.wheel_history[-1]
            self.curr_wheel_error = math.hypot(wh_last[1] - gt_last[1], wh_last[2] - gt_last[2])

        if self.curr_gt_dist > 0.5:
            # Drift is distance from final estimated to final GT normalized by total distance
            self.curr_drift_pct = (err_pos / self.curr_gt_dist) * 100.0


class TrajectoryPlotterUI:
    """Manages the Matplotlib figure, subplots, and real-time canvas updates."""

    def __init__(self, node: LiveTrajectoryPlotterNode):
        self.node = node
        self.is_interactive = (matplotlib.get_backend().lower() != 'agg') and has_display

        # Setup figure dedicated exclusively to 2D XY Trajectory (Large balanced high-visibility display)
        plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
        k = self.node.scale
        self.fig = plt.figure(figsize=(17 * k, 12 * k), num="ROS 2: Estimación de Posición EKF vs Ground Truth & Ruedas")
        self.fig.patch.set_facecolor('#F8F9FA')

        # Single main 2D XY axes taking the canvas with balanced margins
        self.ax_traj = self.fig.add_axes([0.14, 0.12, 0.82, 0.72])
        self.ax_traj.set_title("Plano 2D: Avance de Posición (X, Y) - Ground Truth vs. Estimación (/odom) vs. Ruedas", 
                               fontsize=30 * k, fontweight='bold', pad=20 * k, color='#1A2530')
        self.ax_traj.set_xlabel("Posición X (m)   [Controles: '-' Alejar | '+' Acercar | 'r' Reset]", 
                                fontsize=26 * k, fontweight='bold', labelpad=14 * k)
        self.ax_traj.set_ylabel("Posición Y (m)", fontsize=26 * k, fontweight='bold', labelpad=14 * k)
        self.ax_traj.tick_params(axis='both', which='major', labelsize=21 * k, width=2.0 * k, length=7 * k)
        self.ax_traj.set_aspect('equal', adjustable='datalim')
        self.ax_traj.grid(True, linestyle='--', alpha=0.5, linewidth=1.2 * k)

        # Interactive Zoom settings (zoomed-out default)
        self.zoom_scale = 1.0
        self.base_half_span = max(self.node.view_span / 2.0, 9.0)
        self.ax_traj.set_xlim(-self.base_half_span, self.base_half_span)
        self.ax_traj.set_ylim(-self.base_half_span, self.base_half_span)

        # Suptitle (HUD Header) - Balanced large font
        self.title_text = self.fig.suptitle(
            "[MONITOREO EN TIEMPO REAL] Posicion Estimada EKF (/odom) vs. Ground Truth\n"
            "Inicializando topicos...",
            fontsize=24 * k, fontweight='bold', color='#142B49', y=0.965
        )

        # Lines for fast redraw (proportional line thickness)
        self.line_ref, = self.ax_traj.plot([], [], 'k--', linewidth=2.5 * k, alpha=0.65, label='Trayectoria Referencia Planificada')
        self.line_gt, = self.ax_traj.plot([], [], color='#2ECC71', linewidth=4.5 * k, label='Ground Truth (/model/my_robot/odometry)')
        self.line_ekf, = self.ax_traj.plot([], [], color='#2980B9', linewidth=3.8 * k, label='Posición Estimada (/odom EKF)')
        self.line_wheel, = self.ax_traj.plot([], [], color='#E67E22', linestyle=':', linewidth=3.2 * k, label='Odometría Ruedas (Dead-Reckoning)')
        self.line_vio, = self.ax_traj.plot([], [], color='#8E44AD', linestyle='-.', linewidth=2.8 * k, label='Raw VIO (Cámara Cenital)')

        # Vehicle markers (current positions)
        self.marker_gt, = self.ax_traj.plot([], [], 'o', color='#27AE60', markersize=15 * k, markeredgecolor='black', markeredgewidth=1.8 * k, label='_nolegend_')
        self.marker_ekf, = self.ax_traj.plot([], [], 's', color='#1F618D', markersize=15 * k, markeredgecolor='black', markeredgewidth=1.8 * k, label='_nolegend_')
        self.marker_wheel, = self.ax_traj.plot([], [], '^', color='#D35400', markersize=13 * k, markeredgecolor='black', markeredgewidth=1.8 * k, label='_nolegend_')

        self.ax_traj.legend(loc='upper right', frameon=True, fontsize=19 * k, framealpha=0.94)

        if self.is_interactive:
            self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)
            plt.ion()
            self.fig.show()

        self.last_save_time = time.time()

    def on_key_press(self, event):
        """Interactively zoom in/out with keyboard in the live window."""
        if event.key in ['-', '_']:
            self.zoom_scale = min(self.zoom_scale * 1.25, 4.0)
            self.update_plot()
        elif event.key in ['+', '=']:
            self.zoom_scale = max(self.zoom_scale * 0.80, 0.25)
            self.update_plot()
        elif event.key in ['0', 'r', 'R']:
            self.zoom_scale = 1.0
            self.update_plot()

    def update_plot(self):
        with self.node.lock:
            gt = list(self.node.gt_history)
            ekf = list(self.node.ekf_history)
            whl = list(self.node.wheel_history)
            vio = list(self.node.vio_history)
            ref = self.node.ref_path_xy
            gt_dist = self.node.curr_gt_dist
            ate = self.node.curr_ekf_ate
            rmse_pos = self.node.curr_ekf_rmse_pos
            rmse_yaw = self.node.curr_ekf_rmse_yaw
            drift_pct = self.node.curr_drift_pct
            whl_err = self.node.curr_wheel_error

        # Update HUD text (Clean metric display: Distancia, ATE Medio, RMSE Posicion)
        status_symbol = "[META ALCANZADA]" if self.node.mission_completed else "[EN CURSO]"
        hud_str = (
            f"{status_symbol} {self.node.scenario_name}\n"
            f"Recorrido GT: {gt_dist:5.2f}m | ATE Medio: {ate:0.3f}m | RMSE Pos: {rmse_pos:0.3f}m"
        )
        self.title_text.set_text(hud_str)

        # 1. Update Reference Path
        if ref is not None and len(ref) > 0:
            self.line_ref.set_data(ref[:, 0], ref[:, 1])

        # 2. Update Ground Truth
        if len(gt) > 0:
            gt_arr = np.array(gt)
            self.line_gt.set_data(gt_arr[:, 1], gt_arr[:, 2])
            self.marker_gt.set_data([gt_arr[-1, 1]], [gt_arr[-1, 2]])

        # 3. Update EKF
        if len(ekf) > 0:
            ekf_arr = np.array(ekf)
            self.line_ekf.set_data(ekf_arr[:, 1], ekf_arr[:, 2])
            self.marker_ekf.set_data([ekf_arr[-1, 1]], [ekf_arr[-1, 2]])

        # 4. Update Wheels
        if len(whl) > 0:
            whl_arr = np.array(whl)
            self.line_wheel.set_data(whl_arr[:, 1], whl_arr[:, 2])
            self.marker_wheel.set_data([whl_arr[-1, 1]], [whl_arr[-1, 2]])

        # 5. Update Raw VIO
        if len(vio) > 0:
            vio_arr = np.array(vio)
            self.line_vio.set_data(vio_arr[:, 1], vio_arr[:, 2])

        # Autoscale 2D Trajectory View with generous framing (zoomed out)
        all_x, all_y = [], []
        if ref is not None and len(ref) > 0:
            all_x.extend([float(np.min(ref[:, 0])), float(np.max(ref[:, 0]))])
            all_y.extend([float(np.min(ref[:, 1])), float(np.max(ref[:, 1]))])
        if len(gt) > 0:
            gt_arr = np.array(gt)
            all_x.extend([float(np.min(gt_arr[:, 1])), float(np.max(gt_arr[:, 1]))])
            all_y.extend([float(np.min(gt_arr[:, 2])), float(np.max(gt_arr[:, 2]))])
        if len(ekf) > 0:
            ekf_arr = np.array(ekf)
            all_x.extend([float(np.min(ekf_arr[:, 1])), float(np.max(ekf_arr[:, 1]))])
            all_y.extend([float(np.min(ekf_arr[:, 2])), float(np.max(ekf_arr[:, 2]))])
        if len(whl) > 0:
            whl_arr = np.array(whl)
            all_x.extend([float(np.min(whl_arr[:, 1])), float(np.max(whl_arr[:, 1]))])
            all_y.extend([float(np.min(whl_arr[:, 2])), float(np.max(whl_arr[:, 2]))])

        if len(all_x) == 0:
            all_x = [-5.0, 5.0]
            all_y = [-5.0, 5.0]

        min_x, max_x = min(all_x), max(all_x)
        min_y, max_y = min(all_y), max(all_y)
        mid_x = (min_x + max_x) / 2.0
        mid_y = (min_y + max_y) / 2.0
        span_x = max_x - min_x
        span_y = max_y - min_y

        # Generous padding: at least 45% margin around trajectory, with minimum half-span of 8.5m
        half_span = max(span_x * 0.75, span_y * 0.75, self.base_half_span) * self.zoom_scale
        self.ax_traj.set_xlim(mid_x - half_span, mid_x + half_span)
        self.ax_traj.set_ylim(mid_y - half_span, mid_y + half_span)

        # Draw to screen or file
        if self.is_interactive:
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()

        # Save to disk every ~1.0s
        now = time.time()
        if self.node.save_live_png and (now - self.last_save_time >= 1.0):
            try:
                self.fig.savefig(self.node.png_output_path, dpi=110, bbox_inches='tight')
                self.last_save_time = now
            except Exception:
                pass


def main(args=None):
    rclpy.init(args=args)
    node = LiveTrajectoryPlotterNode()

    # Spin ROS 2 in a background daemon thread
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    # Main thread runs Matplotlib GUI loop
    ui = TrajectoryPlotterUI(node)
    update_interval = 1.0 / max(node.update_hz, 1.0)

    try:
        while rclpy.ok():
            ui.update_plot()
            if ui.is_interactive:
                plt.pause(update_interval)
            else:
                time.sleep(update_interval)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # Final save of the completed plot
        try:
            ui.fig.savefig(node.png_output_path, dpi=130, bbox_inches='tight')
            node.get_logger().info(f'✅ Live Plot final frame saved to: {node.png_output_path}')
        except Exception:
            pass

        if ui.is_interactive:
            plt.close('all')

        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
