#!/usr/bin/env python3
"""
Trajectory Evaluation & Quantitative Estimator Benchmark Node.

Evaluates pose estimation performance against Ground Truth (/model/my_robot/odometry):
  1. EKF Filtered Odometry (/odom)
  2. Raw Monocular VIO Before Filter (/odom/raw_vio)
  3. Mecanum Wheel Encoders Dead-Reckoning (/robot_measured_vel)

Computes formal SLAM/Odometry benchmarks:
  - Absolute Trajectory Error (ATE): Mean, Median, Max, Std Dev
  - Root Mean Square Error (RMSE): Position (m) and Yaw (deg/rad)
  - Velocity RMSE: vx, vy, wz
  - Trajectory Drift Percentage (% of total traveled distance)

Generates:
  - Markdown Report (<output_dir>/<scenario>_report.md)
  - Time-series CSV (<output_dir>/<scenario>_timeseries.csv)
  - Publication-ready Figure (<output_dir>/<scenario>_evaluation_plot.png)
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rclpy.executors import ExternalShutdownException
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Imu
from std_msgs.msg import Float64MultiArray
from std_msgs.msg import Bool

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Headless rendering safe for any environment
import matplotlib.pyplot as plt
import math
import time
import os


def euler_from_quaternion(q):
    """Extract yaw angle in radians from geometry_msgs Quaternion."""
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def normalize_angle(angle):
    """Normalize angle to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


class TrajectoryEvaluatorNode(Node):

    def __init__(self):
        super().__init__('trajectory_evaluator')

        # Declare parameters
        default_out_dir = os.path.expanduser('~/ros2_ws/evaluation_results')
        self.declare_parameter('output_dir', default_out_dir)
        self.declare_parameter('scenario_name', 'nominal')
        self.declare_parameter('surface_friction', 'auto')
        self.declare_parameter('include_raw_vio', False)
        self.declare_parameter('min_travel_distance', 1.0)  # meters before computing metrics

        self.output_dir = os.path.expanduser(self.get_parameter('output_dir').value)
        self.scenario_name = self.get_parameter('scenario_name').value
        friction_param = self.get_parameter('surface_friction').value
        self.include_raw_vio = bool(self.get_parameter('include_raw_vio').value)
        self.min_travel_distance = float(self.get_parameter('min_travel_distance').value)
        os.makedirs(self.output_dir, exist_ok=True)

        # Detect or assign surface friction condition
        if friction_param.lower() == 'auto':
            if any(k in self.scenario_name.lower() for k in ['slip', '0.035', 'deslizamiento', 'hielo']):
                self.surface_friction = "Baja Fricción (μ=0.035 - Deslizamiento Físico Activado)"
            else:
                self.surface_friction = "Nominal (μ=1.2 - Contacto Firme / Sin Deslizamiento)"
        else:
            self.surface_friction = friction_param

        # Buffer arrays for time series: [t, x, y, yaw, vx, vy, wz]
        self.gt_data = []
        self.ekf_data = []
        self.raw_vio_data = []
        self.wheel_data = []

        # Wheel dead-reckoning integration state
        self.wheel_x = 0.0
        self.wheel_y = 0.0
        self.wheel_yaw = 0.0
        self.last_wheel_time = None
        self.last_sim_time = None

        # Universal QoS compatible with Gazebo and ROS nodes
        qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE
        )

        # Subscriptions
        self.gt_sub = self.create_subscription(
            Odometry, '/model/my_robot/odometry', self.gt_callback, qos
        )
        self.ekf_sub = self.create_subscription(
            Odometry, '/odom', self.ekf_callback, qos
        )
        self.raw_vio_sub = self.create_subscription(
            Odometry, '/odom/raw_vio', self.raw_vio_callback, qos
        )
        self.wheel_sub = self.create_subscription(
            Twist, '/robot_measured_vel', self.wheel_callback, qos
        )
        # Registro de datos crudos para el analisis posterior (estado y covarianza del EKF, NIS, IMU, comando)
        self.ekf_state_data, self.nis_data, self.imu_data, self.cmd_data = [], [], [], []
        self.create_subscription(Float64MultiArray, '/ekf/state', lambda m: self.ekf_state_data.append(list(m.data)), 50)
        self.create_subscription(Float64MultiArray, '/ekf/nis', lambda m: self.nis_data.append(list(m.data)), 200)
        self.create_subscription(Imu, '/imu/data', self._imu_cb, 100)
        self.create_subscription(Twist, '/cmd_vel', lambda m: self.cmd_data.append(
            [self.get_clock().now().nanoseconds * 1e-9, m.linear.x, m.linear.y, m.angular.z]), 10)
        self.mission_sub = self.create_subscription(
            Bool, '/mission_completed', self.mission_completed_callback, 10
        )
        self.finished = False

        # Periodic logging timer (every 10s)
        self.log_timer = self.create_timer(10.0, self.log_status)

        self.get_logger().info(
            f'📊 Trajectory Evaluator Node Started. Scenario: "{self.scenario_name}". '
            f'Saving outputs to: {self.output_dir}'
        )

    def _get_time_sec(self, header_stamp):
        return header_stamp.sec + header_stamp.nanosec * 1e-9

    def gt_callback(self, msg: Odometry):
        t = self._get_time_sec(msg.header.stamp)
        self.last_sim_time = t
        p = msg.pose.pose.position
        yaw = euler_from_quaternion(msg.pose.pose.orientation)
        v = msg.twist.twist
        self.gt_data.append([t, p.x, p.y, yaw, v.linear.x, v.linear.y, v.angular.z])

    def ekf_callback(self, msg: Odometry):
        t = self._get_time_sec(msg.header.stamp)
        self.last_sim_time = t
        p = msg.pose.pose.position
        yaw = euler_from_quaternion(msg.pose.pose.orientation)
        v = msg.twist.twist
        self.ekf_data.append([t, p.x, p.y, yaw, v.linear.x, v.linear.y, v.angular.z])

    def raw_vio_callback(self, msg: Odometry):
        t = self._get_time_sec(msg.header.stamp)
        self.last_sim_time = t
        p = msg.pose.pose.position
        yaw = euler_from_quaternion(msg.pose.pose.orientation)
        v = msg.twist.twist
        self.raw_vio_data.append([t, p.x, p.y, yaw, v.linear.x, v.linear.y, v.angular.z])

    def wheel_callback(self, msg: Twist):
        curr_t = self.get_clock().now().nanoseconds * 1e-9
        if self.last_wheel_time is not None:
            dt = curr_t - self.last_wheel_time
            if 0.0 < dt < 0.5:
                vx = msg.linear.x
                vy = msg.linear.y
                wz = msg.angular.z
                # Forward Euler dead-reckoning in odom frame
                self.wheel_x += (vx * math.cos(self.wheel_yaw) - vy * math.sin(self.wheel_yaw)) * dt
                self.wheel_y += (vx * math.sin(self.wheel_yaw) + vy * math.cos(self.wheel_yaw)) * dt
                self.wheel_yaw = normalize_angle(self.wheel_yaw + wz * dt)
                self.wheel_data.append([curr_t, self.wheel_x, self.wheel_y, self.wheel_yaw, vx, vy, wz])
        self.last_wheel_time = curr_t

    def _imu_cb(self, msg):
        t = self._get_time_sec(msg.header.stamp)
        w, acc = msg.angular_velocity, msg.linear_acceleration
        self.imu_data.append([t, w.z, acc.x, acc.y])

    def log_status(self):
        n_gt = len(self.gt_data)
        n_ekf = len(self.ekf_data)
        n_vio = len(self.raw_vio_data)
        n_whl = len(self.wheel_data)
        self.get_logger().info(
            f'Capturing trajectory data: GT={n_gt}, EKF={n_ekf}, RawVIO={n_vio}, Wheel={n_whl} samples'
        )

    def mission_completed_callback(self, msg: Bool):
        if msg.data and not self.finished:
            self.finished = True
            self.get_logger().info('🏆 [Goal Reached] Misión completada recibida del MPC. Esperando 2.0s para asentar y guardar reporte...')
            self.shutdown_timer = self.create_timer(2.0, self._auto_shutdown_trigger)

    def _auto_shutdown_trigger(self):
        self.get_logger().info('🏁 Finalizando evaluación automáticamente...')
        # Raise KeyboardInterrupt to exit spin cleanly and enter finally: block
        raise KeyboardInterrupt

    def synchronize_and_evaluate(self):
        """Synchronize time series and compute quantitative benchmarks."""
        if len(self.gt_data) < 20 or len(self.ekf_data) < 20:
            self.get_logger().warn('Not enough data collected to perform evaluation (less than 20 samples).')
            return None

        gt_arr = np.array(self.gt_data)
        cmd_arr = np.array(self.cmd_data)
        if len(cmd_arr):
            moving = np.abs(cmd_arr[:, 1:]).sum(axis=1) > 1e-3
            if moving.any():
                gt_arr = gt_arr[gt_arr[:, 0] >= cmd_arr[np.argmax(moving), 0]]
        ekf_arr = np.array(self.ekf_data)
        vio_arr = np.array(self.raw_vio_data) if len(self.raw_vio_data) >= 10 else None
        whl_arr = np.array(self.wheel_data) if len(self.wheel_data) >= 10 else None

        # Calculate total distance traveled by GT
        dx = np.diff(gt_arr[:, 1])
        dy = np.diff(gt_arr[:, 2])
        path_length = float(np.sum(np.sqrt(dx**2 + dy**2)))

        if path_length < self.min_travel_distance:
            self.get_logger().warn(
                f'Robot barely moved (distance={path_length:.2f}m < {self.min_travel_distance:.2f}m). Skipping.'
            )
            return None

        # Align timestamps to GT
        t_gt = gt_arr[:, 0]
        def normalize_angle_arr(a):
            return np.arctan2(np.sin(a), np.cos(a))

        # Interpolate estimates at GT timestamps
        def sync_dataset(arr):
            if arr is None or len(arr) < 5:
                return None
            t_src = arr[:, 0]
            # Clip query timestamps to common interval
            valid_mask = (t_gt >= t_src[0]) & (t_gt <= t_src[-1])
            if np.sum(valid_mask) < 10:
                return None
            t_eval = t_gt[valid_mask]
            x_interp = np.interp(t_eval, t_src, arr[:, 1])
            y_interp = np.interp(t_eval, t_src, arr[:, 2])
            # Yaw requires circular unwrapping for correct interpolation
            yaw_unwrapped = np.unwrap(arr[:, 3])
            yaw_interp = normalize_angle_arr(np.interp(t_eval, t_src, yaw_unwrapped))
            vx_interp = np.interp(t_eval, t_src, arr[:, 4])
            vy_interp = np.interp(t_eval, t_src, arr[:, 5])
            wz_interp = np.interp(t_eval, t_src, arr[:, 6])
            gt_matched = gt_arr[valid_mask]
            return {
                't': t_eval - t_eval[0],
                'x': x_interp, 'y': y_interp, 'yaw': yaw_interp,
                'vx': vx_interp, 'vy': vy_interp, 'wz': wz_interp,
                'gt': gt_matched
            }

        methods = {
            'EKF (/odom)': sync_dataset(ekf_arr),
            'Odometría de Ruedas': sync_dataset(whl_arr)
        }
        if self.include_raw_vio and vio_arr is not None:
            methods['Raw VIO Before Filter'] = sync_dataset(vio_arr)

        results = {}
        for name, data in methods.items():
            if data is None:
                continue
            gt = data['gt']
            pos_err = np.sqrt((data['x'] - gt[:, 1])**2 + (data['y'] - gt[:, 2])**2)
            yaw_err = np.abs(normalize_angle_arr(data['yaw'] - gt[:, 3]))
            yaw_err_deg = np.degrees(yaw_err)

            vx_err = data['vx'] - gt[:, 4]
            vy_err = data['vy'] - gt[:, 5]
            wz_err = data['wz'] - gt[:, 6]

            ate_mean = float(np.mean(pos_err))
            ate_median = float(np.median(pos_err))
            ate_max = float(np.max(pos_err))
            ate_std = float(np.std(pos_err))
            rmse_pos = float(np.sqrt(np.mean(pos_err**2)))

            rmse_yaw_rad = float(np.sqrt(np.mean(yaw_err**2)))
            rmse_yaw_deg = float(np.degrees(rmse_yaw_rad))
            max_yaw_deg = float(np.max(yaw_err_deg))

            rmse_vx = float(np.sqrt(np.mean(vx_err**2)))
            rmse_vy = float(np.sqrt(np.mean(vy_err**2)))
            rmse_wz = float(np.sqrt(np.mean(wz_err**2)))

            final_drift = float(pos_err[-1])
            drift_percent = float((final_drift / path_length) * 100.0) if path_length > 0 else 0.0

            results[name] = {
                'ate_mean': ate_mean,
                'ate_median': ate_median,
                'ate_max': ate_max,
                'ate_std': ate_std,
                'rmse_pos': rmse_pos,
                'rmse_yaw_deg': rmse_yaw_deg,
                'max_yaw_deg': max_yaw_deg,
                'rmse_vx': rmse_vx,
                'rmse_vy': rmse_vy,
                'rmse_wz': rmse_wz,
                'final_drift': final_drift,
                'drift_percent': drift_percent,
                'data': data,
                'pos_err': pos_err,
                'yaw_err_deg': yaw_err_deg
            }

        return {'path_length': path_length, 'results': results, 'gt_arr': gt_arr}

    def generate_outputs(self, eval_data):
        if eval_data is None:
            return

        res = eval_data['results']
        path_length = eval_data['path_length']
        ts = time.strftime("%Y%m%d_%H%M%S")
        prefix = f'{self.scenario_name}_{ts}'

        # -------------------------------------------------------------
        # 1. Print Console Table
        # -------------------------------------------------------------
        print("\n" + "="*88)
        print(f"📊 EVALUACIÓN CUANTITATIVA DE DESEMPEÑO: [{self.scenario_name.upper()}]")
        print(f"   Superficie / Fricción: {self.surface_friction}")
        print(f"   Distancia Total Recorrida (Ground Truth): {path_length:.2f} m")
        print("="*88)
        header = f"{'Estimador / Método':<28} | {'ATE Medio':<10} | {'RMSE Pos':<10} | {'ATE Máx':<9} | {'RMSE Yaw':<10} | {'Deriva %':<8}"
        print(header)
        print("-" * len(header))
        for name, m in res.items():
            print(f"{name:<28} | {m['ate_mean']:>8.3f} m | {m['rmse_pos']:>8.3f} m | {m['ate_max']:>7.3f} m | {m['rmse_yaw_deg']:>7.2f}°  | {m['drift_percent']:>6.2f} %")
        print("="*88 + "\n")

        # -------------------------------------------------------------
        # 2. Save Markdown Report
        # -------------------------------------------------------------
        md_path = os.path.join(self.output_dir, f'{prefix}_report.md')
        is_slip = any(k in self.surface_friction.lower() for k in ['baja', 'slip', 'hielo', '0.035', 'aceite', 'oil', '0.18'])
        with open(md_path, 'w') as f:
            f.write(f"# Informe de Evaluación Cuantitativa de Desempeño\n\n")
            f.write(f"- **Escenario evaluado:** `{self.scenario_name}`\n")
            f.write(f"- **Condición de Fricción en Ruedas:** `{self.surface_friction}`\n")
            f.write(f"- **Deslizamiento / Patinaje Físico:** `{'SÍ (Patinaje inducido en Gazebo)' if is_slip else 'NO (Adherencia nominal sin deslizamiento)'}`\n")
            f.write(f"- **Fecha y hora:** `{time.strftime('%Y-%m-%d %H:%M:%S')}`\n")
            f.write(f"- **Distancia total recorrida (Ground Truth):** `{path_length:.3f} m`\n\n")

            f.write(f"## 1. Configuración Experimental y Fricción\n\n")
            f.write(f"| Parámetro | Configuración | Descripción |\n")
            f.write(f"| :--- | :---: | :--- |\n")
            f.write(f"| **Fricción de Contacto (μ)** | `{self.surface_friction}` | Coeficiente de fricción anisotrópico rueda-superficie en Gazebo |\n")
            f.write(f"| **Comportamiento Dinámico** | `{'Patinaje Severo de Ruedas' if is_slip else 'Rodadura Nominal Firme'}` | Respuesta del tren motriz omnidireccional Mecanum |\n")
            f.write(f"| **Estimador Propuesto** | **EKF (/odom)** | Fusión sensorial de Encoders + IMU (100 Hz) + Visión VIO (20 Hz) |\n")
            f.write(f"| **Estimador Baseline** | **Odometría de Ruedas** | Dead-reckoning puro por cinemática directa (sin filtro) |\n\n")

            f.write(f"## 2. Métricas de Precisión de Pose (ATE y RMSE)\n\n")
            f.write(f"| Método Estimador | ATE Medio (m) | ATE Mediana (m) | ATE Máx (m) | ATE Desv. (m) | RMSE Pos (m) | RMSE Yaw (°) | Deriva Final (%) |\n")
            f.write(f"| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
            for name, m in res.items():
                f.write(f"| **{name}** | {m['ate_mean']:.3f} | {m['ate_median']:.3f} | {m['ate_max']:.3f} | {m['ate_std']:.3f} | {m['rmse_pos']:.3f} | {m['rmse_yaw_deg']:.2f}° | {m['drift_percent']:.2f}% |\n")

            f.write(f"\n## 3. Métricas de Estimación de Velocidad\n\n")
            f.write(f"| Método Estimador | RMSE Vx (m/s) | RMSE Vy (m/s) | RMSE Wz (rad/s) |\n")
            f.write(f"| :--- | :---: | :---: | :---: |\n")
            for name, m in res.items():
                f.write(f"| **{name}** | {m['rmse_vx']:.3f} | {m['rmse_vy']:.3f} | {m['rmse_wz']:.3f} |\n")

            f.write(f"\n## 4. Conclusiones Cuantitativas del Desempeño\n\n")
            if 'EKF (/odom)' in res:
                ekf_m = res['EKF (/odom)']
                f.write(f"- El **Filtro de Kalman Extendido (EKF)** obtuvo un ATE medio de **{ekf_m['ate_mean']:.3f} m** y un RMSE de posición de **{ekf_m['rmse_pos']:.3f} m**.\n")
                if 'Odometría de Ruedas' in res:
                    whl_m = res['Odometría de Ruedas']
                    improvement = ((whl_m['rmse_pos'] - ekf_m['rmse_pos']) / whl_m['rmse_pos']) * 100.0 if whl_m['rmse_pos'] > 0 else 0.0
                    f.write(f"- Frente al estimador tradicional de odometría de ruedas, el EKF redujo el error de posición en un **{improvement:.1f}%**.\n")
                    f.write(f"- En orientación angular (Yaw), el error de las ruedas alcanzó **{whl_m['max_yaw_deg']:.2f}°**, mientras que el EKF limitó el error a **{ekf_m['max_yaw_deg']:.2f}°**.\n")
            f.write(f"\nGráfico guardado: `![Evaluación]({prefix}_evaluation_plot.png)`\n")

        print(f'📄 Markdown report saved to: {md_path}')

        # -------------------------------------------------------------
        # 3. Save Publication-Ready Figures (4 Necessary Panels)
        # -------------------------------------------------------------
        np.savez_compressed(
            os.path.join(self.output_dir, f'{prefix}_data.npz'),
            gt=eval_data['gt_arr'], ekf=np.array(self.ekf_data), raw_vio=np.array(self.raw_vio_data),
            wheel=np.array(self.wheel_data), ekf_state=np.array(self.ekf_state_data), nis=np.array(self.nis_data),
            imu=np.array(self.imu_data), cmd=np.array(self.cmd_data))

        fig_path = os.path.join(self.output_dir, f'{prefix}_evaluation_plot.png')
        self._plot_results(eval_data, fig_path)

    def _plot_results(self, eval_data, fig_path):
        res = eval_data['results']
        gt_arr = eval_data['gt_arr']
        path_length = eval_data['path_length']

        fig = plt.figure(figsize=(15, 11))
        gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.25)

        # Colors & line styles for clean visualization
        colors = {
            'EKF (/odom)': ('#0055ff', '-', 2.2),
            'Odometría de Ruedas': ('#ff8800', '--', 1.8),
            'Raw VIO Before Filter': ('#ff2222', ':', 1.5)
        }

        # Subplot 1: XY 2D Trajectory
        ax_xy = fig.add_subplot(gs[0, 0])
        ax_xy.plot(gt_arr[:, 1], gt_arr[:, 2], 'k-', linewidth=2.5, label='Ground Truth (Gazebo)', zorder=5)
        for name, m in res.items():
            col, ls, lw = colors.get(name, ('purple', '-', 1.5))
            d = m['data']
            ax_xy.plot(d['x'], d['y'], color=col, linestyle=ls, linewidth=lw, label=name, zorder=4)

        ax_xy.plot(gt_arr[0, 1], gt_arr[0, 2], 'go', markersize=8, label='Inicio', zorder=6)
        ax_xy.plot(gt_arr[-1, 1], gt_arr[-1, 2], 'ro', markersize=8, label='Fin', zorder=6)
        ax_xy.set_title('Trayectoria en Planta (XY)', fontsize=12, fontweight='bold')
        ax_xy.set_xlabel('X (m)')
        ax_xy.set_ylabel('Y (m)')
        ax_xy.grid(True, linestyle='--', alpha=0.6)
        ax_xy.axis('equal')
        ax_xy.legend(fontsize=9, loc='best', framealpha=0.9)

        # Subplot 2: Position Error (ATE) over Time
        ax_err = fig.add_subplot(gs[0, 1])
        for name, m in res.items():
            col, ls, lw = colors.get(name, ('purple', '-', 1.5))
            d = m['data']
            ax_err.plot(d['t'], m['pos_err'], color=col, linestyle=ls, linewidth=lw, label=f"{name} (RMSE={m['rmse_pos']:.3f}m)")
        ax_err.set_title('Error Absoluto de Trayectoria ATE(t)', fontsize=12, fontweight='bold')
        ax_err.set_xlabel('Tiempo (s)')
        ax_err.set_ylabel('Error Euclidiano (m)')
        ax_err.grid(True, linestyle='--', alpha=0.6)
        ax_err.legend(fontsize=9, loc='upper left', framealpha=0.9)

        # Subplot 3: Yaw Heading Error over Time
        ax_yaw = fig.add_subplot(gs[1, 0])
        for name, m in res.items():
            col, ls, lw = colors.get(name, ('purple', '-', 1.5))
            d = m['data']
            ax_yaw.plot(d['t'], m['yaw_err_deg'], color=col, linestyle=ls, linewidth=lw, label=f"{name} (RMSE={m['rmse_yaw_deg']:.2f}°)")
        ax_yaw.set_title('Error de Orientación Angular |Δθ(t)|', fontsize=12, fontweight='bold')
        ax_yaw.set_xlabel('Tiempo (s)')
        ax_yaw.set_ylabel('Error Yaw (°)')
        ax_yaw.grid(True, linestyle='--', alpha=0.6)
        ax_yaw.legend(fontsize=9, loc='upper left', framealpha=0.9)

        # Subplot 4: Lateral Velocity Vy(t) & Slip Detection
        ax_vel = fig.add_subplot(gs[1, 1])
        t_gt_rel = gt_arr[:, 0] - gt_arr[0, 0]
        ax_vel.plot(t_gt_rel, gt_arr[:, 5], 'k-', linewidth=2.0, label='Ground Truth (Real)', zorder=5)
        for name, m in res.items():
            col, ls, lw = colors.get(name, ('purple', '-', 1.5))
            d = m['data']
            ax_vel.plot(d['t'], d['vy'], color=col, linestyle=ls, linewidth=lw, label=f"{name} (RMSE={m['rmse_vy']:.3f}m/s)", zorder=4)
        ax_vel.set_title('Velocidad Lateral Vy(t) y Patinaje de Ruedas', fontsize=12, fontweight='bold')
        ax_vel.set_xlabel('Tiempo (s)')
        ax_vel.set_ylabel('Vy (m/s)')
        ax_vel.grid(True, linestyle='--', alpha=0.6)
        ax_vel.legend(fontsize=9, loc='best', framealpha=0.9)

        fig.suptitle(
            f'Evaluación Cuantitativa de Odometría frente a Ground Truth\n'
            f'Escenario: {self.scenario_name} | Contacto: {self.surface_friction} | Distancia: {path_length:.2f} m',
            fontsize=13, fontweight='bold'
        )
        fig.savefig(fig_path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f'📈 Publication plot saved to: {fig_path}')


def main(args=None):
    rclpy.init(args=args)
    node = TrajectoryEvaluatorNode()
    try:
        rclpy.spin(node)
    except BaseException:
        pass
    finally:
        print("\n[Evaluation] Processing collected data and computing ATE / RMSE...")
        try:
            eval_data = node.synchronize_and_evaluate()
            if eval_data is not None:
                node.generate_outputs(eval_data)
        except Exception as e:
            print(f"[Evaluation] Error during metrics generation: {e}")
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except Exception:
                pass


if __name__ == '__main__':
    main()
