#!/usr/bin/env python3
"""Menú de ajuste en vivo del EKF y del modelo de sensores (sliders e interruptores)."""
import csv
import datetime
import glob
import math
import os
import signal
import shlex
import subprocess
import sys
import time
import threading
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter, parameter_value_to_python
from rclpy.parameter_client import AsyncParameterClient
from std_msgs.msg import Float64MultiArray, Empty, Bool
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy

EKF = 'vio_odometry'
DRIVE = 'mecanum_drive_controller'

FILTER_KNOBS = [
    ('q_v_lin', 'Q vel. lineal', 10.0), ('q_v_ang', 'Q vel. angular', 10.0),
    ('q_v_lin_slip', 'Q lineal (desliz.)', 10.0), ('q_v_ang_slip', 'Q angular (desliz.)', 10.0),
    ('q_pos', 'Q posición', 10.0), ('q_theta', 'Q orientación', 10.0),
    ('wheel_var_v', 'R ruedas v', 10.0), ('wheel_var_omega', 'R ruedas ω', 10.0),
    ('wheel_var_omega_slip', 'R ruedas ω (desliz.)', 10.0), ('vio_var_vx', 'R VIO vx', 10.0),
    ('vio_var_vy', 'R VIO vy', 10.0), ('imu_var_omega', 'R giróscopo', 10.0),
    ('slip_threshold', 'Umbral desliz.', 4.0),
]
ERROR_KNOBS = [
    (EKF, 'gyro_noise_std', 'Ruido giróscopo', 0.0014, 'mag'),
    (EKF, 'gyro_bias', 'Sesgo giróscopo', 4.4e-5, 'mag'),
    (DRIVE, 'wheel_scale_x', 'Escala ruedas x', 0.02, 'scale'),
    (DRIVE, 'wheel_scale_y', 'Escala ruedas y', 0.05, 'scale'),
    (DRIVE, 'roller_ripple', 'Ondulación rodillos', 0.025, 'mag'),
]
SWITCHES = [
    ('adaptive_q', 'Q adaptativa'), ('slip_detection', 'Detección de deslizamiento'),
    ('enable_zupt', 'ZUPT'), ('vio_delay_comp', 'Compensar retraso VIO'), ('vio_rest_gate', 'Compuerta de reposo VIO'),
]
FAULTS = [('enable_wheel_odom', 'Falla de ruedas (encoders)'), ('enable_imu', 'Falla de IMU (giróscopo)'),
          ('enable_vision', 'Falla de VIO (cámara)')]
VIO_SCALE_CAL = 0.9915
ERR_RANGE = 10.0


BG = '#f5f6f8'
TEXT = '#1f2933'
MUTED = '#6b7280'
TRACK = '#d6dbe3'
ACCENT = '#2563eb'
GREEN = '#16a34a'
RED = '#dc2626'
PURPLE = '#7c3aed'
SLATE = '#475569'
DISABLED = '#cbd5e1'
OLD_COLORS = {'#3aa655': GREEN, '#2a6fdb': ACCENT, '#7b3fb5': PURPLE, '#c0392b': RED}


def _darker(color, k=0.85):
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return '#%02x%02x%02x' % (int(r * k), int(g * k), int(b * k))


class RoundButton(tk.Canvas):
    """Botón plano con esquinas redondeadas y efecto al pasar el ratón."""

    def __init__(self, master, text, command, color, state='normal', small=False):
        sc = Knob.SC
        self.font = tkfont.Font(family='Sans', size=9 if small else 10, weight='bold')
        self.padx, self.h = int(16 * sc), int((30 if small else 36) * sc)
        super().__init__(master, height=self.h, width=10, highlightthickness=0, bg=BG, cursor='hand2')
        self.text, self.command, self.color, self.state, self.hover = text, command, color, state, False
        self.bind('<Enter>', lambda e: self._set_hover(True))
        self.bind('<Leave>', lambda e: self._set_hover(False))
        self.bind('<ButtonRelease-1>', lambda e: self.invoke() if 0 <= e.x <= self.winfo_width() and 0 <= e.y <= self.h else None)
        self._resize()

    def _set_hover(self, v):
        self.hover = v
        self.draw()

    def _resize(self):
        tk.Canvas.configure(self, width=self.font.measure(self.text) + 2 * self.padx)
        self.draw()

    def draw(self):
        self.delete('all')
        w, h, r = int(tk.Canvas.cget(self, 'width')), self.h, 8 * Knob.SC
        fill = DISABLED if self.state == 'disabled' else (_darker(self.color) if self.hover else self.color)
        pts = [r, 0, w - r, 0, w, 0, w, r, w, h - r, w, h, w - r, h, r, h, 0, h, 0, h - r, 0, r, 0, 0]
        self.create_polygon(pts, smooth=True, fill=fill, outline='')
        self.create_text(w / 2, h / 2, text=self.text, fill='white', font=self.font)

    def invoke(self):
        if self.state != 'disabled' and self.command:
            self.command()

    def configure(self, cnf=None, **kw):
        if 'text' in kw:
            self.text = kw.pop('text')
        if 'state' in kw:
            self.state = kw.pop('state')
            tk.Canvas.configure(self, cursor='arrow' if self.state == 'disabled' else 'hand2')
        if 'bg' in kw:
            c = kw.pop('bg')
            self.color = OLD_COLORS.get(c, self.color)
        for k in ('fg', 'activebackground', 'disabledforeground'):
            kw.pop(k, None)
        if cnf or kw:
            tk.Canvas.configure(self, cnf, **kw)
        self._resize()

    config = configure

    def cget(self, key):
        if key == 'text':
            return self.text
        if key == 'state':
            return self.state
        return tk.Canvas.cget(self, key)


class ToggleSwitch(tk.Frame):
    """Interruptor tipo switch: píldora con círculo deslizante y su etiqueta."""

    def __init__(self, master, text, var, command):
        super().__init__(master, bg=BG)
        sc = Knob.SC
        self.var, self.command, self.state = var, command, 'normal'
        self.w, self.h = int(36 * sc), int(20 * sc)
        self.cv = tk.Canvas(self, width=self.w, height=self.h, highlightthickness=0, bg=BG, cursor='hand2')
        self.cv.pack(side='left', padx=(0, int(8 * sc)))
        self.lbl = tk.Label(self, text=text, bg=BG, fg=TEXT, font=('Sans', 10), cursor='hand2', anchor='w')
        self.lbl.pack(side='left')
        for w in (self.cv, self.lbl):
            w.bind('<Button-1>', lambda e: self.invoke())
        self.paint()

    def invoke(self):
        if self.state == 'disabled':
            return
        self.var.set(not self.var.get())
        self.paint()
        self.command()

    def paint(self):
        on, off = bool(self.var.get()), self.state == 'disabled'
        track = ('#93c5fd' if on else '#e5e7eb') if off else (ACCENT if on else TRACK)
        w, h = self.w, self.h
        r = h / 2
        self.cv.delete('all')
        self.cv.create_oval(0, 0, h, h, fill=track, outline='')
        self.cv.create_oval(w - h, 0, w, h, fill=track, outline='')
        self.cv.create_rectangle(r, 0, w - r, h, fill=track, outline='')
        cx = w - r if on else r
        self.cv.create_oval(cx - r + 2, 2, cx + r - 2, h - 2, fill='white', outline='')
        self.lbl.configure(fg=MUTED if off else TEXT)

    def configure(self, cnf=None, **kw):
        if 'state' in kw:
            self.state = kw.pop('state')
            self.paint()
        if 'text' in kw:
            self.lbl.configure(text=kw.pop('text'))
        if cnf or kw:
            tk.Frame.configure(self, cnf, **kw)

    config = configure

    def cget(self, key):
        if key == 'state':
            return self.state
        if key == 'text':
            return self.lbl.cget('text')
        return tk.Frame.cget(self, key)


def _stretch(widget):
    """Hace crecer con la ventana las columnas donde hay sliders."""
    for child in widget.winfo_children():
        if isinstance(child, Knob):
            info = child.grid_info()
            if info:
                for c in range(int(info['column']), int(info['column']) + int(info.get('columnspan', 1))):
                    widget.columnconfigure(c, weight=1)
        else:
            _stretch(child)


class Knob(tk.Frame):
    """Slider horizontal: centro = valor calibrado; doble clic vuelve al centro."""
    SC = 1.0

    def __init__(self, master, title, fmt, on_change, log_range=None, lin=None, pos=0.0):
        super().__init__(master, bg=BG)
        sc = Knob.SC
        self.title, self.fmt, self.on_change = title, fmt, on_change
        self.log_range, self.lin = log_range, lin
        self.pos = pos
        self.enabled = True
        self._drag = False
        self.L, self.Hh = int(230 * sc), int(24 * sc)
        tk.Label(self, text=title, width=20, anchor='w', bg=BG, fg=TEXT, font=('Sans', 9, 'bold')).pack(side='left')
        self.val = tk.Label(self, width=19, anchor='w', bg=BG, fg=MUTED, font=('Sans', 9))
        self.val.pack(side='right')
        self.cv = tk.Canvas(self, width=self.L, height=self.Hh, highlightthickness=0, bg=BG, cursor='hand2')
        self.cv.pack(side='left', padx=4, fill='x', expand=True)
        self.cv.bind('<Configure>', self._on_resize)
        self.cv.bind('<ButtonPress-1>', self._press)
        self.cv.bind('<B1-Motion>', self._motion)
        self.cv.bind('<ButtonRelease-1>', self._release)
        self.cv.bind('<Double-Button-1>', lambda e: self.set_pos(self.home(), notify=True))
        self.cv.bind('<Button-4>', lambda e: self._step(0.02))
        self.cv.bind('<Button-5>', lambda e: self._step(-0.02))
        self.draw()

    def _on_resize(self, e):
        if e.width > 40 and e.width != self.L:
            self.L = e.width
            self.draw()

    def home(self):
        return 0.0 if self.lin is None else -1.0

    def factor(self):
        if self.lin is not None:
            lo, hi = self.lin
            return lo + (self.pos + 1.0) / 2.0 * (hi - lo)
        return self.log_range ** self.pos

    def set_pos(self, p, notify=False):
        self.pos = max(-1.0, min(1.0, p))
        self.draw()
        if notify:
            self.on_change(final=True)

    def _x2pos(self, x):
        m = 10 * Knob.SC
        return 2.0 * (x - m) / (self.L - 2 * m) - 1.0

    def _step(self, d):
        if self.enabled:
            self.set_pos(self.pos + d, notify=True)

    def _press(self, e):
        if self.enabled:
            self._drag = True
            self.set_pos(self._x2pos(e.x))
            self.on_change(final=False)

    def _motion(self, e):
        if self._drag:
            self.set_pos(self._x2pos(e.x))
            self.on_change(final=False)

    def _release(self, e):
        if self._drag:
            self._drag = False
            self.on_change(final=True)

    def draw(self):
        sc = Knob.SC
        cv, m, y = self.cv, 10 * sc, self.Hh / 2
        cv.delete('all')
        col = ACCENT if self.enabled else '#b6bdc8'
        x0, x1 = m, self.L - m
        xp = x0 + (self.pos + 1.0) / 2.0 * (x1 - x0)
        xc = (x0 + x1) / 2 if self.lin is None else x0
        cv.create_line(x0, y, x1, y, width=max(3, int(4 * sc)), fill=TRACK, capstyle='round')
        cv.create_line(xc, y, xp, y, width=max(3, int(4 * sc)), fill=col, capstyle='round')
        if self.lin is None:
            cv.create_line(xc, y - 7 * sc, xc, y + 7 * sc, width=2, fill=MUTED)
        r = 8 * sc
        cv.create_oval(xp - r, y - r, xp + r, y + r, fill='#ffffff', outline=col, width=2)
        self.val.configure(text=self.fmt(self).replace('\n', '   '))


class TuningGui(Node):
    def __init__(self):
        super().__init__('tuning_gui', parameter_overrides=[Parameter('use_sim_time', value=True)],
                         cli_args=['--ros-args', '-r', '/clock:=/viz/clock'] if REMOTE else None)
        self.clients_ = {EKF: AsyncParameterClient(self, EKF), DRIVE: AsyncParameterClient(self, DRIVE)}
        self.state = None
        self.cmd_seen = False
        viz = '/viz' if REMOTE else ''
        self.create_subscription(Float64MultiArray, viz + '/ekf/state', self._state_cb, 10)
        self.create_subscription(Twist, viz + '/cmd_vel', self._cmd_cb, 10)
        self.seen = {'wheels': 0.0, 'vio': 0.0}
        self.reset_run()
        self.create_subscription(Twist, viz + '/robot_measured_vel', self._wheel_cb, 10)
        self.create_subscription(Odometry, viz + '/odom/raw_vio', lambda m: self._seen('vio'), 10)
        self.create_subscription(Bool, viz + '/mission_completed', self._mission_cb, 10)
        self.start_pub = None
        self.reset_start()

    def reset_start(self):
        if self.start_pub is not None:
            self.destroy_publisher(self.start_pub)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.start_pub = self.create_publisher(Empty, '/tuning_gui/start', latched)

    def _seen(self, key):
        self.seen[key] = time.monotonic()

    def reset_run(self):
        self.sim_last = None
        self.sim_adv_t = None
        self.cmd_strong_sim = None
        self.wheel_ok = False
        self.mission_done = False

    def _wheel_cb(self, msg):
        self._seen('wheels')
        if self.cmd_strong_sim is not None and abs(msg.linear.x) + abs(msg.linear.y) + abs(msg.angular.z) > WHEEL_MOVING:
            self.wheel_ok = True

    def _mission_cb(self, msg):
        if msg.data:
            self.mission_done = True

    def _cmd_cb(self, msg):
        if abs(msg.linear.x) + abs(msg.linear.y) + abs(msg.angular.z) > 1e-3:
            self.cmd_seen = True
        if self.cmd_strong_sim is None and abs(msg.linear.x) + abs(msg.linear.y) + abs(msg.angular.z) > CMD_STRONG:
            self.cmd_strong_sim = self.sim_now()

    def start(self):
        self.start_pub.publish(Empty())

    def sim_now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _state_cb(self, msg):
        self.state = msg.data
        self.state_t = time.monotonic()
        if self.sim_last is None or msg.data[0] > self.sim_last:
            self.sim_last = msg.data[0]
            self.sim_adv_t = self.state_t

    def get(self, node, names, timeout=10.0):
        c = self.clients_[node]
        if not c.wait_for_services(timeout_sec=timeout):
            return None
        fut = c.get_parameters(names)
        ev = threading.Event()
        fut.add_done_callback(lambda f: ev.set())
        ev.wait(timeout)
        if not fut.done() or fut.result() is None:
            return None
        return {n: parameter_value_to_python(v) for n, v in zip(names, fut.result().values)}

    def set(self, node, name, value):
        c = self.clients_[node]
        if c.services_are_ready():
            c.set_parameters([Parameter(name, value=value)])


TRAJS = [('spline', 'Spline'), ('figure8', 'Figura de 8'), ('slalom', 'Eslalon'), ('square', 'Cuadrado'),
         ('circle', 'Círculo'), ('stations', 'Estaciones')]
SPEEDS = [('rapida', 'Rápida'), ('normal', 'Normal'), ('lenta', 'Lenta')]
SENSORS = [('all', 'Fusión completa (ruedas + IMU + VIO)'), ('no_vio', 'Sin VIO (ruedas + IMU)'),
           ('no_imu', 'Sin IMU (ruedas + VIO)'), ('no_wheels', 'Sin ruedas (IMU + VIO)')]
SURFACES = [('1.2', 'Nominal (μ = 1.2)'), ('0.18', 'Aceite (μ = 0.18)'), ('custom', 'Personalizada')]
START_MIN_SIM = 8.0
CMD_STRONG = 0.3
WHEEL_MOVING = 0.05
STALL_SIM = 0.3
NO_STATE_S = 180.0
NO_MPC_S = 30.0
MAX_RETRIES = 1
START_MAX_WAIT = 60.0
WS = os.environ.get('ROS2_WS', os.path.expanduser('~/ros2_ws'))


def _arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv and sys.argv.index(name) + 1 < len(sys.argv) else default


REMOTE = _arg('--remoto')
HANG_S = 15.0 if REMOTE else 5.0
PLOT_SCALE = float(_arg('--escala-grafica', '1.0'))
VIZ_REMAPS = [x for t in ('/clock', '/odom', '/odom/raw_vio', '/model/my_robot/odometry', '/robot_measured_vel',
                              '/reference_path', '/mission_completed') for x in ('-r', f'{t}:=/viz{t}')] if REMOTE else []
REMOTE_ENV = ('source /opt/ros/jazzy/setup.bash; source ~/ros2_ws/install/setup.bash; '
              'export PATH="$HOME/.local/bin:$PATH"; ')


Q_SETUP = [('q_v_lin', 'Q lineal (tracción)', 0.035, False), ('q_v_ang', 'Q angular (tracción)', 0.02, False),
           ('q_v_lin_slip', 'Q lineal (desliz.)', 2.5, True), ('q_v_ang_slip', 'Q angular (desliz.)', 1.8, True)]
ERR_SETUP = [('gyro_noise', 'Ruido giróscopo', 0.0014, 'rad/s'), ('gyro_bias', 'Sesgo giróscopo', 4.4e-5, 'rad/s'),
             ('scale_x', 'Error escala ruedas x', 0.02, ''), ('scale_y', 'Error escala ruedas y', 0.05, ''),
             ('ripple', 'Ondulación rodillos', 0.025, '')]
R_SETUP = [('vio_var_vx', 'R VIO vx', 0.0009, 0.0009, '--vio-var-vx', True), ('vio_var_vy', 'R VIO vy', 0.0005, 0.0005, '--vio-var-vy', True),
           ('wheel_var_v', 'R ruedas v', 0.0015, 0.0001, '--wheel-var-v', False), ('wheel_var_omega', 'R ruedas ω', 0.0006, 0.0001, '--wheel-var-w', False),
           ('slip_threshold', 'Umbral desliz. [m/s]', 0.15, 0.15, '--slip-thr', True)]
Q_VEL = ('q_v_lin', 'q_v_ang', 'q_v_lin_slip', 'q_v_ang_slip')


class App:
    def __init__(self, node, launcher=False):
        self.node = node
        self.launcher = launcher
        self.proc = None
        self.plot_proc = None
        self.tune = None
        self.cfg = {}
        self.batch = []
        self.batch_done = []
        self.root = tk.Tk()
        self.root.title('Menú del experimento' if launcher else 'Ajuste en vivo del EKF')
        self.ppid = os.getppid()
        self.root.configure(bg=BG)
        st = ttk.Style(self.root)
        st.theme_use('clam')
        st.configure('.', background=BG, foreground=TEXT, font=('Sans', 10))
        st.configure('TLabelframe', background=BG, bordercolor='#dfe3e8', relief='solid', borderwidth=1)
        st.configure('TLabelframe.Label', background=BG, foreground=TEXT, font=('Sans', 10, 'bold'))
        st.configure('TLabel', background=BG)
        st.configure('TRadiobutton', background=BG)
        st.map('TRadiobutton', background=[('active', BG)])
        Knob.SC = max(1.0, float(self.root.tk.call('tk', 'scaling')) / 1.333)
        self.status = tk.StringVar()
        ttk.Label(self.root, textvariable=self.status).pack(fill='x', padx=8, pady=4)
        self._build_bar()
        cols = tk.Frame(self.root, bg=BG)
        cols.pack(fill='both', expand=True, padx=6)
        if launcher:
            self._build_setup(cols)
            self.status.set('Elige la corrida y presiona «Lanzar simulación».')
        else:
            self.status.set('Esperando los nodos vio_odometry y mecanum_drive_controller...')
        self.tune_host = tk.Frame(cols, bg=BG)
        self.tune_host.pack(side='left', fill='both', expand=not launcher, anchor='n')
        if not launcher:
            self.root.after(200, self._connect)
        self.root.after(250, self._tick)

    # ---------------------------------------------------------------- configuración previa
    def _build_setup(self, parent):
        col = tk.Frame(parent, bg=BG)
        col.pack(side='left', fill='both', expand=True, anchor='n', padx=(0, 6))
        self.traj = tk.StringVar(value='Eslalon')
        self.speed = tk.StringVar(value='Rápida')
        self.sens = tk.StringVar(value=SENSORS[0][1])
        self.surf = tk.StringVar(value='1.2')
        self.setup_knobs, self.setup_sw = {}, {}

        f = ttk.LabelFrame(col, text='1. Corrida')
        f.pack(fill='x', pady=3)
        ttk.Label(f, text='Trayectoria').grid(row=0, column=0, sticky='w', padx=6, pady=3)
        self.w_traj = ttk.Combobox(f, textvariable=self.traj, values=[t[1] for t in TRAJS], state='readonly', width=14)
        self.w_traj.grid(row=0, column=1, sticky='w')
        ttk.Label(f, text='Velocidad').grid(row=0, column=2, sticky='w', padx=(14, 6))
        self.w_speed = ttk.Combobox(f, textvariable=self.speed, values=[t[1] for t in SPEEDS], state='readonly', width=9)
        self.w_speed.grid(row=0, column=3, sticky='w')
        ttk.Label(f, text='Sensores').grid(row=1, column=0, sticky='w', padx=6, pady=3)
        self.w_sens = ttk.Combobox(f, textvariable=self.sens, values=[t[1] for t in SENSORS], state='readonly', width=34)
        self.w_sens.grid(row=1, column=1, columnspan=3, sticky='w')
        ttk.Label(f, text='Superficie').grid(row=2, column=0, sticky='w', padx=6, pady=3)
        rf = tk.Frame(f, bg=BG)
        rf.grid(row=2, column=1, columnspan=3, sticky='w')
        self.w_surf = [ttk.Radiobutton(rf, text=lab, value=val, variable=self.surf) for val, lab in SURFACES]
        for w in self.w_surf:
            w.pack(side='left', padx=(0, 8))
        self.mu = Knob(f, 'μ personalizada', lambda k: f'μ = {k.factor():.2f}  lat {0.22 * k.factor():.3f}',
                       lambda final: None, lin=(0.05, 1.5), pos=2.0 * (0.6 - 0.05) / 1.45 - 1.0)
        self.mu.grid(row=3, column=0, columnspan=4, sticky='ew', padx=6)
        self.surf.trace_add('write', lambda *a: self._refresh_setup())
        self.sens.trace_add('write', lambda *a: self._refresh_setup())

        f = ttk.LabelFrame(col, text='2. Filtro (fijo durante la corrida)')
        f.pack(fill='x', pady=3)
        for i, (key, label, val) in enumerate((('adaptive_q', 'Q adaptativa', True), ('slip_detection', 'Detección de deslizamiento', True),
                                               ('enable_zupt', 'ZUPT', True), ('vio_delay_comp', 'Compensar retraso VIO', True),
                                               ('vio_scale', 'Corrección de escala VIO (0.9915)', True),
                                               ('vio_rest_gate', 'Compuerta de reposo VIO', True))):
            var = tk.BooleanVar(value=val)
            w = self._switch(f, label, var, self._refresh_setup, width=32)
            w.grid(row=i // 2, column=i % 2, sticky='w', padx=3, pady=2)
            self.setup_sw[key] = (var, w)
        ttk.Label(f, text='Q de velocidad (centro = calibrado, extremos ×0.1 / ×10):').grid(row=3, column=0, columnspan=2, sticky='w', padx=6, pady=(6, 0))
        for i, (name, label, base, _) in enumerate(Q_SETUP):
            k = Knob(f, label, lambda k, b=base: f'×{k.factor():.2f}   {b * k.factor():.3g}', lambda final: None, log_range=10.0)
            k.grid(row=4 + i, column=0, columnspan=2, sticky='ew', padx=6)
            self.setup_knobs[name] = (k, base)
        ttk.Label(f, text='R de las mediciones y umbral de deslizamiento (centro = calibrado):').grid(row=8, column=0, columnspan=2, sticky='w', padx=6, pady=(6, 0))
        for i, (name, label, real, ideal, _, _) in enumerate(R_SETUP):
            k = Knob(f, label, lambda k, r=real, d=ideal: f'×{k.factor():.2f}   {(r if self.setup_sw.get('real', (tk.BooleanVar(value=True),))[0].get() else d) * k.factor():.3g}',
                     lambda final: None, log_range=10.0)
            k.grid(row=9 + i, column=0, columnspan=2, sticky='ew', padx=6)
            self.setup_knobs[name] = (k, real)

        f = ttk.LabelFrame(col, text='3. Modelo de sensores')
        f.pack(fill='x', pady=3)
        var = tk.BooleanVar(value=True)
        w = self._switch(f, 'Configuración realista (modelo de error calibrado)', var, self._refresh_setup, width=46)
        w.grid(row=0, column=0, sticky='w', padx=3, pady=2)
        self.setup_sw['real'] = (var, w)
        for i, (name, label, ref, unit) in enumerate(ERR_SETUP):
            k = Knob(f, label, lambda k, r=ref, u=unit: f'×{k.factor():.2f}   {r * k.factor():.3g} {u}', lambda final: None, log_range=ERR_RANGE)
            k.grid(row=1 + i, column=0, sticky='ew', padx=6)
            self.setup_knobs[name] = (k, ref)

        bf = tk.Frame(col, bg=BG)
        bf.pack(fill='x', pady=6)
        self.launch_btn = RoundButton(bf, 'Lanzar simulación', self._launch, ACCENT)
        self.launch_btn.pack(side='left')
        self.batch_btn = RoundButton(bf, 'Correr las 6 trayectorias', self._run_all, PURPLE)
        self.batch_btn.pack(side='left', padx=(10, 0))
        self.stop_btn = RoundButton(bf, 'Detener', self._stop, RED, state='disabled')
        self.stop_btn.pack(side='left', padx=10)
        _stretch(col)
        self._refresh_setup()

    def _sw(self, key):
        return self.setup_sw[key][0].get()

    def _refresh_setup(self):
        idle = self.proc is None and not self.batch
        vio = not self.sens.get().startswith('Sin VIO')
        for w in (self.w_traj, self.w_speed, self.w_sens):
            w.configure(state='readonly' if idle else 'disabled')
        for w in self.w_surf:
            w.configure(state='normal' if idle else 'disabled')
        for key, (var, w) in self.setup_sw.items():
            needs_vio = key in ('slip_detection', 'vio_delay_comp', 'vio_scale', 'vio_rest_gate')
            w.configure(state='normal' if idle and (vio or not needs_vio) else 'disabled')
        self.mu.enabled = idle and self.surf.get() == 'custom'
        self.mu.draw()
        for name, label, base, slip in Q_SETUP:
            k = self.setup_knobs[name][0]
            k.enabled = idle and (not slip or (self._sw('adaptive_q') and vio and self._sw('slip_detection')))
            k.draw()
        for name, *_ in ERR_SETUP:
            k = self.setup_knobs[name][0]
            k.enabled = idle and self._sw('real')
            k.draw()
        for name, *_, needs_vio in R_SETUP:
            k = self.setup_knobs[name][0]
            k.enabled = idle and (vio or not needs_vio)
            k.draw()
        self.launch_btn.configure(state='normal' if idle else 'disabled', bg='#2a6fdb' if idle else '#9e9e9e')
        self.batch_btn.configure(state='normal' if idle else 'disabled', bg='#7b3fb5' if idle else '#9e9e9e')
        self.stop_btn.configure(state='disabled' if idle else 'normal', bg='#9e9e9e' if idle else '#c0392b')

    def _setup_state(self, enabled):
        self._refresh_setup()

    def _run_all(self):
        self.retries = {}
        self.in_batch = True
        self.batch_cancelled = False
        self.batch = [t[1] for t in TRAJS]
        self.batch_done = []
        self._launch(self.batch.pop(0))

    def _launch(self, traj=None, retry=False):
        if not retry and not getattr(self, 'in_batch', False):
            self.retries = {}
        self.abort_reason = None
        self.stopping = False
        traj = traj or self.traj.get()
        code = lambda lst, lab: next(c for c, l in lst if l == lab)
        val = lambda n: self.setup_knobs[n][1] * self.setup_knobs[n][0].factor()
        g = lambda v: f'{v:.6g}'
        sens = code(SENSORS, self.sens.get())
        vio = sens != 'no_vio'
        adaptive = self._sw('adaptive_q') and vio and self._sw('slip_detection')
        mu = f'{self.mu.factor():.2f}' if self.surf.get() == 'custom' else self.surf.get()
        ql, qa = val('q_v_lin'), val('q_v_ang')
        qls, qas = (val('q_v_lin_slip'), val('q_v_ang_slip')) if adaptive else (ql, qa)
        args = ['-s', code(SPEEDS, self.speed.get()), '-m', code(TRAJS, traj), '-e', sens, '-f', mu, '--wait-menu',
                '--q-lin', g(ql), '--q-ang', g(qa), '--q-lin-slip', g(qls), '--q-ang-slip', g(qas)]
        if not self._sw('enable_zupt'):
            args += ['--no-zupt']
        if vio and self._sw('vio_delay_comp'):
            args += ['--vio-delay-comp']
        if vio and self._sw('vio_scale'):
            args += ['--vio-scale', '0.9915']
        if self._sw('real'):
            args += ['--no-imu-yaw', '--cam-height', '0.353',
                     '--gyro-noise', g(val('gyro_noise')), '--gyro-bias', g(val('gyro_bias')),
                     '--wheel-scale-x', g(1.0 + val('scale_x')), '--wheel-scale-y', g(1.0 + val('scale_y')),
                     '--roller-ripple', g(val('ripple'))]
        for name, label, real, ideal, flag, _ in R_SETUP:
            args += [flag, g((real if self._sw('real') else ideal) * self.setup_knobs[name][0].factor())]
        self.cfg = {'sens': sens, 'adaptive_q': adaptive, 'slip_detection': vio and self._sw('slip_detection'),
                    'vio_rest_gate': self._sw('vio_rest_gate'),
                    'resumen': f"{traj}, {self.speed.get().lower()}, μ = {mu}, {self.sens.get().split(' (')[0].lower()}, "
                               f"Q adaptativa {'sí' if adaptive else 'no'}, {'realista' if self._sw('real') else 'ideal'}" +
                               ''.join(f", {label} ×{self.setup_knobs[name][0].factor():.2f}" for name, label, *_ in R_SETUP
                                       if abs(self.setup_knobs[name][0].factor() - 1) > 1e-3)}
        self.launch_time = time.time()
        self.launch_mono = time.monotonic()
        self.node.reset_run()
        if REMOTE:
            args += ['--headless', '--viz-relay']
            own_ip = subprocess.run(['tailscale', 'ip', '-4'], capture_output=True, text=True).stdout.split()
            remote_cmd = (REMOTE_ENV + (f'export ROS_STATIC_PEERS={own_ip[0]}; ' if own_ip else '') +
                          'pkill -TERM -f "[r]un_experiment.sh"; '
                          'for i in $(seq 1 30); do pgrep -f "[r]un_experiment.sh" > /dev/null || break; sleep 1; done; '
                          'pkill -9 -f "[r]un_experiment.sh"; killros > /dev/null 2>&1; sleep 2; cd ~/ros2_ws && '
                          f'R=run_experiment; ( nohup env --default-signal=INT ./$R.sh {shlex.join(args)} > ~/corrida_menu.log 2>&1 & echo $! > ~/corrida_menu.pid ); '
                          'sleep 1; tail --pid=$(cat ~/corrida_menu.pid) -n +1 -f ~/corrida_menu.log')
            print(f'Lanzando en {REMOTE}: run_experiment.sh ' + ' '.join(args), flush=True)
            self.proc = subprocess.Popen(['ssh', REMOTE, remote_cmd], start_new_session=True)
        else:
            print('Lanzando: run_experiment.sh ' + ' '.join(args), flush=True)
            self.proc = subprocess.Popen(['bash', os.path.join(WS, 'run_experiment.sh')] + args, cwd=WS, start_new_session=True)
        self.current_traj = traj
        self._refresh_setup()
        if self.plot_on.get():
            self._plot(True)
        self.status.set(self._batch_tag() + 'Levantando Gazebo y los nodos' + (f' en {REMOTE}' if REMOTE else '') + '... (puede tardar ~30 s)')
        self.root.after(3000, self._connect)

    def _batch_tag(self):
        if not self.batch and not self.batch_done and not getattr(self, 'in_batch', False):
            return ''
        n = len([d for d in self.batch_done if not d.endswith('se reintenta')]) + 1
        retry = ' [reintento]' if self.batch_done and self.batch_done[-1].endswith('se reintenta') else ''
        return f'Lote {n}/{n + len(self.batch)} ({self.current_traj}){retry}: '

    def _stop(self):
        if self.batch:
            self.batch = []
            self.batch_cancelled = True
        self._kill_run()

    def _kill_run(self):
        self.stopping = True
        if self.proc and self.proc.poll() is None:
            if REMOTE:
                threading.Thread(target=subprocess.run, args=(['ssh', REMOTE, 'pkill -TERM -f "[r]un_experiment.sh"'],),
                                 daemon=True).start()
            else:
                try:
                    os.killpg(self.proc.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
            self.status.set('Deteniendo la corrida...')

    def _fetch_results(self):
        since = int(getattr(self, 'launch_time', time.time())) - 120
        find = (f"find ~/ros2_ws/evaluation_results -maxdepth 1 -name '*_data.npz' -newermt @{since} "
                "-printf '%T@ %p\\n' | sort -n | tail -1 | cut -d' ' -f2")
        out = subprocess.run(['ssh', REMOTE, find], capture_output=True, text=True, timeout=30).stdout.strip()
        if not out:
            return None
        prefix = out[:-len('_data.npz')]
        dst = os.path.join(WS, 'evaluation_results')
        os.makedirs(dst, exist_ok=True)
        subprocess.run(['scp', '-q', f'{REMOTE}:{prefix}_*', dst], timeout=120)
        return os.path.basename(prefix)

    def _run_finished(self):
        code = self.proc.returncode
        self.proc = None
        fetched = None
        if REMOTE:
            self.status.set('Corrida terminada. Copiando resultados desde la PC...')
            self.root.update()
            try:
                fetched = self._fetch_results()
            except Exception as e:
                print(f'No se pudieron copiar los resultados: {e}', flush=True)
        self._log_close(rename_after=getattr(self, 'launch_time', None))
        reason = getattr(self, 'abort_reason', None)
        if reason:
            marked = self._mark_aborted(fetched)
            if marked:
                fetched = marked
        self._plot(False, remember=False)
        if self.tune is not None:
            self.tune.destroy()
            self.tune = None
            self.tune_host.pack_configure(expand=False)
        self.node.state = None
        self.node.state_t = None
        self.node.cmd_seen = False
        self.node.reset_run()
        self.node.reset_start()
        self._started = False
        self.start_btn.configure(text='▶  Iniciar trayectoria (MPC)', state='disabled', bg='#9e9e9e')
        self.live.set('')
        where = os.path.join(WS, 'evaluation_results')
        retry = False
        if reason:
            n = self.retries.get(self.current_traj, 0)
            retry = n < MAX_RETRIES and not getattr(self, 'batch_cancelled', False)
            self.retries[self.current_traj] = n + 1
            fetched = f"ABORTADA ({reason})" + (', se reintenta' if retry else ', sin más reintentos')
        if retry and not getattr(self, 'in_batch', False):
            self._setup_state(True)
            self.status.set(f'{self.current_traj}: {fetched}. Relanzando la misma corrida...')
            traj = self.current_traj
            self.root.after(3000, lambda: self._launch(traj, retry=True))
            return
        if getattr(self, 'in_batch', False):
            if retry:
                self.batch.insert(0, self.current_traj)
            self.batch_done.append(f"{self.current_traj}: {fetched or 'sin resultados'}")
            if self.batch:
                done = len([d for d in self.batch_done if not d.endswith('se reintenta')])
                self.status.set(f'{done} de {done + len(self.batch) - retry} corridas terminadas. Lanzando la siguiente...')
                self.root.after(3000, lambda: self._launch(self.batch.pop(0)))
                return
            self.in_batch = False
            print('--- lote terminado ---\n' + '\n'.join(self.batch_done), flush=True)
            cancelled = ' (detenido)' if getattr(self, 'batch_cancelled', False) else ''
            self.batch_cancelled = False
            self._setup_state(True)
            self.status.set(f'Lote terminado{cancelled}: {len(self.batch_done)} corridas. Resultados en {where}.')
            self.batch_done = []
            return
        self._setup_state(True)
        if reason:
            self.status.set(f'{self.current_traj}: {fetched}. Revisa Gazebo y vuelve a lanzar.')
            return
        extra = f' Resultados copiados: {fetched}.' if fetched else ''
        self.status.set(f'Corrida terminada (código {code}).{extra} Carpeta: {where}. Configura y lanza otra.')

    # ---------------------------------------------------------------- conexión
    def _connect(self):
        self._loaded = False
        threading.Thread(target=self._load, daemon=True).start()
        self._poll()

    def _poll(self):
        if self.launcher and self.proc is None:
            return
        if self._loaded:
            self._build()
        else:
            self.root.after(200, self._poll)

    def _load(self):
        names_ekf = [k[0] for k in FILTER_KNOBS] + [s[0] for s in SWITCHES] + [f[0] for f in FAULTS] + \
                    ['gyro_noise_std', 'gyro_bias', 'vio_scale', 'image_noise_std', 'image_drop_prob', 'camera_off']
        deadline = time.monotonic() + (150.0 if self.launcher else 60.0)
        self.ekf0 = None
        while self.ekf0 is None and time.monotonic() < deadline:
            if self.launcher and self.proc is None:
                break
            self.ekf0 = self.node.get(EKF, names_ekf, timeout=5.0)
        self.drive0 = None
        for _ in range(3):
            self.drive0 = self.node.get(DRIVE, ['wheel_scale_x', 'wheel_scale_y', 'roller_ripple'], timeout=5.0)
            if self.drive0 is not None:
                break
        self._loaded = True

    def _send(self, node, name, value, kind='sintonía'):
        self.node.set(node, name, value)
        self._log(kind, node, name, value)

    def _log_open(self):
        self._log_close()
        os.makedirs(os.path.join(WS, 'evaluation_results'), exist_ok=True)
        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        self.log_path = os.path.join(WS, 'evaluation_results', f'cambios_en_vivo_{stamp}.csv')
        self.log_file = open(self.log_path, 'w', newline='', encoding='utf-8')
        self.log_file.write(f"# corrida: {self.cfg.get('resumen', 'lanzada desde el launch')}\n")
        self.log_csv = csv.writer(self.log_file)
        self.log_csv.writerow(['hora', 't_sim_s', 't_mision_s', 'tipo', 'nodo', 'parametro', 'valor'])
        self.log_file.flush()
        self.t0_sim = None

    def _log(self, kind, node, name, value):
        if getattr(self, 'log_file', None) is None:
            return
        ts = self.node.sim_now()
        tm = '' if self.t0_sim is None else f'{ts - self.t0_sim:.2f}'
        val = f'{value:.6g}' if isinstance(value, float) else str(value)
        self.log_csv.writerow([datetime.datetime.now().strftime('%H:%M:%S'), f'{ts:.2f}', tm, kind, node, name, val])
        self.log_file.flush()

    def _log_close(self, rename_after=None):
        if getattr(self, 'log_file', None) is None:
            return
        self.log_file.close()
        self.log_file = None
        if rename_after is not None:
            runs = [f for f in glob.glob(os.path.join(WS, 'evaluation_results', '*_data.npz')) if os.path.getmtime(f) >= rename_after]
            if runs:
                dst = max(runs, key=os.path.getmtime)[:-len('_data.npz')] + '_cambios_en_vivo.csv'
                os.replace(self.log_path, dst)
                self.log_path = dst

    def _build(self):
        if self.ekf0 is None:
            self.status.set('No se encontró el nodo vio_odometry (¿configuración sin VIO o Gazebo no arrancó?).')
            return
        if self.launcher:
            self._log_open()
            for name in ('adaptive_q', 'slip_detection', 'vio_rest_gate'):
                self._send(EKF, name, bool(self.cfg[name]), 'configuración')
                self.ekf0[name] = bool(self.cfg[name])
            if getattr(self, 'in_batch', False):
                self.status.set(self._batch_tag() + f"{self.cfg['resumen']}. Iniciando la trayectoria...")
                self.ready_since = time.monotonic()
                self.root.after(250, self._start_when_ready)
                return
            self.status.set(f"Listo: {self.cfg['resumen']}. Presiona ▶ para iniciar la trayectoria.")
        else:
            self.status.set('Conectado. Sliders: doble clic = valor calibrado (marca central). Presiona ▶ para iniciar la trayectoria.')
            self._log_open()
        if self.tune is not None:
            self.tune.destroy()
        body = self.tune = tk.Frame(self.tune_host, bg=BG)
        body.pack(fill='both', expand=True)
        self.tune_host.pack_configure(expand=True)
        self.knobs = []
        self.dmap = {}
        self.err_knobs = []
        ncol = 1 if self.launcher else 2

        f = ttk.LabelFrame(body, text='Perturbaciones y fallas (sí tienen sentido en vivo)')
        f.grid(row=0, column=0, sticky='nsew', padx=4, pady=4)
        r = 0
        self.cam_off = tk.BooleanVar(value=bool(self.ekf0['camera_off']))
        self.w_cam = self._switch(f, 'Apagar cámara', self.cam_off,
                                  lambda: self._send(EKF, 'camera_off', bool(self.cam_off.get()), 'perturbación'), width=30)
        self.w_cam.grid(row=r, column=0, sticky='w', pady=2)
        self.faults = {}
        for i, (name, label) in enumerate(FAULTS):
            var = tk.BooleanVar(value=False)
            w = self._switch(f, label, var, lambda name=name, var=var: self._send(EKF, name, not var.get(), 'perturbación'), width=30)
            w.grid(row=r + 1 + i // 2, column=i % 2, sticky='w', pady=2, padx=(0, 4))
            if not bool(self.ekf0[name]):
                w.configure(state='disabled')
            self.faults[name] = var
        r += 3
        for i, (name, label, hi, fmtv) in enumerate((('image_drop_prob', 'Pérdida de fotogramas', 0.9, lambda v: f'{100 * v:.0f} %'),
                                                    ('image_noise_std', 'Ruido de imagen', 40.0, lambda v: f'{v:.1f} niveles ⚠'))):
            v0 = float(self.ekf0[name])

            def change(final, name=name):
                if final:
                    self._send(EKF, name, float(self.dmap[name].factor()), 'perturbación')
            k = Knob(f, label, lambda k, fmtv=fmtv: fmtv(k.factor()), change, lin=(0.0, hi), pos=2.0 * v0 / hi - 1.0)
            k.grid(row=r + i, column=0, columnspan=2, sticky='ew', pady=1)
            self.knobs.append(k)
            self.dmap[name] = k
        bias0 = float(self.ekf0['gyro_bias'])

        def bias_change(final):
            if final:
                self._send(EKF, 'gyro_bias', bias0 + self.dmap['bias_extra'].factor(), 'perturbación')
        k = Knob(f, 'Salto sesgo giro', lambda k: f'+{k.factor():.4f} ({math.degrees(k.factor()) * 3600:.0f}°/h)',
                 bias_change, lin=(0.0, 0.005), pos=-1.0)
        k.grid(row=r + 2, column=0, columnspan=2, sticky='ew', pady=1)
        self.knobs.append(k)
        self.dmap['bias_extra'] = k
        if not bool(self.ekf0['enable_imu']):
            k.enabled = False
            k.draw()
        ttk.Label(f, text='⚠ El ruido de imagen satura el nodo (un solo hilo): solo para pruebas cualitativas.',
                  foreground='#b45309').grid(row=r + 3, column=0, columnspan=2, sticky='w')

        f = ttk.LabelFrame(body, text='Sintonía exploratoria — cambiarla invalida la corrida como resultado')
        f.grid(row=1, column=0, sticky='nsew', padx=4, pady=4)
        for i, (name, label, rng) in enumerate(FILTER_KNOBS):
            base = float(self.ekf0[name])

            def change(final, name=name, base=base):
                k = self.kmap[name]
                if final:
                    self._send(EKF, name, base * k.factor(), 'sintonía')
            k = Knob(f, label, lambda k, b=base: f'×{k.factor():.2f}\n{b * k.factor():.3g}', change, log_range=rng)
            k.grid(row=i // ncol, column=i % ncol, sticky='ew', padx=6, pady=1)
            self.knobs.append(k)
        self.kmap = {name: k for (name, _, _), k in zip(FILTER_KNOBS, self.knobs[-len(FILTER_KNOBS):])}
        self.q_note = tk.StringVar()
        ttk.Label(f, textvariable=self.q_note, foreground='#b45309').grid(row=len(FILTER_KNOBS), column=0, columnspan=2, sticky='w', padx=6)
        self._lock_q(bool(self.ekf0['adaptive_q']))

        if not self.launcher:
            self._build_embedded_extras(body)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)
        _stretch(body)
        self.start_btn.configure(state='normal', bg='#3aa655')
        for b in self.tune_btns:
            b.configure(state='normal')

    def _lock_q(self, adaptive):
        for name in Q_VEL:
            k = self.kmap[name]
            k.enabled = (not adaptive) and name in ('q_v_lin', 'q_v_ang')
            k.draw()
        self.q_note.set('Q de velocidad bloqueadas: la Q adaptativa conmuta sus valores (se fijan en el menú inicial).' if adaptive
                        else 'Q adaptativa apagada: Q de velocidad fija, ajustable aquí (las de deslizamiento no se usan).')

    def _build_embedded_extras(self, body):
        f = ttk.LabelFrame(body, text='Errores de los sensores (configuración del robot) — centro = modelo realista')
        f.grid(row=0, column=1, sticky='nsew', padx=4, pady=4)
        launched = dict(self.ekf0)
        if self.drive0:
            launched.update(self.drive0)
        err_on = any((abs(launched.get(n, 0.0) - (1.0 if kind == 'scale' else 0.0)) > 1e-12)
                     for _, n, _, _, kind in ERROR_KNOBS if n in launched)
        self.err_on = tk.BooleanVar(value=err_on)
        self.err_knobs = []
        for i, (node, name, label, ref, kind) in enumerate(ERROR_KNOBS):
            cur = launched.get(name)
            mag = None if cur is None else (cur - 1.0 if kind == 'scale' else cur)
            pos = math.log(mag / ref, ERR_RANGE) if mag and mag > 0 else 0.0

            def value(k, ref=ref, kind=kind):
                m = ref * k.factor() if self.err_on.get() else 0.0
                return 1.0 + m if kind == 'scale' else m

            def change(final, node=node, name=name, value=value):
                if final:
                    self._send(node, name, value(self.emap[name]), 'configuración en vivo')
            fmt = (lambda k, kind=kind, value=value: f'×{k.factor():.2f}\n{value(k) - (1.0 if kind == "scale" else 0.0):.3g}')
            k = Knob(f, label, fmt, change, log_range=ERR_RANGE, pos=pos)
            k.enabled = (cur is not None)
            k.grid(row=i, column=0, sticky='ew', pady=1)
            self.err_knobs.append((node, name, k))
        self.emap = {name: k for _, name, k in self.err_knobs}

        def toggle_err():
            for node, name, k in self.err_knobs:
                if k.enabled:
                    k.on_change(final=True)
                    k.draw()
        self._switch(f, 'Modelo de error de sensores', self.err_on, toggle_err).grid(row=len(ERROR_KNOBS), column=0, sticky='w', pady=4)

        f = ttk.LabelFrame(body, text='Capacidades del filtro (configuración)')
        f.grid(row=1, column=1, sticky='nsew', padx=4, pady=4)
        for i, (name, label) in enumerate(SWITCHES):
            var = tk.BooleanVar(value=bool(self.ekf0[name]))

            def cb(name=name, var=var):
                self._send(EKF, name, bool(var.get()), 'configuración en vivo')
                if name == 'adaptive_q':
                    self._lock_q(bool(var.get()))
            self._switch(f, label, var, cb).grid(row=i, column=0, sticky='w', pady=2)
        self.scale_on = tk.BooleanVar(value=abs(float(self.ekf0['vio_scale']) - 1.0) > 1e-9)
        cal = float(self.ekf0['vio_scale']) if self.scale_on.get() else VIO_SCALE_CAL
        self._switch(f, f'Corrección de escala VIO ({cal:.4f})', self.scale_on,
                     lambda: self._send(EKF, 'vio_scale', cal if self.scale_on.get() else 1.0, 'configuración en vivo')).grid(row=len(SWITCHES), column=0, sticky='w', pady=2)

    def _build_bar(self):
        bar = tk.Frame(self.root, bg=BG)
        bar.pack(fill='x', side='bottom', padx=8, pady=6)
        self.start_btn = RoundButton(bar, '▶  Iniciar trayectoria (MPC)', self._start, GREEN, state='disabled')
        self.start_btn.pack(side='left', padx=(0, 10))
        self.plot_on = tk.BooleanVar(value=self.launcher)
        self._switch(bar, 'Gráfica en tiempo real', self.plot_on, lambda: self._plot(self.plot_on.get()), width=22).pack(side='left', padx=(0, 10))
        self.tune_btns = [RoundButton(bar, 'Todo al valor calibrado', self._reset, SLATE, state='disabled', small=True),
                          RoundButton(bar, 'Imprimir valores', self._print, SLATE, state='disabled', small=True)]
        for b in self.tune_btns:
            b.pack(side='left', padx=(0, 6))
        self.live = tk.StringVar(value='')
        ttk.Label(bar, textvariable=self.live, font=('Sans', 9, 'bold')).pack(side='right')

    def _plot(self, on, remember=True):
        if on and (self.plot_proc is None or self.plot_proc.poll() is not None):
            plotter = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'live_trajectory_plotter.py')
            self.plot_proc = subprocess.Popen(['python3', plotter, '--ros-args', '-p', 'update_hz:=10.0', '-p', 'view_span:=24.0',
                                               '-p', 'use_sim_time:=true', '-p', f'scale:={PLOT_SCALE}'] + VIZ_REMAPS,
                                              start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif not on and self.plot_proc is not None:
            if self.plot_proc.poll() is None:
                try:
                    os.killpg(self.plot_proc.pid, signal.SIGINT)
                    self.plot_proc.wait(timeout=3)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    try:
                        os.killpg(self.plot_proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            self.plot_proc = None
        if remember and hasattr(self, 'plot_on') and self.plot_on.get() != on:
            self.plot_on.set(on)
            self._plot_paint()

    def _switch(self, master, text, var, cmd, width=30):
        sw = ToggleSwitch(master, text, var, cmd)
        self._painters = getattr(self, '_painters', []) + [sw.paint]
        if text == 'Gráfica en tiempo real':
            self._plot_paint = sw.paint
        return sw

    def _build_repaint(self):
        alive = []
        for paint in getattr(self, '_painters', []):
            try:
                paint()
                alive.append(paint)
            except tk.TclError:
                pass
        self._painters = alive

    def _start_when_ready(self):
        if self.proc is None or not getattr(self, 'in_batch', False) or self.batch_cancelled:
            return
        now = time.monotonic()
        need = [k for k, skip in (('wheels', 'no_wheels'), ('vio', 'no_vio')) if self.cfg.get('sens') != skip]
        fresh = all(now - self.node.seen[k] < 0.5 for k in need)
        waited = now - self.ready_since
        st = self.node.state
        sim_t = st[0] if st is not None and now - self.node.state_t < 0.5 else 0.0
        if (sim_t >= START_MIN_SIM and fresh) or waited > START_MAX_WAIT:
            if waited > START_MAX_WAIT:
                print('Aviso: arranque sin confirmar los sensores (tiempo de espera agotado).', flush=True)
            self.root.after(1000, self._start)
            return
        self.status.set(self._batch_tag() + f"{self.cfg['resumen']}. Esperando a que la simulación esté lista "
                        f"(t = {sim_t:.1f} s)...")
        self.root.after(250, self._start_when_ready)

    def _start(self):
        self.node.start()
        self.start_t = time.monotonic()
        self.t0_sim = self.node.sim_now()
        self._log('evento', '-', 'inicio_trayectoria', '')
        self.start_btn.configure(text='⏳  Esperando al MPC...', state='disabled', bg='#9e9e9e')
        self._started = True

    def _reset(self):
        for k in self.knobs:
            if k.enabled:
                k.set_pos(k.home(), notify=True)
        for name, var in self.faults.items():
            if var.get():
                var.set(False)
                self._send(EKF, name, True, 'perturbación')
        if self.cam_off.get():
            self.cam_off.set(False)
            self._send(EKF, 'camera_off', False, 'perturbación')
        self._build_repaint()
        for _, _, k in self.err_knobs:
            if k.enabled:
                k.set_pos(0.0, notify=True)

    def _print(self):
        lines = [f'{n} = {self.ekf0[n] * self.kmap[n].factor():.4g}' for n, _, _ in FILTER_KNOBS]
        lines += [f'{name} = {k.fmt(k)}' for _, name, k in self.err_knobs]
        lines += [f'{n} = {self.dmap[n].factor():.3g}' for n in self.dmap]
        lines += [f'{n} (falla) = {v.get()}' for n, v in self.faults.items()] + [f'camera_off = {self.cam_off.get()}']
        if getattr(self, 'log_path', None):
            lines += [f'registro de cambios: {self.log_path}']
        print('\n'.join(['--- valores actuales del menú ---'] + lines), flush=True)

    def close(self):
        self._log_close()
        self._plot(False)
        if self.proc and self.proc.poll() is None:
            self._stop()
        self.root.destroy()

    def _check_run(self):
        n, now = self.node, time.monotonic()
        if n.mission_done or getattr(self, 'stopping', False):
            return None
        if n.state is None:
            if now - getattr(self, 'launch_mono', now) > NO_STATE_S:
                return 'Gazebo o el EKF no arrancaron (no llega el estado del EKF)'
            return None
        if n.sim_adv_t is not None and now - n.sim_adv_t > HANG_S:
            return 'la simulación se congeló (el tiempo de simulación no avanza)'
        if getattr(self, '_started', False) and not n.cmd_seen and now - getattr(self, 'start_t', now) > NO_MPC_S:
            return 'el MPC no arrancó (no hay /cmd_vel después de ▶)'
        if n.cmd_strong_sim is not None and not n.wheel_ok and self.cfg.get('sens') != 'no_wheels' \
                and n.sim_now() - n.cmd_strong_sim > STALL_SIM:
            return 'las ruedas no respondieron al comando inicial (atasco al arrancar)'
        return None

    def _abort(self, reason):
        self.abort_reason = reason
        print(f'Corrida abortada: {reason}.', flush=True)
        self._log('evento', '-', 'corrida_abortada', reason)
        self.status.set(self._batch_tag() + f'Abortando: {reason}...')
        self._kill_run()

    def _mark_aborted(self, fetched):
        since = getattr(self, 'launch_time', time.time()) - 10

        def saved_at(f):
            try:
                return datetime.datetime.strptime('_'.join(os.path.basename(f).split('_')[-3:-1]), '%Y%m%d_%H%M%S').timestamp()
            except ValueError:
                return 0.0
        folder = os.path.join(WS, 'evaluation_results')
        runs = [os.path.join(folder, fetched + '_data.npz')] if fetched else glob.glob(os.path.join(folder, '*_data.npz'))
        runs = [f for f in runs if os.path.exists(f) and saved_at(f) >= since]
        if not runs:
            return None
        prefix = max(runs, key=os.path.getmtime)[:-len('_data.npz')]
        name = os.path.basename(prefix)
        for f in glob.glob(prefix + '_*'):
            if '_abortada_' not in f:
                os.replace(f, prefix + '_abortada' + f[len(prefix):])
        if REMOTE:
            cmd = (f'cd ~/ros2_ws/evaluation_results && for f in {shlex.quote(name)}_*; do '
                   f'case "$f" in *_abortada_*) ;; *) mv "$f" "{name}_abortada_${{f#{name}_}}";; esac; done')
            try:
                subprocess.run(['ssh', REMOTE, cmd], timeout=30)
            except Exception as e:
                print(f'No se pudieron marcar los archivos en la PC: {e}', flush=True)
        return name + '_abortada'

    def _tick(self):
        if self.launcher:
            if self.proc is not None and self.proc.poll() is not None:
                self._run_finished()
            elif self.proc is not None and not getattr(self, 'abort_reason', None):
                reason = self._check_run()
                if reason:
                    self._abort(reason)
        else:
            last = getattr(self.node, 'state_t', None)
            if os.getppid() != self.ppid or (last is not None and time.monotonic() - last > 10.0):
                self.close()
                return
        if getattr(self, '_started', False) and self.node.cmd_seen:
            self.start_btn.configure(text='●  MPC en marcha', bg='#2a6fdb')
        st = self.node.state
        if st is not None and len(st) >= 44:
            slip = 'DESLIZAMIENTO' if st[43] > 0.5 else 'tracción'
            sth = math.degrees(math.sqrt(max(st[7 + 14], 0.0)))
            sp = math.sqrt(max(st[7] + st[7 + 7], 0.0))
            self.live.set(f'{slip}   σθ = {sth:.2f}°   σp = {sp:.3f} m')
        self.root.after(250, self._tick)


def main():
    rclpy.init()
    node = TuningGui()
    th = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    th.start()
    app = App(node, launcher='--launcher' in sys.argv)
    app.root.protocol('WM_DELETE_WINDOW', app.close)
    signal.signal(signal.SIGINT, lambda *a: app.close())
    signal.signal(signal.SIGTERM, lambda *a: app.close())
    try:
        app.root.mainloop()
    finally:
        if rclpy.ok():
            rclpy.try_shutdown()
        th.join(timeout=2.0)
        os._exit(0)


if __name__ == '__main__':
    main()
