#!/usr/bin/env python3
"""
Teleoperación por teclado intuitiva para robot omnidireccional Mecanum.
Controles estilo videojuego WASD + QE:
  - W / S : Adelante / Atrás (linear.x)
  - A / D : Desplazamiento Lateral Strafe Izquierda / Derecha (linear.y) [EXCLUSIVO MECANUM]
  - Q / E : Giro sobre su eje Antihorario / Horario (angular.z)
  - Espacio / X : Freno de emergencia
  - + / - : Incrementar / Reducir velocidad lineal
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
import sys
import select
import termios
import tty

msg_help = """
----------------------------------------------------------------
   🎮 TELEOPERACIÓN POR TECLADO PARA ROBOT MECANUM (ROS 2) 🎮
----------------------------------------------------------------
         [Q] Giro Izq         [W] Adelante        [E] Giro Der
         [A] Strafe Izq       [S] Atrás           [D] Strafe Der

  Maniobras Diagonales Holonómicas:
         [7] Diag Adel-Izq    [9] Diag Adel-Der
         [1] Diag Atrás-Izq   [3] Diag Atrás-Der

  Control de velocidad y freno:
         [ESPACIO] o [X]      : Parada en seco / Detener
         [+] o [=]            : Aumentar velocidad (+10%)
         [-] o [_]            : Reducir velocidad (-10%)
         [Ctrl+C]             : Salir
----------------------------------------------------------------
"""

key_bindings = {
    # Directos
    'w': (1.0, 0.0, 0.0),
    's': (-1.0, 0.0, 0.0),
    'a': (0.0, 1.0, 0.0),   # Strafe Left
    'd': (0.0, -1.0, 0.0),  # Strafe Right
    'q': (0.0, 0.0, 1.0),   # Turn CCW
    'e': (0.0, 0.0, -1.0),  # Turn CW
    # Diagonales
    '7': (0.707, 0.707, 0.0),
    '9': (0.707, -0.707, 0.0),
    '1': (-0.707, 0.707, 0.0),
    '3': (-0.707, -0.707, 0.0),
    # Freno
    ' ': (0.0, 0.0, 0.0),
    'x': (0.0, 0.0, 0.0),
}

def get_key(settings):
    tty.setraw(sys.stdin.fileno())
    rlist, _, _ = select.select([sys.stdin], [], [], 0.1)
    if rlist:
        key = sys.stdin.read(1)
    else:
        key = ''
    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
    return key

def main():
    settings = termios.tcgetattr(sys.stdin)
    rclpy.init()
    node = Node('mecanum_teleop_keyboard')
    pub = node.create_publisher(Twist, '/cmd_vel', 10)

    speed = 0.5   # m/s
    turn = 1.0    # rad/s
    x = 0.0
    y = 0.0
    th = 0.0

    print(msg_help)
    print(f"Velocidad lineal actual: {speed:.2f} m/s | Velocidad angular: {turn:.2f} rad/s\n")

    try:
        while rclpy.ok():
            key = get_key(settings)
            if key in key_bindings.keys():
                kx, ky, kth = key_bindings[key]
                x = kx * speed
                y = ky * speed
                th = kth * turn
                twist = Twist()
                twist.linear.x = float(x)
                twist.linear.y = float(y)
                twist.angular.z = float(th)
                pub.publish(twist)
                print(f"\rComando enviado -> vx: {x:+.2f} m/s | vy (strafe): {y:+.2f} m/s | wz: {th:+.2f} rad/s    ", end="", flush=True)
            elif key in ['+', '=']:
                speed = min(1.5, speed + 0.05)
                turn = min(3.0, turn + 0.1)
                print(f"\rVelocidad aumentada -> lineal: {speed:.2f} m/s | giro: {turn:.2f} rad/s    ", end="", flush=True)
            elif key in ['-', '_']:
                speed = max(0.1, speed - 0.05)
                turn = max(0.2, turn - 0.1)
                print(f"\rVelocidad reducida  -> lineal: {speed:.2f} m/s | giro: {turn:.2f} rad/s    ", end="", flush=True)
            elif key == '\x03':  # Ctrl+C
                break

    except Exception as e:
        print(f"\nError: {e}")
    finally:
        twist = Twist()
        pub.publish(twist)
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
        node.destroy_node()
        rclpy.shutdown()
        print("\nTeleoperación finalizada. Robot detenido.")

if __name__ == '__main__':
    main()
