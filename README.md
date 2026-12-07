# Estimación de pose de un robot Mecanum con EKF multisensor

Simulación en ROS 2 y Gazebo de un robot omnidireccional de cuatro ruedas Mecanum. Su pose se estima con un filtro de Kalman extendido que fusiona encoders de rueda, IMU y odometría visual planar (VIO). Un controlador predictivo (MPC) sigue trayectorias usando esa estimación, por lo que el error del estimador afecta directamente al seguimiento.

El filtro detecta el deslizamiento comparando las ruedas con la VIO. Mientras las ruedas patinan, deja de usarlas para corregir la velocidad lineal y aumenta el ruido de proceso (Q adaptativa).

## Arquitectura

```
Trayectoria -> MPC (20 Hz) -> /cmd_vel -> controlador de ruedas (50 Hz) -> Gazebo
                 ^                                                          |
                 +------ /odom <- EKF <- encoders, IMU y cámara <-----------+
```

- **EKF** (`vio_odometry.py`): estado `[x, y, θ, vx, vy, ω]`. La predicción a 50 Hz usa el comando del MPC con un modelo de primer orden por eje. Las correcciones son secuenciales, una por sensor: giróscopo (100 Hz), encoders (50 Hz), VIO (~35 Hz) y actualización de velocidad cero con el robot detenido.
- **VIO**: flujo óptico sobre el suelo con una cámara inclinada 45°, asistido por el giróscopo para separar la rotación.
- **Controlador de ruedas** (`mecanum_drive_controller.py`): cinemática inversa y directa. Opcionalmente aplica un modelo de error a la velocidad medida (escala y ondulación de los rodillos).
- **MPC** (`mpc_controller.py`): resuelto con OSQP, con límites de velocidad y aceleración.

## Estructura

```
src/
  my_robot_custom_controller/   EKF, MPC, controlador de ruedas, generador de trayectorias,
                                evaluador de métricas, gráfica en tiempo real y menú de experimentos
  my_robot_normal_bringup/      launch de Gazebo, mundo, puente ROS-Gazebo
  my_robot_normal_description/  modelo URDF del robot, sensores y actuadores
calibracion/                    identificación de τ y calibración de Q y R
run_experiment.sh               ejecución de una corrida completa con evaluación
run_calibration.sh              grabación de datos para calibrar R
killros                         limpieza de procesos de ROS y Gazebo
```

## Requisitos

- Ubuntu 24.04, ROS 2 Jazzy y Gazebo Harmonic (`ros_gz`).
- Python: `numpy`, `scipy`, `opencv-python`, `matplotlib`, `osqp` y `tkinter`, además de `cv_bridge` y `tf2_ros` de ROS.
- `run_experiment.sh` llama a `killros` para limpiar al terminar, así que debe estar en el `PATH`:

```bash
cp killros ~/.local/bin/ && chmod +x ~/.local/bin/killros
```

## Compilación

```bash
cd ~/ros2_ws
colcon build
source install/setup.bash
```

## Ejecución

### Menú de experimentos

```bash
ros2 run my_robot_custom_controller tuning_gui.py --launcher
```

- **Antes de lanzar:** trayectoria, velocidad, sensores, superficie, configuración del filtro y modelo de error de los sensores.
- **Durante la corrida:** iniciar la trayectoria, aplicar fallas y perturbaciones (cámara, sensores, sesgo del giróscopo), ajustar las Q y R del filtro y abrir la gráfica en tiempo real.
- **Registro:** los cambios hechos en vivo se guardan en un CSV junto a los resultados de la corrida.

### Línea de comandos

```bash
./run_experiment.sh -m slalom -s rapida -e all -f nominal
```

| Opción | Valores |
|---|---|
| `-m` | Trayectoria: `spline`, `figure8`, `slalom`, `square`, `circle`, `stations` |
| `-s` | Velocidad: `normal`, `media`, `rapida` o un valor en m/s |
| `-e` | Sensores: `all`, `no_vio`, `no_imu`, `no_wheels` |
| `-f` | Fricción: `nominal` (μ = 1.2), `aceite` (μ = 0.18) o un valor numérico |
| `-p` | Gráfica en tiempo real |
| `--gui` | Abre el menú de ajuste y espera su botón de inicio |

`./run_experiment.sh -h` muestra todas las opciones, incluidas las del modelo de error de los sensores, las de la compensación de la VIO y las de la sintonía del filtro.

### Resultados

Cada corrida guarda en `evaluation_results/` el archivo de datos (`_data.npz`), un reporte con ATE, RMSE y deriva (`_report.md`) y la gráfica de evaluación. Si se usó la gráfica en tiempo real o el menú, también se guardan esa imagen y el registro de cambios.

## Calibración

Los parámetros del filtro se obtuvieron en Gazebo comparando contra la verdad terreno. Los scripts están en `calibracion/`:

| Script | Qué calibra |
|---|---|
| `tau_identification.py` | Constantes de tiempo por eje, con escalones de velocidad y el MPC detenido |
| `q_runs.sh`, `q_recorder.py`, `q_analyze.py` | Ruido de proceso de las velocidades, con y sin deslizamiento |
| `r_runs.sh`, `r_recorder.py`, `r_analyze.py` | Ruido de medición de ruedas y VIO, y umbral del detector de deslizamiento |
| `q_recalc.py`, `q_cal.py` | Q de posición y orientación, recalculando la covarianza fuera de línea sobre corridas grabadas |
| `mu_analyze.py` | Error de las ruedas con el modelo realista, del que sale su R |

Si se modifican las ganancias del motor simulado, hay que volver a identificar las constantes de tiempo y actualizar `ekf_tau_x`, `ekf_tau_y` y `ekf_tau_w` en el launch.
