#!/usr/bin/env bash
# ==============================================================================
# Script Automatizado de Calibración Experimental de Ruido de Sensores (R)
# Robot Mecanum: IMU + Encoders + Odometría Visual (VIO) vs Ground Truth
# ==============================================================================
set -e

WORKSPACE_DIR="/home/mfederi/ros2_ws"
RESULTS_DIR="$WORKSPACE_DIR/evaluation_results"
mkdir -p "$RESULTS_DIR"

DURATION=45
SPEED="normal"
MU=1.2

show_help() {
    echo "=================================================================="
    echo "🔬 SCRIPT AUTOMATIZADO DE CALIBRACIÓN DE COVARIANZAS (MATRIZ R)"
    echo "=================================================================="
    echo "Uso: $0 [opciones]"
    echo ""
    echo "OPCIONES:"
    echo "  -d, --duration <seg>   Duración total de la prueba en segundos (defecto: 45s)"
    echo "                         (10s estático en reposo + 35s en movimiento)"
    echo "  -s, --speed <nivel>    Velocidad de movimiento: normal (defecto) | media"
    echo "  -f, --mu <val>         Coeficiente de fricción nominal (defecto: 1.2)"
    echo "  -h, --help             Muestra esta ayuda"
    echo "=================================================================="
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            show_help
            exit 0
            ;;
        -d|--duration)
            DURATION="$2"
            shift 2
            ;;
        -s|--speed)
            SPEED="$2"
            shift 2
            ;;
        -f|--mu)
            MU="$2"
            shift 2
            ;;
        *)
            echo "Opción desconocida: $1"
            show_help
            exit 1
            ;;
    esac
done

echo "=================================================================="
echo "🔬 INICIANDO CALIBRACIÓN EXPERIMENTAL DE MATRIZ R"
echo "=================================================================="
echo "   ⏱️  Duración Total:    ${DURATION}s"
echo "   🛑 Fase Estática:     Primeros 10s (Robot en reposo total)"
echo "   🏃 Fase Dinámica:     Siguientes $((DURATION - 10))s (Trayectoria spline suave)"
echo "   🛞 Fricción Nominal:  μ = $MU (Tracción firme sin patinaje)"
echo "   📁 Resultados en:     $RESULTS_DIR"
echo "=================================================================="

# Cargar ROS 2
if [ -f "/opt/ros/jazzy/setup.bash" ]; then
    source /opt/ros/jazzy/setup.bash
fi
if [ -f "$WORKSPACE_DIR/install/setup.bash" ]; then
    source "$WORKSPACE_DIR/install/setup.bash"
fi

# Parar procesos residuales
pkill -9 -f "gazebo|gz sim|gzserver|gzclient" 2>/dev/null || true
pkill -9 -f "mpc_controller|trajectory_generator|vio_odometry|evaluate_trajectory|calibrate_sensor" 2>/dev/null || true
sleep 1

GAZEBO_PID=""
CALIB_PID=""
MISSION_PID=""

cleanup() {
    echo ""
    echo "=================================================================="
    echo "🛑 Finalizando experimento de calibración..."
    echo "=================================================================="
    if [ -n "$CALIB_PID" ] && kill -0 "$CALIB_PID" 2>/dev/null; then
        echo "📊 Procesando estadísticas y generando matriz R..."
        kill -INT "$CALIB_PID" 2>/dev/null || true
        wait "$CALIB_PID" 2>/dev/null || true
    fi

    if [ -n "$MISSION_PID" ] && kill -0 "$MISSION_PID" 2>/dev/null; then
        kill -TERM "$MISSION_PID" 2>/dev/null || true
    fi

    if [ -n "$GAZEBO_PID" ] && kill -0 "$GAZEBO_PID" 2>/dev/null; then
        echo "🧹 Cerrando simulador Gazebo..."
        kill -TERM "$GAZEBO_PID" 2>/dev/null || true
        wait "$GAZEBO_PID" 2>/dev/null || true
    fi

    pkill -9 -f "gazebo|gz sim|gzserver|gzclient" 2>/dev/null || true
    pkill -9 -f "mpc_controller|trajectory_generator|vio_odometry|calibrate_sensor" 2>/dev/null || true

    echo "✅ Calibración finalizada exitosamente."
    echo "=================================================================="
}
trap cleanup EXIT INT TERM

# 1. Lanzar Gazebo + VIO Odometry
echo "▶️ [1/3] Lanzando Gazebo con fricción nominal μ=$MU y VIO..."
ros2 launch my_robot_normal_bringup my_robot_gazebo.launch.py \
    wheel_friction:="$MU" \
    wheel_friction_lat:="0.15" \
    enable_vision:=true \
    enable_wheels:=true \
    enable_imu:=true \
    use_rviz:=false > /dev/null 2>&1 &
GAZEBO_PID=$!

echo "⏳ Esperando estabilización del simulador (6 segundos)..."
sleep 6

# 2. Lanzar Nodo de Calibración
echo "▶️ [2/3] Iniciando nodo calibrador de covarianzas (Fase Estática)..."
ros2 run my_robot_custom_controller calibrate_sensor_covariances.py \
    --ros-args -p output_dir:="$RESULTS_DIR" -p duration_sec:="${DURATION}.0" &
CALIB_PID=$!

echo "🛑 Robot en reposo: Muestreando ruido de reposo de IMU y cero de encoders (10 segundos)..."
sleep 10

# 3. Lanzar Misión de Movimiento Suave para Calibración Dinámica
DYNAMIC_TIME=$((DURATION - 10))
if [ $DYNAMIC_TIME -gt 0 ]; then
    echo "▶️ [3/3] Iniciando Fase Dinámica: Movimiento suave en spline durante ${DYNAMIC_TIME}s..."
    ros2 launch my_robot_custom_controller trajectory_mission.launch.py \
        trajectory_type:=spline \
        speed_level:="$SPEED" \
        max_vel:=0.6 \
        max_accel:=0.5 \
        mpc_v_max:=0.8 \
        mpc_vy_max:=0.5 \
        mpc_a_max:=0.8 > /dev/null 2>&1 &
    MISSION_PID=$!

    echo "🏃 Registrando errores de velocidad de cada sensor frente al Ground Truth..."
    sleep "$DYNAMIC_TIME"
fi

echo "⏱️ Tiempo de calibración completado."
exit 0
