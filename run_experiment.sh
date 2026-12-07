#!/usr/bin/env bash
# ==============================================================================
# Script Unificado Maestro de Evaluación y Experimentación
# Robot Mecanum: Odometría de Fusión EKF (Encoders + IMU + VIO) y Control MPC
# ==============================================================================
set -e

WORKSPACE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="$WORKSPACE_DIR/evaluation_results"
RUN_MARK=$(mktemp)
mkdir -p "$RESULTS_DIR"

show_help() {
    echo "=================================================================="
    echo "🤖 SCRIPT UNIFICADO DE EXPERIMENTOS: MECANUM EKF + MPC"
    echo "=================================================================="
    echo "Sintaxis General:"
    echo "  $0 [opciones con banderas] [o argumentos posicionales]"
    echo ""
    echo "OPCIONES Y BANDERAS:"
    echo "  -m, --mode <modo>          Modo de trayectoria:"
    echo "                             - spline   (circuito perimetral suave de almacén)"
    echo "                             - figure8  (figura de 8 / lemniscata continua C^2, cruce en 0,0)"
    echo "                             - slalom   (eslalon / serpentina con cambios continuos de curvatura)"
    echo "                             - square   (cuadrado holonómico con yaw fijo)"
    echo "                             - circle   (órbita circular con yaw fijo)"
    echo "                             - stations (circuito con paradas en anaqueles)"
    echo "                             - manual   (teleop por teclado)"
    echo ""
    echo "  -s, --speed <velocidad>    Nivel de velocidad o valor numérico en m/s:"
    echo "                             - normal | 1 (0.6 m/s, suave / nominal)"
    echo "                             - media  | 2 (1.2 m/s, ágil / término medio)"
    echo "                             - rapida | 3 (1.8 m/s, estrés dinámico)"
    echo "                             - <num> (ej. 1.5, velocidad arbitraria en m/s)"
    echo ""
    echo "  -e, --sensors <sensores>   Configuración de sensores en el EKF:"
    echo "                             - all | full | completo (Encoders + IMU + VIO)"
    echo "                             - imu+encoder | no_vio  (Solo Encoders + IMU)"
    echo "                             - vio+imu     | no_wheels (Solo VIO + IMU)"
    echo "                             - wheels+vio  | no_imu   (Solo Encoders + VIO)"
    echo ""
    echo "  -f, --mu, --friction <val> Coeficiente de fricción rueda-suelo (μ):"
    echo "                             - nominal | seco (μ = 1.2, contacto firme)"
    echo "                             - aceite  | oil  (μ = 0.18, pérdida de tracción realista)"
    echo "                             - hielo   | ice  (μ = 0.10, estrés límite sintético)"
    echo "                             - <num> (ej. 0.25, coeficiente arbitrario)"
    echo ""
    echo "  --mu-lat <val>             Coeficiente de fricción lateral específico (opcional)"
    echo "  -n, --name <tag>           Nombre o etiqueta personalizada para el reporte"
    echo "  --tau <val>                Constante de tiempo de diseño del motor en Gazebo (por defecto 0.08 s)"
    echo "  --no-zupt                  Desactiva el ZUPT (actualización de velocidad cero) en el EKF"
    echo "  --q-lin <val>              Ruido de proceso Q del EKF para vx, vy (por defecto 0.035)"
    echo "  --q-ang <val>              Ruido de proceso Q del EKF para omega (por defecto 0.02)"
    echo "  --q-lin-slip <val>         Ruido de proceso Q del EKF para vx, vy con slip detectado (por defecto 2.5)"
    echo "  --q-ang-slip <val>         Ruido de proceso Q del EKF para omega con slip detectado (por defecto 1.8)"
    echo "  -p, --plot, --live-plot    Graficación en tiempo real de la posición estimada (/odom)"
    echo "                             vs Ground Truth (/model/my_robot/odometry) y Ruedas"
    echo "  -c, --camera <preset>      Vista y zoom de la cámara en Gazebo (isometric, overhead, close)"
    echo "  -k, --keep, --keep-open    Mantiene la simulación y gráficas abiertas al terminar"
    echo "                             (espera a que presiones ENTER para salir)"
    echo "  -i, --manual-start         Espera a que presiones ENTER para iniciar la trayectoria"
    echo "                             (permite inspeccionar el robot y ventanas antes de arrancar)"
    echo "  --gz-relay <ip>            Permite conectar una ventana de Gazebo remota (IP de Tailscale de la otra máquina)
  --viz-relay                Reenvía en /viz/... los tópicos que se observan desde otra máquina
  --headless                 Gazebo sin ventana (para correr por SSH sin sesión iniciada)
  --realista                 Activa el modelo de error de sensores calibrado y la compensación de la VIO
  -h, --help                 Muestra esta ayuda"
    echo ""
    echo "=================================================================="
    echo "EJEMPLOS DE USO:"
    echo ""
    echo "1. Tu caso específico (Spline + Alta velocidad + IMU+Encoder + Fricción realista):"
    echo "   $0 --mode spline --speed rapida --sensors imu+encoder --mu 0.18"
    echo ""
    echo "2. Con sintaxis corta:"
    echo "   $0 -m spline -s rapida -e imu+encoder -f 0.18"
    echo ""
    echo "3. Con palabras clave directas (sin banderas):"
    echo "   $0 spline rapida imu+encoder 0.18"
    echo "   $0 square media all aceite"
    echo "   $0 spline normal full nominal"
    echo ""
    echo "4. Comparativa directa (Ablación):"
    echo "   $0 -m spline -s rapida -e full        # Con VIO"
    echo "   $0 -m spline -s rapida -e imu+encoder # Sin VIO"
    echo "=================================================================="
}

# --- Valores por defecto ---
MODE="spline"
SPEED_VAL="normal"
SENSORS_VAL="all"
MU_VAL="1.2"
MU_LAT_VAL=""
CUSTOM_NAME=""
EXP_DURATION=""
CAMERA_PRESET="${CAMERA:-isometric}"
ENABLE_LIVE_PLOT=false
if [ "$LIVE_PLOT" = "1" ] || [ "$PLOT" = "1" ] || [ "$LIVE_PLOT" = "true" ]; then
    ENABLE_LIVE_PLOT=true
fi
KEEP_OPEN=false
MOTOR_TAU="0.08"
ENABLE_ZUPT="true"
Q_V_LIN="0.035"
Q_V_ANG="0.02"
Q_V_LIN_SLIP="2.5"
Q_V_ANG_SLIP="1.8"
if [ "$KEEP" = "1" ] || [ "$KEEP_OPEN" = "1" ] || [ "$HOLD" = "1" ]; then
    KEEP_OPEN=true
fi
MANUAL_START=false
if [ "$MANUAL_START" = "1" ] || [ "$START" = "1" ] || [ "$WAIT_START" = "1" ]; then
    MANUAL_START=true
fi

# --- Analizador de argumentos ---
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            show_help
            exit 0
            ;;
        -m|--mode)
            MODE="$2"
            shift 2
            ;;
        --mode=*)
            MODE="${1#*=}"
            shift
            ;;
        -s|-v|--speed|--velocity)
            SPEED_VAL="$2"
            shift 2
            ;;
        --speed=*|--velocity=*)
            SPEED_VAL="${1#*=}"
            shift
            ;;
        -e|--sensors|--ekf)
            SENSORS_VAL="$2"
            shift 2
            ;;
        --sensors=*|--ekf=*)
            SENSORS_VAL="${1#*=}"
            shift
            ;;
        --no-vio|--sin-vio)
            SENSORS_VAL="no_vio"
            shift
            ;;
        --no-wheels|--sin-ruedas)
            SENSORS_VAL="no_wheels"
            shift
            ;;
        --no-imu|--sin-imu)
            SENSORS_VAL="no_imu"
            shift
            ;;
        --only-wheels|--solo-ruedas)
            SENSORS_VAL="only_wheels"
            shift
            ;;
        --only-vio|--solo-vio)
            SENSORS_VAL="only_vio"
            shift
            ;;
        --only-imu|--solo-imu)
            SENSORS_VAL="only_imu"
            shift
            ;;
        -f|--mu|--friction)
            MU_VAL="$2"
            shift 2
            ;;
        --mu=*|--friction=*)
            MU_VAL="${1#*=}"
            shift
            ;;
        --mu-lat|--friction-lat)
            MU_LAT_VAL="$2"
            shift 2
            ;;
        --mu-lat=*|--friction-lat=*)
            MU_LAT_VAL="${1#*=}"
            shift
            ;;
        -n|--name)
            CUSTOM_NAME="$2"
            shift 2
            ;;
        --name=*)
            CUSTOM_NAME="${1#*=}"
            shift
            ;;
        -d|--duration|--timeout)
            EXP_DURATION="$2"
            shift 2
            ;;
        --duration=*|--timeout=*)
            EXP_DURATION="${1#*=}"
            shift
            ;;
        -c|--camera|--cam)
            CAMERA_PRESET="$2"
            shift 2
            ;;
        --camera=*|--cam=*)
            CAMERA_PRESET="${1#*=}"
            shift
            ;;
        isometric|isometica|overhead|cenital|superior|close|cerca|detalle)
            CAMERA_PRESET="$1"
            shift
            ;;
        -k|--keep|--keep-open|--hold|--wait|--no-exit)
            KEEP_OPEN=true
            shift
            ;;
        --no-keep|--no-hold)
            KEEP_OPEN=false
            shift
            ;;
        -i|--manual-start|--key-start|--wait-start|--interactive)
            MANUAL_START=true
            shift
            ;;
        --auto-start)
            MANUAL_START=false
            shift
            ;;
        keep|hold|no_exit)
            KEEP_OPEN=true
            shift
            ;;
        start|manual_start|key|tecla|esperar)
            MANUAL_START=true
            shift
            ;;
        -p|--plot|--live-plot|--realtime-plot)
            ENABLE_LIVE_PLOT=true
            shift
            ;;
        --no-plot)
            ENABLE_LIVE_PLOT=false
            shift
            ;;
        --tau|--motor-tau)
            MOTOR_TAU="$2"
            shift 2
            ;;
        --tau=*|--motor-tau=*)
            MOTOR_TAU="${1#*=}"
            shift
            ;;
        --q-lin)
            Q_V_LIN="$2"
            shift 2
            ;;
        --q-lin=*)
            Q_V_LIN="${1#*=}"
            shift
            ;;
        --q-ang)
            Q_V_ANG="$2"
            shift 2
            ;;
        --q-ang=*)
            Q_V_ANG="${1#*=}"
            shift
            ;;
        --q-lin-slip)
            Q_V_LIN_SLIP="$2"
            shift 2
            ;;
        --q-lin-slip=*)
            Q_V_LIN_SLIP="${1#*=}"
            shift
            ;;
        --q-ang-slip)
            Q_V_ANG_SLIP="$2"
            shift 2
            ;;
        --q-ang-slip=*)
            Q_V_ANG_SLIP="${1#*=}"
            shift
            ;;
        --no-zupt|--sin-zupt)
            ENABLE_ZUPT="false"
            shift
            ;;
        --zupt)
            ENABLE_ZUPT="true"
            shift
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --slip-thr)
            SLIP_THR="$2"
            shift 2
            ;;
        --img-noise)
            IMG_NOISE="$2"
            shift 2
            ;;
        --img-drop)
            IMG_DROP="$2"
            shift 2
            ;;
        --blackout-start)
            BLACKOUT_START="$2"
            shift 2
            ;;
        --vio-scale)
            VIO_SCALE="$2"
            shift 2
            ;;
        --gz-relay)
            export GZ_RELAY="$2"
            export GZ_IP="$(tailscale ip -4 2>/dev/null | head -1)"
            export GZ_PARTITION="mecanum_remoto"
            shift 2
            ;;
        --viz-relay)
            VIZ_RELAY=true
            shift
            ;;
        --headless|--sin-pantalla)
            HEADLESS=True
            shift
            ;;
        --realista)
            USE_IMU_YAW=false; GYRO_NOISE=0.0014; GYRO_BIAS=0.000044
            WHEEL_SCALE_X=1.02; WHEEL_SCALE_Y=1.05; ROLLER_RIPPLE=0.025; CAM_HEIGHT=0.353
            WHEEL_VAR_V=0.0015; WHEEL_VAR_W=0.0006; VIO_DELAY_COMP=true; VIO_SCALE=0.9915
            shift
            ;;
        --gui|--menu)
            TUNING_GUI=true
            shift
            ;;
        --wait-menu)
            WAIT_MENU=true
            shift
            ;;
        --vio-delay-comp)
            VIO_DELAY_COMP="true"
            shift
            ;;
        --cam-height)
            CAM_HEIGHT="$2"
            shift 2
            ;;
        --wheel-var-v)
            WHEEL_VAR_V="$2"
            shift 2
            ;;
        --wheel-var-w)
            WHEEL_VAR_W="$2"
            shift 2
            ;;
        --vio-var-vx)
            VIO_VAR_VX="$2"
            shift 2
            ;;
        --vio-var-vy)
            VIO_VAR_VY="$2"
            shift 2
            ;;
        --roller-ripple)
            ROLLER_RIPPLE="$2"
            shift 2
            ;;
        --no-imu-yaw)
            USE_IMU_YAW="false"
            shift
            ;;
        --gyro-bias)
            GYRO_BIAS="$2"
            shift 2
            ;;
        --gyro-noise)
            GYRO_NOISE="$2"
            shift 2
            ;;
        --wheel-scale-x)
            WHEEL_SCALE_X="$2"
            shift 2
            ;;
        --wheel-scale-y)
            WHEEL_SCALE_Y="$2"
            shift 2
            ;;
        --wheel-scale-w)
            WHEEL_SCALE_W="$2"
            shift 2
            ;;
        # Palabras clave posicionales
        plot|live_plot|grafica|graficar|realtime|tiempo_real)
            ENABLE_LIVE_PLOT=true
            shift
            ;;
        spline|figure8|8|lemniscate|slalom|zigzag|serpentine|square|circle|stations|spline_stations|manual|teleop)
            MODE="$1"
            shift
            ;;
        normal|media|rapida|lenta|alta|baja|fast)
            SPEED_VAL="$1"
            shift
            ;;
        all|full|completo|todos)
            SENSORS_VAL="all"
            shift
            ;;
        no_vio|sin_vio|imu+encoder|encoder+imu|wheels+imu|ruedas+imu)
            SENSORS_VAL="no_vio"
            shift
            ;;
        no_wheels|sin_ruedas|vio+imu|imu+vio|vins)
            SENSORS_VAL="no_wheels"
            shift
            ;;
        no_imu|sin_imu|wheels+vio|vio+wheels)
            SENSORS_VAL="no_imu"
            shift
            ;;
        only_wheels|solo_ruedas|wheels_only|solo_encoders|encoders_only)
            SENSORS_VAL="only_wheels"
            shift
            ;;
        only_vio|solo_vio|vio_only|solo_vision|vision_only)
            SENSORS_VAL="only_vio"
            shift
            ;;
        only_imu|solo_imu|imu_only)
            SENSORS_VAL="only_imu"
            shift
            ;;
        nominal|seco)
            MU_VAL="1.2"
            shift
            ;;
        aceite|oil|derrape)
            MU_VAL="0.18"
            shift
            ;;
        hielo|ice)
            MU_VAL="0.10"
            shift
            ;;
        1)
            # Puede ser variante 1 o speed 1
            if [ -z "$PARSED_FIRST_NUM" ]; then
                PARSED_FIRST_NUM=1
                # Si los sensores no se han cambiado, 1 mapea a full
                SENSORS_VAL="all"
            else
                SPEED_VAL="1"
            fi
            shift
            ;;
        2)
            SENSORS_VAL="no_vio"
            shift
            ;;
        3)
            SENSORS_VAL="no_wheels"
            shift
            ;;
        4)
            SENSORS_VAL="no_imu"
            shift
            ;;
        5)
            SENSORS_VAL="all"
            MU_VAL="0.18"
            shift
            ;;
        6)
            SENSORS_VAL="no_vio"
            MU_VAL="0.18"
            shift
            ;;
        *)
            # Si es un número decimal (ej. 0.18 o 1.5)
            if [[ "$1" =~ ^0\.[0-9]+$ ]]; then
                MU_VAL="$1"
            elif [[ "$1" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
                SPEED_VAL="$1"
            else
                echo "⚠️  Argumento no reconocido: $1"
            fi
            shift
            ;;
    esac
done

# ==============================================================================
# 1. Configuración de Sensores y Filtro EKF
# ==============================================================================
ENABLE_VIO="true"
ENABLE_WHEELS="true"
ENABLE_IMU="true"
INCLUDE_RAW="true"
SENSOR_TAG="full_ekf"
SENSOR_LABEL="Fusión Completa (Ruedas + IMU + VIO)"

case "$SENSORS_VAL" in
    all|full|completo|todos)
        ENABLE_VIO="true"
        ENABLE_WHEELS="true"
        ENABLE_IMU="true"
        INCLUDE_RAW="true"
        SENSOR_TAG="full_ekf"
        SENSOR_LABEL="Fusión Completa (Ruedas + IMU + VIO)"
        ;;
    no_vio|sin_vio|imu+encoder|encoder+imu|wheels+imu|ruedas+imu)
        ENABLE_VIO="false"
        ENABLE_WHEELS="true"
        ENABLE_IMU="true"
        INCLUDE_RAW="false"
        SENSOR_TAG="no_vio"
        SENSOR_LABEL="Ablación: Sin Visión (Solo Ruedas + IMU - Estándar Industrial)"
        ;;
    no_wheels|sin_ruedas|vio+imu|imu+vio|vins)
        ENABLE_VIO="true"
        ENABLE_WHEELS="false"
        ENABLE_IMU="true"
        INCLUDE_RAW="true"
        SENSOR_TAG="no_wheels"
        SENSOR_LABEL="Ablación: Sin Ruedas (Solo VIO + IMU - Sistema VINS)"
        ;;
    no_imu|sin_imu|wheels+vio|vio+wheels)
        ENABLE_VIO="true"
        ENABLE_WHEELS="true"
        ENABLE_IMU="false"
        INCLUDE_RAW="true"
        SENSOR_TAG="no_imu"
        SENSOR_LABEL="Ablación: Sin IMU (Solo Ruedas + VIO)"
        ;;
    only_wheels|solo_ruedas|wheels_only|solo_encoders|encoders_only)
        ENABLE_VIO="false"
        ENABLE_WHEELS="true"
        ENABLE_IMU="false"
        INCLUDE_RAW="false"
        SENSOR_TAG="only_wheels"
        SENSOR_LABEL="Modalidad Individual: Solo Ruedas (Encoders Aislados)"
        ;;
    only_vio|solo_vio|vio_only|solo_vision|vision_only)
        ENABLE_VIO="true"
        ENABLE_WHEELS="false"
        ENABLE_IMU="false"
        INCLUDE_RAW="true"
        SENSOR_TAG="only_vio"
        SENSOR_LABEL="Modalidad Individual: Solo VIO (Visión Cenital Aislada)"
        ;;
    only_imu|solo_imu|imu_only)
        ENABLE_VIO="false"
        ENABLE_WHEELS="false"
        ENABLE_IMU="true"
        INCLUDE_RAW="false"
        SENSOR_TAG="only_imu"
        SENSOR_LABEL="Modalidad Individual: Solo IMU (Giróscopo / Inercial Aislado)"
        ;;
    *)
        echo "⚠️ Configuración de sensores no reconocida: $SENSORS_VAL. Usando fusión completa."
        ;;
esac

# ==============================================================================
# 2. Configuración Dinámica de Velocidad (S-curve + MPC Bounds)
# ==============================================================================
case "$SPEED_VAL" in
    1|normal|actual|baja|lenta|nominal|0.6)
        SPEED_NAME="normal"
        SPEED_LABEL="Normal (0.6 m/s)"
        MAX_VEL="0.6"
        MAX_ACCEL="0.5"
        MAX_LAT_ACCEL="0.4"
        MAX_ANG_VEL="1.2"
        MAX_ANG_ACCEL="1.5"
        MPC_V_MAX="0.9"
        MPC_VY_MAX="0.7"
        MPC_A_MAX="0.8"
        MPC_WHEEL_MAX="16.0"
        ;;
    2|media|medio|moderada|intermedia|medium|1.2)
        SPEED_NAME="media"
        SPEED_LABEL="Media (1.2 m/s)"
        MAX_VEL="1.2"
        MAX_ACCEL="1.0"
        MAX_LAT_ACCEL="0.8"
        MAX_ANG_VEL="1.5"
        MAX_ANG_ACCEL="2.0"
        MPC_V_MAX="1.5"
        MPC_VY_MAX="1.1"
        MPC_A_MAX="1.4"
        MPC_WHEEL_MAX="20.0"
        ;;
    3|rapida|rapido|alta|muy_rapida|fast|stress|1.8)
        SPEED_NAME="rapida"
        SPEED_LABEL="Rápida (1.8 m/s)"
        MAX_VEL="1.8"
        MAX_ACCEL="1.6"
        MAX_LAT_ACCEL="1.3"
        MAX_ANG_VEL="2.0"
        MAX_ANG_ACCEL="2.5"
        MPC_V_MAX="2.2"
        MPC_VY_MAX="1.5"
        MPC_A_MAX="2.0"
        MPC_WHEEL_MAX="26.0"
        ;;
    *)
        if [[ "$SPEED_VAL" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
            MAX_VEL="$SPEED_VAL"
            SPEED_NAME="v${MAX_VEL}"
            SPEED_LABEL="Personalizada (${MAX_VEL} m/s)"
            MAX_ACCEL=$(awk "BEGIN {printf \"%.2f\", $MAX_VEL * 0.85}")
            MAX_LAT_ACCEL=$(awk "BEGIN {printf \"%.2f\", $MAX_VEL * 0.70}")
            MAX_ANG_VEL="1.8"
            MAX_ANG_ACCEL="2.2"
            MPC_V_MAX=$(awk "BEGIN {printf \"%.2f\", $MAX_VEL * 1.25}")
            MPC_VY_MAX=$(awk "BEGIN {printf \"%.2f\", $MAX_VEL * 0.85}")
            MPC_A_MAX=$(awk "BEGIN {printf \"%.2f\", $MAX_VEL * 1.15}")
            MPC_WHEEL_MAX="30.0"
        else
            echo "⚠️ Velocidad no reconocida: $SPEED_VAL. Usando normal (0.6 m/s)."
            SPEED_NAME="normal"
            SPEED_LABEL="Normal (0.6 m/s)"
            MAX_VEL="0.6"
            MAX_ACCEL="0.5"
            MAX_LAT_ACCEL="0.4"
            MAX_ANG_VEL="1.2"
            MAX_ANG_ACCEL="1.5"
            MPC_V_MAX="1.0"
            MPC_VY_MAX="0.8"
            MPC_A_MAX="0.8"
            MPC_WHEEL_MAX="25.0"
        fi
        ;;
esac

# ==============================================================================
# 3. Configuración de Fricción de Contacto en Gazebo
# ==============================================================================
case "$MU_VAL" in
    nominal|seco|alto|1.2)
        WHEEL_MU="1.2"
        WHEEL_MU_LAT="${MU_LAT_VAL:-0.15}"
        FRICTION_TAG="nominal"
        FRICTION_LABEL="Nominal (μ=1.2 - Contacto Firme)"
        ;;
    aceite|oil|derrape|realista|0.18)
        WHEEL_MU="0.18"
        WHEEL_MU_LAT="${MU_LAT_VAL:-0.04}"
        FRICTION_TAG="aceite"
        FRICTION_LABEL="Derrame de Aceite (μ=0.18 - Pérdida de Tracción Realista)"
        ;;
    hielo|ice|extremo|0.10)
        WHEEL_MU="0.10"
        WHEEL_MU_LAT="${MU_LAT_VAL:-0.015}"
        FRICTION_TAG="hielo"
        FRICTION_LABEL="Pista de Hielo (μ=0.10 - Stress Test Límite)"
        ;;
    *)
        if [[ "$MU_VAL" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
            WHEEL_MU="$MU_VAL"
            if [ -n "$MU_LAT_VAL" ]; then
                WHEEL_MU_LAT="$MU_LAT_VAL"
            else
                WHEEL_MU_LAT=$(awk "BEGIN {printf \"%.3f\", $WHEEL_MU * 0.22}")
            fi
            FRICTION_TAG="mu${WHEEL_MU}"
            FRICTION_LABEL="Personalizada (μ=${WHEEL_MU}, μ_lat=${WHEEL_MU_LAT})"
        else
            echo "⚠️ Fricción no reconocida: $MU_VAL. Usando nominal (1.2)."
            WHEEL_MU="1.2"
            WHEEL_MU_LAT="0.15"
            FRICTION_TAG="nominal"
            FRICTION_LABEL="Nominal (μ=1.2 - Contacto Firme)"
        fi
        ;;
esac

# ==============================================================================
# 4. Modo de Trayectoria
# ==============================================================================
TRAJ_MODE=""
case "$MODE" in
    spline|--spline|mission|--mission)
        TRAJ_MODE="spline"
        MODE_LABEL="Circuito continuo C^2 de almacén (Spline S-curve)"
        ;;
    figure8|--figure8|8|lemniscate|lemniscata)
        TRAJ_MODE="figure8"
        MODE_LABEL="Figura de 8 / Lemniscata continua C^2 (Cruce central 0,0)"
        ;;
    slalom|--slalom|serpentine|serpentina|zigzag)
        TRAJ_MODE="slalom"
        MODE_LABEL="Eslalon / Serpentina sinusoidal (Estrés dinámico lateral)"
        ;;
    square|--square|cuadrado|holonomic_square)
        TRAJ_MODE="square"
        MODE_LABEL="Cuadrado holonómico (strafe puro con yaw fijo)"
        ;;
    circle|--circle|circulo|holonomic_circle)
        TRAJ_MODE="circle"
        MODE_LABEL="Órbita circular holonómica (yaw fijo)"
        ;;
    stations|--stations|estaciones)
        TRAJ_MODE="stations"
        MODE_LABEL="Circuito con paradas en estaciones de anaquel"
        ;;
    spline_stations|--spline_stations)
        TRAJ_MODE="spline_stations"
        MODE_LABEL="Spline continuo con pausas en estaciones"
        ;;
    manual|teleop|keyboard)
        TRAJ_MODE=""
        MODE_LABEL="Control Manual Teleop por Teclado"
        ;;
    *)
        echo "⚠️ Modo '$MODE' no reconocido. Usando spline."
        TRAJ_MODE="spline"
        MODE_LABEL="Circuito continuo C^2 de almacén (Spline S-curve)"
        ;;
esac

# ==============================================================================
# 5. Identificador de Evaluación y Resumen
# ==============================================================================
if [ -n "$CUSTOM_NAME" ]; then
    SCENARIO="$CUSTOM_NAME"
else
    SCENARIO="exp_${TRAJ_MODE:-manual}_${SPEED_NAME}_${SENSOR_TAG}_${FRICTION_TAG}"
    [ "$MOTOR_TAU" != "0.08" ] && SCENARIO="${SCENARIO}_tau${MOTOR_TAU}"
    [ "$ENABLE_ZUPT" = "false" ] && SCENARIO="${SCENARIO}_nozupt"
    if [ "$Q_V_LIN" != "0.035" ] || [ "$Q_V_ANG" != "0.02" ]; then SCENARIO="${SCENARIO}_q${Q_V_LIN}-${Q_V_ANG}"; fi
    if [ "$Q_V_LIN_SLIP" != "2.5" ] || [ "$Q_V_ANG_SLIP" != "1.8" ]; then SCENARIO="${SCENARIO}_qs${Q_V_LIN_SLIP}-${Q_V_ANG_SLIP}"; fi
fi

case "$CAMERA_PRESET" in
    overhead|cenital|superior)
        GUI_CONFIG_FILE="$WORKSPACE_DIR/install/my_robot_normal_bringup/share/my_robot_normal_bringup/config/gazebo_gui_overhead.config"
        CAMERA_LABEL="Vista Cenital Superior (Bird's Eye / Top-Down)"
        ;;
    close|cerca|detalle)
        GUI_CONFIG_FILE="$WORKSPACE_DIR/install/my_robot_normal_bringup/share/my_robot_normal_bringup/config/gazebo_gui_close.config"
        CAMERA_LABEL="Vista Cercana de Detalle"
        ;;
    *)
        GUI_CONFIG_FILE="$WORKSPACE_DIR/install/my_robot_normal_bringup/share/my_robot_normal_bringup/config/gazebo_gui.config"
        CAMERA_LABEL="Perspectiva 3D Isométrica Panorámica (Alejada)"
        CAMERA_PRESET="isometric"
        ;;
esac

echo "=================================================================="
echo "🚀 LANZANDO EXPERIMENTO: $SCENARIO"
echo "=================================================================="
echo "   📍 Modo de Trayectoria: $MODE_LABEL"
echo "   ⚡ Nivel de Velocidad:   $SPEED_LABEL"
echo "      v_crucero=$MAX_VEL m/s | a_max=$MAX_ACCEL m/s² | a_lat=$MAX_LAT_ACCEL m/s²"
echo "      Límites MPC: v_lin=$MPC_V_MAX m/s | v_lat=$MPC_VY_MAX m/s | a_lin=$MPC_A_MAX m/s²"
echo "   📡 Sensores EKF:        $SENSOR_LABEL"
echo "      VIO: $ENABLE_VIO | Encoders: $ENABLE_WHEELS | IMU: $ENABLE_IMU"
echo "   🧮 Modelo EKF:          modelo de comando v_dot = (u - v)/tau (tau motor Gazebo=$MOTOR_TAU s) | ZUPT: $ENABLE_ZUPT | Q_v: lin=$Q_V_LIN ang=$Q_V_ANG (slip: lin=$Q_V_LIN_SLIP ang=$Q_V_ANG_SLIP)"
echo "   🛞 Fricción de Piso:    $FRICTION_LABEL"
echo "      μ_long=$WHEEL_MU | μ_lat=$WHEEL_MU_LAT"
echo "   🎥 Cámara Gazebo:       $CAMERA_LABEL ($CAMERA_PRESET)"
echo "   📈 Graficación en Vivo: $([ "$ENABLE_LIVE_PLOT" = true ] && echo "ACTIVADO (Ventana en pantalla + live PNG)" || echo "Desactivado (usa -p o --plot para activar)")"
echo "   ⏸️  Inicio de Misión:   $([ "$MANUAL_START" = true ] && echo "MANUAL (espera tecla [ENTER] para arrancar)" || echo "Inmediato automático")"
echo "   🔒 Al Finalizar:        $([ "$KEEP_OPEN" = true ] && echo "MANTENER ABIERTO (espera tecla [ENTER] para cerrar)" || echo "Cierre automático al completar meta")"
echo "   📁 Carpeta Resultados:  $RESULTS_DIR"
echo "=================================================================="

if [ "$DRY_RUN" = "true" ]; then
    echo "🔎 MODO DRY-RUN: Verificación de configuración completada con éxito."
    exit 0
fi

# Cargar entorno ROS 2
if [ -f "/opt/ros/jazzy/setup.bash" ]; then
    source /opt/ros/jazzy/setup.bash
fi
if [ -f "$WORKSPACE_DIR/install/setup.bash" ]; then
    source "$WORKSPACE_DIR/install/setup.bash"
fi

# Limpieza previa de cualquier proceso zombi
killros > /dev/null 2>&1 || true
sleep 1

LAUNCH_PID=""
EVAL_PID=""
MISSION_PID=""
PLOTTER_PID=""

cleanup() {
    echo ""
    echo "=================================================================="
    echo "🛑 Finalizando experimento y recopilando métricas..."
    echo "=================================================================="
    
    if [ -n "$START_WAIT_PID" ]; then
        kill "$START_WAIT_PID" 2>/dev/null || true
    fi

    # 1. Detener MPC y misión
    pkill -INT -f "mpc_controller|trajectory_mission" 2>/dev/null || true

    # 2. Detener graficador en tiempo real
    if [ -n "$PLOTTER_PID" ]; then
        kill -TERM "$PLOTTER_PID" 2>/dev/null || true
    fi
    pkill -TERM -f "live_trajectory_plotter.py" 2>/dev/null || true
    pkill -TERM -f "viz_relay.py" 2>/dev/null || true

    # 3. Enviar SIGINT al evaluador para que calcule ATE/RMSE y guarde el reporte si sigue corriendo
    EVAL_ACTUAL_PID=$(pgrep -f "evaluate_trajectory_metrics.py" 2>/dev/null || true)
    if [ -n "$EVAL_ACTUAL_PID" ]; then
        echo "📊 Esperando a que el evaluador guarde reporte y gráficas en $RESULTS_DIR..."
        kill -TERM $EVAL_ACTUAL_PID 2>/dev/null || true
        # Esperar hasta 8s a que el evaluador termine de escribir los archivos
        for i in {1..16}; do
            if ! pgrep -f "evaluate_trajectory_metrics.py" > /dev/null 2>&1; then
                break
            fi
            sleep 0.5
        done
    fi

    for i in {1..10}; do
        pgrep -f "live_trajectory_plotter.py" > /dev/null 2>&1 || break
        sleep 0.5
    done
    LIVE_PNG="$RESULTS_DIR/live_trajectory_realtime.png"
    LAST_NPZ=$(ls -t "$RESULTS_DIR"/*_data.npz 2>/dev/null | head -1)
    if [ -f "$LIVE_PNG" ] && [ -n "$LAST_NPZ" ] && [ "$LIVE_PNG" -nt "$RUN_MARK" ] && [ "$LAST_NPZ" -nt "$RUN_MARK" ]; then
        cp "$LIVE_PNG" "${LAST_NPZ%_data.npz}_grafica_tiempo_real.png"
        echo "📈 Gráfica en tiempo real guardada: $(basename "${LAST_NPZ%_data.npz}")_grafica_tiempo_real.png"
    fi
    rm -f "$RUN_MARK"

    # 3. Limpieza total inmediata con killros (evita cuelgues de Gazebo / Python)
    echo "🧹 Limpiando simulador y procesos ROS 2 con killros..."
    killros > /dev/null 2>&1 || true

    echo "=================================================================="
    echo "✅ Experimento finalizado con éxito."
    echo "   Revisa los archivos generados en:"
    echo "   📁 $RESULTS_DIR/"
    echo "=================================================================="
    exit 0
}

trap cleanup SIGINT SIGTERM

# 6. Lanzar simulación de Gazebo con los parámetros específicos
echo "⏳ Levantando simulación en Gazebo..."
ros2 launch my_robot_normal_bringup my_robot_gazebo.launch.py \
    enable_vision:=$ENABLE_VIO \
    enable_wheel_odom:=$ENABLE_WHEELS \
    enable_imu:=$ENABLE_IMU \
    motor_tau:=$MOTOR_TAU \
    enable_zupt:=$ENABLE_ZUPT \
    q_v_lin:=$Q_V_LIN \
    q_v_ang:=$Q_V_ANG \
    q_v_lin_slip:=$Q_V_LIN_SLIP \
    q_v_ang_slip:=$Q_V_ANG_SLIP \
    slip_threshold:=${SLIP_THR:-0.15} \
    image_noise_std:=${IMG_NOISE:-0.0} \
    image_drop_prob:=${IMG_DROP:-0.0} \
    blackout_start:=${BLACKOUT_START:--1.0} \
    vio_camera_height:=${CAM_HEIGHT:-0.35} \
    vio_delay_comp:=${VIO_DELAY_COMP:-false} \
    tuning_gui:=${TUNING_GUI:-false} \
    headless:=${HEADLESS:-False} \
    vio_scale:=${VIO_SCALE:-1.0} \
    use_imu_yaw:=${USE_IMU_YAW:-true} \
    gyro_bias:=${GYRO_BIAS:-0.0} \
    gyro_noise_std:=${GYRO_NOISE:-0.0} \
    wheel_scale_x:=${WHEEL_SCALE_X:-1.0} \
    wheel_scale_y:=${WHEEL_SCALE_Y:-1.0} \
    wheel_scale_w:=${WHEEL_SCALE_W:-1.0} \
    roller_ripple:=${ROLLER_RIPPLE:-0.0} \
    wheel_var_v:=${WHEEL_VAR_V:-0.0001} \
    wheel_var_omega:=${WHEEL_VAR_W:-0.0001} \
    vio_var_vx:=${VIO_VAR_VX:-0.0009} \
    vio_var_vy:=${VIO_VAR_VY:-0.0005} \
    wheel_friction:=$WHEEL_MU \
    wheel_friction_lat:=$WHEEL_MU_LAT \
    gui_config:="$GUI_CONFIG_FILE" &
LAUNCH_PID=$!

# 7. Esperar a que los tópicos de odometría estén activos
echo "⏳ Esperando inicialización de tópicos (/odom y /model/my_robot/odometry)..."
TIMEOUT=60
COUNT=0
while ! ros2 topic list 2>/dev/null | grep -q "/model/my_robot/odometry"; do
    sleep 1
    COUNT=$((COUNT + 1))
    if [ $COUNT -ge $TIMEOUT ]; then
        echo "❌ Tiempo de espera agotado esperando a Gazebo."
        cleanup
        exit 1
    fi
done
sleep 2
echo "✅ Tópicos detectados y simulación estabilizada."

# 8. Iniciar el Evaluador Cuantitativo de Métricas
echo "📊 Iniciando nodo evaluador de trayectoria (/odom vs Ground Truth)..."
ros2 run my_robot_custom_controller evaluate_trajectory_metrics.py \
    --ros-args \
    -p scenario_name:="$SCENARIO" \
    -p surface_friction:="$FRICTION_LABEL" \
    -p include_raw_vio:=$INCLUDE_RAW \
    -p use_sim_time:=true &
EVAL_PID=$!

if [ "${VIZ_RELAY:-false}" = true ]; then
    ros2 run my_robot_custom_controller viz_relay.py --ros-args -p use_sim_time:=true &
fi

# 8b. Iniciar Graficador en Tiempo Real (si está habilitado con -p o --plot)
if [ "$ENABLE_LIVE_PLOT" = true ]; then
    echo "📈 Iniciando graficador en tiempo real (/odom vs Ground Truth vs Ruedas)..."
    ros2 run my_robot_custom_controller live_trajectory_plotter.py \
        --ros-args \
        -p scenario_name:="$SCENARIO" \
        -p update_hz:=10.0 \
        -p view_span:=24.0 \
        -p use_sim_time:=true &
    PLOTTER_PID=$!
fi

# 8c. Pausa de Inicio Manual por Tecla (si está habilitado con -i, --manual-start o start)
if [ "$MANUAL_START" = true ] && [ -n "$TRAJ_MODE" ]; then
    echo ""
    echo "=================================================================="
    echo "⏸️  SIMULACIÓN Y SENSORES LISTOS (ESPERANDO TECLA PARA ARRANCAR)"
    echo "=================================================================="
    echo "   📍 Robot posicionado en el origen (0.0, 0.0)"
    if [ "$ENABLE_LIVE_PLOT" = true ]; then
        echo "   📈 Gráfica 2D abierta y lista en pantalla"
    fi
    echo "   👉 Presiona [ENTER] para iniciar la trayectoria..."
    echo "=================================================================="
    read -r _
fi

if { [ "${TUNING_GUI:-false}" = true ] || [ "${WAIT_MENU:-false}" = true ]; } && [ -n "$TRAJ_MODE" ]; then
    echo ""
    echo "=================================================================="
    echo "⏸️  SIMULACIÓN LISTA: presiona [▶ Iniciar trayectoria (MPC)] en el menú de ajuste"
    echo "=================================================================="
    ros2 topic echo --once --qos-durability transient_local --qos-reliability reliable \
        /tuning_gui/start std_msgs/msg/Empty > /dev/null 2>&1 &
    START_WAIT_PID=$!
    wait $START_WAIT_PID
    echo "▶️  Inicio recibido desde el menú."
fi

# 9. Lanzar misión autónoma o modo manual
if [ -n "$TRAJ_MODE" ]; then
    echo "🤖 Modo autónomo activado: Lanzando misión $TRAJ_MODE + MPC..."
    sleep 2
    ros2 launch my_robot_custom_controller trajectory_mission.launch.py \
        controller_type:=mpc \
        mode:=$TRAJ_MODE \
        max_velocity:=$MAX_VEL \
        max_acceleration:=$MAX_ACCEL \
        max_lateral_accel:=$MAX_LAT_ACCEL \
        max_angular_vel:=$MAX_ANG_VEL \
        max_angular_accel:=$MAX_ANG_ACCEL \
        mpc_max_linear_vel:=$MPC_V_MAX \
        mpc_max_lateral_vel:=$MPC_VY_MAX \
        mpc_max_linear_accel:=$MPC_A_MAX \
        mpc_max_wheel_speed:=$MPC_WHEEL_MAX \
        eval:=false &
    MISSION_PID=$!
else
    echo "🎮 Modo manual activado."
    echo "   Para mover el robot mediante teclado en otra terminal:"
    echo "   👉 ros2 run my_robot_custom_controller mecanum_teleop_keyboard.py"
fi

echo ""
echo "=================================================================="
echo "🟢 EXPERIMENTO EN EJECUCIÓN: [$SCENARIO]"
if [ -n "$EXP_DURATION" ] && [ "$EXP_DURATION" -gt 0 ] 2>/dev/null; then
    echo "   ⏱️ Duración máxima de seguridad: ${EXP_DURATION}s (o al llegar a la meta)."
    echo "=================================================================="
    echo ""
    ELAPSED=0
    while kill -0 "$EVAL_PID" 2>/dev/null; do
        sleep 1
        ELAPSED=$((ELAPSED + 1))
        if [ "$ELAPSED" -ge "$EXP_DURATION" ]; then
            echo "⏱️ Tiempo límite de ${EXP_DURATION}s alcanzado."
            break
        fi
    done
    cleanup
else
    echo "   🏁 Finalización automática activa: Esperando a que el robot complete"
    echo "      la trayectoria y llegue a la meta para generar el reporte y gráficas."
    echo "   (Presiona [Ctrl + C] si deseas abortar manualmente antes)."
    echo "=================================================================="
    echo ""
    wait $EVAL_PID 2>/dev/null || true
fi

# 10. Pausa de Cierre (si está habilitado con -k, --keep, --keep-open o keep)
if [ "$KEEP_OPEN" = true ]; then
    # Detener controlador MPC para que el robot permanezca estático sin gastar CPU
    pkill -INT -f "mpc_controller|trajectory_mission" 2>/dev/null || true
    echo ""
    echo "=================================================================="
    echo "🏁 TRAYECTORIA FINALIZADA - MODO KEEP-OPEN ACTIVADO"
    echo "=================================================================="
    echo "   ✅ El robot completó la meta y las métricas han sido guardadas."
    echo "   📈 La gráfica 2D y la simulación Gazebo permanecen abiertas."
    echo "   👉 Presiona [ENTER] o [Ctrl+C] para cerrar y salir..."
    echo "=================================================================="
    read -r _
fi

cleanup
