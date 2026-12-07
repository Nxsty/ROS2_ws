import os, sys, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import pose_metrics, wheel_odometry, sync
R = '/home/mfederi/ros2_ws/evaluation_results/'
print('%-20s %6s | %-26s | %-28s | %s' % ('corrida', 'dist', 'ruedas: sesgo vx vy wz', 'ruedas: RMSE vx vy wz', 'odom ruedas ATE / deriva | EKF ATE'))
for n in sys.argv[1:]:
    f = sorted(glob.glob(R + n + '_2*_data.npz'))
    if not f:
        print(n, 'sin datos'); continue
    d = np.load(f[-1], allow_pickle=True)
    w = d['wheel']; gt = d['gt']
    e, g = sync(w, gt)
    err = e[:, 4:7] - g[:, 4:7]
    wo = pose_metrics(w, gt); ek = pose_metrics(d['ekf'], gt)
    print('%-20s %6.1f | %7.4f %7.4f %7.4f | %8.4f %8.4f %8.4f | %.3f m / %.2f %% | %.3f m' % (
        n, wo['dist'], *err.mean(0), *np.sqrt((err ** 2).mean(0)), wo['ate_mean'], wo['drift_pct'], ek['ate_mean']))
