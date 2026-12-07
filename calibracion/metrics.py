#!/usr/bin/env python3
"""Metricas de evaluacion (mismas definiciones que evaluate_trajectory_metrics.py) + NEES/NIS."""
import json

import numpy as np
from scipy.stats import chi2


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def path_length(gt):
    return float(np.sum(np.hypot(np.diff(gt[:, 1]), np.diff(gt[:, 2]))))


def sync(est, gt):
    """Interpola est = [t, x, y, yaw, vx, vy, wz] a los instantes de la verdad terreno."""
    t_gt = gt[:, 0]
    m = (t_gt >= est[0, 0]) & (t_gt <= est[-1, 0])
    te = t_gt[m]
    out = np.column_stack([te] + [np.interp(te, est[:, 0], est[:, i]) for i in (1, 2)] +
                          [wrap(np.interp(te, est[:, 0], np.unwrap(est[:, 3])))] +
                          [np.interp(te, est[:, 0], est[:, i]) for i in (4, 5, 6)])
    return out, gt[m]


def pose_metrics(est, gt, L=None):
    e, g = sync(est, gt)
    L = path_length(gt) if L is None else L
    pe = np.hypot(e[:, 1] - g[:, 1], e[:, 2] - g[:, 2])
    ye = np.abs(wrap(e[:, 3] - g[:, 3]))
    return dict(
        dist=L, ate_mean=float(pe.mean()), ate_rmse=float(np.sqrt(np.mean(pe ** 2))), ate_max=float(pe.max()),
        ate_std=float(pe.std()), rmse_yaw_deg=float(np.degrees(np.sqrt(np.mean(ye ** 2)))),
        max_yaw_deg=float(np.degrees(ye.max())), drift_pct=float(100.0 * pe[-1] / L),
        rmse_vx=float(np.sqrt(np.mean((e[:, 4] - g[:, 4]) ** 2))),
        rmse_vy=float(np.sqrt(np.mean((e[:, 5] - g[:, 5]) ** 2))),
        rmse_wz=float(np.sqrt(np.mean((e[:, 6] - g[:, 6]) ** 2))),
        t=e[:, 0] - e[0, 0], pos_err=pe, yaw_err_deg=np.degrees(ye))


def wheel_odometry(wheel):
    """Integracion de Euler hacia adelante de /robot_measured_vel (como el evaluador)."""
    x = y = th = 0.0
    out = []
    for k in range(1, len(wheel)):
        dt = wheel[k, 0] - wheel[k - 1, 0]
        vx, vy, wz = wheel[k, 1:4]
        if 0.0 < dt < 0.5:
            x += (vx * np.cos(th) - vy * np.sin(th)) * dt
            y += (vx * np.sin(th) + vy * np.cos(th)) * dt
            th = wrap(th + wz * dt)
            out.append([wheel[k, 0], x, y, th, vx, vy, wz])
    return np.array(out)


def ekf_traj(state):
    return state[:, [0, 1, 2, 3, 4, 5, 6]]


NIS_NAMES = {0: 'gyro', 1: 'yaw', 2: 'wheels', 3: 'wheels_slip', 4: 'vio', 5: 'zupt'}


def nis_stats(nis, t_from=None):
    out = {}
    if len(nis) == 0:
        return out
    for sid, name in NIS_NAMES.items():
        r = nis[nis[:, 1] == sid]
        if t_from is not None:
            r = r[r[:, 0] >= t_from]
        if len(r) < 5:
            continue
        dof = int(r[0, 3])
        lo, hi = chi2.ppf(0.025, dof), chi2.ppf(0.975, dof)
        v = r[:, 2]
        out[name] = dict(n=int(len(v)), dof=dof, mean_over_dof=float(v.mean() / dof),
                         median=float(np.median(v)), in95=float(np.mean((v >= lo) & (v <= hi)) * 100.0),
                         above=float(np.mean(v > hi) * 100.0))
    return out


def nees_stats(state, gt, idx=(2, 3, 4, 5), t_from=None):
    """NEES sobre los estados indicados (por defecto theta, vx, vy, wz)."""
    t_gt = gt[:, 0]
    m = (t_gt >= state[0, 0]) & (t_gt <= state[-1, 0])
    if t_from is not None:
        m &= t_gt >= t_from
    g = gt[m]
    k = np.clip(np.searchsorted(state[:, 0], g[:, 0]), 0, len(state) - 1)
    s = state[k]
    x = s[:, 1:7]
    P = s[:, 7:43].reshape(-1, 6, 6)
    gtx = np.column_stack([g[:, 1], g[:, 2], g[:, 3], g[:, 4], g[:, 5], g[:, 6]])
    e = x - gtx
    e[:, 2] = wrap(e[:, 2])
    idx = list(idx)
    e = e[:, idx]
    Pi = P[:, idx][:, :, idx]
    nees = np.einsum('ni,ni->n', e, np.linalg.solve(Pi, e[..., None])[..., 0])
    d = len(idx)
    lo, hi = chi2.ppf(0.025, d), chi2.ppf(0.975, d)
    return dict(dof=d, mean=float(nees.mean()), median=float(np.median(nees)),
                in95=float(np.mean((nees >= lo) & (nees <= hi)) * 100.0),
                above=float(np.mean(nees > hi) * 100.0), series=nees, t=g[:, 0])


def load(path):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files if k != 'meta'}
    d['meta'] = json.loads(str(z['meta']))
    return d
