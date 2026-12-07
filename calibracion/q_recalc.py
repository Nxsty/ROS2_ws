"""Recalcula P de ekf_state para otra Q de [px, py, theta] (no cambia x ni K)."""
import glob, sys
import numpy as np
from scipy.stats import chi2
Q_OLD = np.array([0.002, 0.002, 0.001])
TAU = np.array([0.044, 0.090, 0.085])

def wrap(a): return np.arctan2(np.sin(a), np.cos(a))

P0_OLD = np.array([0.01, 0.01, 0.005])

def recompute_P(s, q_new, p0_new=None):
    t = s[:, 0]; X = s[:, 1:7]; P = s[:, 7:43].reshape(-1, 6, 6).copy()
    dQ = np.zeros((6, 6)); dQ[[0, 1, 2], [0, 1, 2]] = np.asarray(q_new) - Q_OLD
    dP = np.zeros((6, 6)); out = P.copy()
    if p0_new is not None:
        t_pre = max(0.0, (P[0, 2, 2] - P0_OLD[2]) / Q_OLD[2])
        for i in range(3):
            dP[i, i] = p0_new[i] + q_new[i] * t_pre - P[0, i, i]
        out[0] = P[0] + dP
    for k in range(len(t) - 1):
        dt = t[k + 1] - t[k]
        if 0.0 < dt < 0.2:
            th = X[k, 2]; v = X[k, 3:6]; c, sn = np.cos(th), np.sin(th)
            F = np.eye(6)
            F[0, 2] += (-sn * v[0] - c * v[1]) * dt
            F[1, 2] += (c * v[0] - sn * v[1]) * dt
            F[0, 3] += c * dt; F[0, 4] += -sn * dt
            F[1, 3] += sn * dt; F[1, 4] += c * dt
            F[2, 5] += dt
            F[3, 3] -= dt / TAU[0]; F[4, 4] -= dt / TAU[1]; F[5, 5] -= dt / TAU[2]
            dP = F @ dP @ F.T + dQ * dt
        out[k + 1] = P[k + 1] + dP
    return out

def nees(s, Pn, gt, idx, t_from=5.0):
    t = s[:, 0]; tg = gt[:, 0]
    m = (tg >= t[0] + t_from) & (tg <= t[-1])
    g = gt[m]; k = np.clip(np.searchsorted(t, g[:, 0]), 0, len(t) - 1)
    e = s[k, 1:7] - g[:, 1:7]; e[:, 2] = wrap(e[:, 2]); e = e[:, idx]
    Pi = Pn[k][:, idx][:, :, idx]
    return np.einsum('ni,ni->n', e, np.linalg.solve(Pi, e[..., None])[..., 0]), g[:, 0] - t[0], e

if __name__ == '__main__':
    q = [float(a) for a in sys.argv[1].split(',')]
    for pat in sys.argv[2:]:
        for f in sorted(glob.glob(f'evaluation_results/{pat}_2*_data.npz')):
            d = np.load(f, allow_pickle=True); s = d['ekf_state']; gt = d['gt']
            Pn = recompute_P(s, q)
            nt, _, _ = nees(s, Pn, gt, [2]); npos, _, _ = nees(s, Pn, gt, [0, 1])
            print(f.split('/')[-1][:30].ljust(31), 'NEESθ %7.3f  NEESp %7.3f  σθfin %5.2f°  σpfin %.3f m' % (
                nt.mean(), npos.mean() / 2, np.degrees(np.sqrt(Pn[-1, 2, 2])), np.sqrt(Pn[-1, 0, 0] + Pn[-1, 1, 1])))
