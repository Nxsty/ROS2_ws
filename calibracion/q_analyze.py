import sys
import os
import numpy as np

S = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datos')
TAU = np.array([0.044, 0.090, 0.085])
DT = 0.02
CMD_TIMEOUT = 0.4
SLIP_THR = float(sys.argv[1]) if len(sys.argv) > 1 else 0.12


def load(f):
    d = np.load(f'{S}/q_{f}.npz')
    cmd, gt, mv = d['cmd'], d['gt'], d['mv']
    gt = gt[np.argsort(gt[:, 0])]
    _, iu = np.unique(gt[:, 0], return_index=True)
    gt = gt[iu]
    t0 = max(cmd[0, 0], gt[0, 0], mv[0, 0]) + 1.0
    t1 = min(cmd[-1, 0], gt[-1, 0], mv[-1, 0])
    t = np.arange(t0, t1, DT)
    v = np.column_stack([np.interp(t, gt[:, 0], gt[:, i]) for i in (1, 2, 3)])
    w = np.column_stack([np.interp(t, mv[:, 0], mv[:, i]) for i in (1, 2, 3)])
    idx = np.searchsorted(cmd[:, 0], t, side='right') - 1
    u = cmd[np.clip(idx, 0, None), 1:4].copy()
    stale = (idx < 0) | (t - cmd[np.clip(idx, 0, None), 0] > CMD_TIMEOUT)
    u[stale] = 0.0
    return t, v, u, w


def residual(v, u):
    return v[1:] - (v[:-1] + (DT / TAU) * (u[:-1] - v[:-1]))


for f in ('nominal', 'aceite'):
    try:
        t, v, u, w = load(f)
    except FileNotFoundError:
        continue
    r = residual(v, u)
    slip = np.hypot(w[:-1, 0] - v[:-1, 0], w[:-1, 1] - v[:-1, 1]) > SLIP_THR
    moving = np.linalg.norm(u[:-1], axis=1) > 1e-3
    print(f'== {f}: {len(r)} muestras, slip {100 * slip.mean():.1f} %, rmse(v-u) = {np.sqrt(np.mean((v - u) ** 2, axis=0)).round(3)}')
    for name, m in (('todo', np.ones(len(r), bool)), ('sin slip', ~slip), ('con slip', slip), ('en movimiento', moving)):
        if m.sum() < 50:
            print(f'  {name:14s}: pocas muestras ({m.sum()})')
            continue
        rr = r[m]
        q = np.var(rr, axis=0) / DT
        bias = rr.mean(axis=0)
        print(f'  {name:14s} n={m.sum():6d}  q = [{q[0]:.4f}, {q[1]:.4f}, {q[2]:.4f}]  sesgo/paso = {bias.round(5)}')
    lag1 = [np.corrcoef(r[:-1, i], r[1:, i])[0, 1] for i in range(3)]
    print(f'  autocorrelacion lag-1 del residuo: {np.round(lag1, 2)}')
