import os
import numpy as np

S = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datos')
SLIP_GT = 0.12


def gt_at(gt, t, lag=0.0):
    return np.column_stack([np.interp(t - lag, gt[:, 0], gt[:, i]) for i in (1, 2, 3)])


def best_lag(gt, t, z, cols):
    lags = np.arange(0.0, 0.151, 0.005)
    v = [np.mean((z[:, cols] - gt_at(gt, t, L)[:, cols]) ** 2) for L in lags]
    return lags[int(np.argmin(v))]


def stats(name, e, cols, labels):
    print(f'  {name:28s} n={len(e):5d}', end='')
    for c, l in zip(cols, labels):
        print(f'  {l}: sesgo {e[:, c].mean():+.4f} std {e[:, c].std():.4f} var {e[:, c].var():.6f} rmse {np.sqrt(np.mean(e[:, c] ** 2)):.4f}', end='')
    print()


for f in ('nominal', 'aceite'):
    try:
        d = np.load(f'{S}/r_{f}.npz')
    except FileNotFoundError:
        continue
    gt, mv, vio, cmd = d['gt'], d['mv'], d['vio'], d['cmd']
    gt = gt[np.argsort(gt[:, 0])]
    _, iu = np.unique(gt[:, 0], return_index=True)
    gt = gt[iu]
    t0, t1 = gt[0, 0] + 1.0, gt[-1, 0] - 0.2
    mv = mv[(mv[:, 0] > t0) & (mv[:, 0] < t1)]
    vio = vio[(vio[:, 0] > t0) & (vio[:, 0] < t1)]
    print(f'== {f}: mv {len(mv) / (t1 - t0):.1f} Hz, vio {len(vio) / (t1 - t0):.1f} Hz, validos VIO {100 * vio[:, 1].mean():.0f} %')

    tw, zw = mv[:, 0], mv[:, 1:4]
    Lw = best_lag(gt, tw, zw, [0, 1, 2])
    ew = zw - gt_at(gt, tw, Lw)
    moving = np.linalg.norm(gt_at(gt, tw, Lw)[:, :2], axis=1) > 0.05
    slip_true = np.hypot(ew[:, 0], ew[:, 1]) > SLIP_GT
    print(f'  ruedas: retraso optimo {1000 * Lw:.0f} ms, slip real (|e_xy|>{SLIP_GT}) {100 * slip_true.mean():.1f} %')
    stats('ruedas todo', ew, [0, 1, 2], ['vx', 'vy', 'wz'])
    stats('ruedas sin slip', ew[~slip_true], [0, 1, 2], ['vx', 'vy', 'wz'])
    stats('ruedas sin slip, en mov.', ew[~slip_true & moving], [0, 1, 2], ['vx', 'vy', 'wz'])
    if slip_true.sum() > 50:
        stats('ruedas con slip', ew[slip_true], [0, 1, 2], ['vx', 'vy', 'wz'])
    ew0 = zw - gt_at(gt, tw, 0.0)
    stats('ruedas sin slip (lag 0)', ew0[~slip_true], [0, 1, 2], ['vx', 'vy', 'wz'])

    v = vio[vio[:, 1] > 0.5]
    tv, zv = v[:, 0], v[:, 5:8]
    Lv = best_lag(gt, tv, zv, [0, 1])
    ev = zv - gt_at(gt, tv, Lv)
    inl = v[:, 2]
    pf = np.clip(50.0 / np.maximum(1, inl), 0.8, 2.0)
    print(f'  VIO: retraso optimo {1000 * Lv:.0f} ms, inliers mediana {np.median(inl):.0f}, pts_factor mediana {np.median(pf):.2f}')
    stats('VIO', ev, [0, 1, 2], ['vx', 'vy', 'wz'])
    ev0 = zv - gt_at(gt, tv, 0.0)
    stats('VIO (lag 0)', ev0, [0, 1], ['vx', 'vy'])
    out = np.hypot(ev[:, 0], ev[:, 1]) > 0.3
    print(f'  VIO atipicos |e|>0.3: {100 * out.mean():.1f} %')
    stats('VIO sin atipicos', ev[~out], [0, 1], ['vx', 'vy'])
    vn = ev[~out] / np.sqrt(pf[~out])[:, None]
    print(f'  VIO var/pts_factor (sin atipicos): vx {vn[:, 0].var():.6f} vy {vn[:, 1].var():.6f}')

    idx = np.searchsorted(tv, tw) - 1
    ok = (idx >= 0) & (tw - tv[np.clip(idx, 0, None)] < 0.25)
    score = np.hypot(zw[ok, 0] - zv[idx[ok], 0], zw[ok, 1] - zv[idx[ok], 1])
    st = slip_true[ok]
    print(f'  score |ruedas-VIO|: sin slip real p50 {np.percentile(score[~st], 50):.3f} p95 {np.percentile(score[~st], 95):.3f} p99 {np.percentile(score[~st], 99):.3f}' +
          (f' | con slip real p5 {np.percentile(score[st], 5):.3f} p50 {np.percentile(score[st], 50):.3f}' if st.sum() > 50 else ''))
    for thr in (0.08, 0.10, 0.12, 0.15, 0.20):
        det = score > thr
        fp = (det & ~st).sum() / max(1, (~st).sum())
        tp = (det & st).sum() / max(1, st.sum())
        print(f'    umbral {thr:.2f}: falsos positivos {100 * fp:5.1f} %  deteccion {100 * tp:5.1f} %')
