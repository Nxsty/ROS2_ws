import glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q_recalc import recompute_P, nees, wrap
P0 = [1e-6, 1e-6, 1e-6]
groups = {'fusión (r2)': 'r2_*_all_r[123]', 'sin VIO': None}
nv = sorted(glob.glob('evaluation_results/r1_*_no_vio_r1_2*_data.npz') + glob.glob('evaluation_results/p4_*_no_vio_r*_data.npz') + glob.glob('evaluation_results/p5_*_no_vio_r*_data.npz'))
files = {'fusion': sorted(glob.glob('evaluation_results/r2_*_all_r[123]_2*_data.npz')), 'sin_vio': nv}
for gname, fl in files.items():
    A = {'th': [], 'p': []}
    for f in fl:
        d = np.load(f, allow_pickle=True); s = d['ekf_state']; gt = d['gt']
        Pn = recompute_P(s, [0, 0, 0], P0)
        n, t, e = nees(s, Pn, gt, [2], t_from=0.5)
        k = np.clip(np.searchsorted(s[:, 0], gt[:, 0]), 0, len(s) - 1)
        A['th'].append((t, e[:, 0] ** 2, Pn[np.clip(np.searchsorted(s[:, 0], s[0, 0] + t), 0, len(s) - 1), 2, 2]))
        n2, t2, e2 = nees(s, Pn, gt, [0, 1], t_from=0.5)
        kk = np.clip(np.searchsorted(s[:, 0], s[0, 0] + t2), 0, len(s) - 1)
        A['p'].append((t2, np.sum(e2 ** 2, 1) / 2, 0.5 * (Pn[kk, 0, 0] + Pn[kk, 1, 1])))
    for key in ('th', 'p'):
        t = np.concatenate([a[0] for a in A[key]]); e2 = np.concatenate([a[1] for a in A[key]]); P = np.concatenate([a[2] for a in A[key]])
        r = np.maximum(e2 - P, 0)            # varianza no explicada por la propagación de v y ω
        q_ls = np.sum(r * t) / np.sum(t ** 2)  # ajuste r ≈ q t
        q_mean = np.sum(r) / np.sum(t)
        print(f'{gname:8s} {key:2s}: n_corridas {len(A[key])}  NEES con Q=0: {np.mean(e2/P):9.2f}  explicada por P {np.sum(np.minimum(e2,P))/np.sum(e2)*100:5.1f} %   q(LS) {q_ls:.2e}  q(media) {q_mean:.2e}')
