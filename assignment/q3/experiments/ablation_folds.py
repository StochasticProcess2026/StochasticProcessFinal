"""逐个滚动折（8 个 32 天区间）的消融结果，用于检查特征组收益的稳健性。
输出 experiments/ablation_folds.csv
"""
import sys
sys.path.insert(0, 'experiments')
import numpy as np, pandas as pd
import final_eval as F

fixed = {s: np.array([1.0, 0.03, -0.30, 0.0, 0.0]) for s in 'ABC'}
D = F.add_feats(F.Dall, fixed, spans=(2, 3, 5, 7))
for s, d in D.groupby('site'):
    d = d.sort_values('doy'); k = d.k.to_numpy(); idx = d.index
    for W in [1, 2, 3, 5, 7]:
        v = np.full(len(d), np.nan)
        for t in range(7, len(d)):
            v[t] = k[t - W:t].mean()
        D.loc[idx, f'k_mean{W}'] = v


def eval_D(cutoff, days, feats, lam=10.0, beta=0.75):
    tr = F.df[F.df.doy < cutoff]; Acoef = {}
    for s, d in tr.groupby('site'):
        x = d.nwp_ghi.to_numpy() / 1000; y = (d.power_mw / d.capacity_mw).to_numpy()
        Acoef[s] = (x @ y) / (x @ x + 1.0)
    Dtr = D[D.doy < cutoff]
    mods = F.fit_site_models(Dtr, feats, lam) if feats is not None else None
    out = []
    for day in days:
        for s in 'ABC':
            r = D[(D.site == s) & (D.doy == day)].iloc[0]
            g = F.df[(F.df.site == s) & (F.df.doy == day)].sort_values('time')
            cap = g.capacity_mw.iloc[0]; y = g.power_mw.to_numpy()
            p0 = np.clip(Acoef[s] * g.nwp_ghi.to_numpy() / 1000, 0, 1) * cap
            khat = r.kn
            if feats is not None:
                X = np.array([[r[f] for f in feats]])
                if np.isfinite(X).all(): khat = r.kn + F.pred_ridge(mods[s], X)[0]
            factor = np.clip(1 + beta * (khat / max(r.kn, 1e-3) - 1), 0.2, 2.0)
            p = np.clip(p0 * factor, 0, cap)
            out.append(np.abs(p - y).mean() / cap * 100)
    return np.mean(out)


sets = {
    'Baseline': None,
    'Forecast only': ['kn'],
    '1-day lag': ['kn', 'k_mean1'],
    '3-day mean': ['kn', 'k_mean3'],
    '7-day mean': ['kn', 'k_mean7'],
    '7-day lags': ['kn'] + [f'k_l{i}' for i in range(1, 8)],
    'Multi-EWMA': ['kn', 'k_ewm2', 'k_ewm3', 'k_ewm5', 'k_ewm7'],
}
folds = [(90, 122), (122, 154), (154, 186), (186, 218), (218, 250), (250, 282), (282, 314), (314, 346)]
rows = []
for name, fs in sets.items():
    rec = {'method': name}
    for a, b in folds:
        rec[f'fold{a}'] = eval_D(a, list(range(a, min(b, 365))), fs, 10.0, 0.75)
    rows.append(rec)
T = pd.DataFrame(rows)
T['mean'] = T.drop(columns=['method']).mean(1)
T['worst_fold'] = T.drop(columns=['method']).max(1)
T.to_csv('experiments/ablation_folds.csv', index=False)
print(T.round(3).to_string(index=False))
