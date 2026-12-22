"""汇总实验报告所需的确切统计量（描述统计、误差分解 oracle、显著性检验）。
仅读取既有数据与 experiments/*.csv，输出 experiments/report_stats.txt。
运行：python experiments/report_stats.py（工作目录=期末作业根目录）
"""
import sys
sys.path.insert(0, 'experiments')
sys.path.insert(0, 'Wanxiang_PV_Student')
import numpy as np
import pandas as pd
from scipy import stats
import final_eval as F

out = []
def P(*a):
    s = ' '.join(str(x) for x in a)
    out.append(s); print(s)

df = F.df
fixed = {s: np.array([1.0, 0.03, -0.30, 0.0, 0.0]) for s in 'ABC'}
D = F.add_feats(F.Dall, fixed, spans=(2, 3, 5, 7))

# ================= 1. 数据与描述统计 =================
P('=' * 20, '1. 数据概况')
P('rows', len(df), 'sites', sorted(df.site.unique()), 'days', df.doy.nunique())
P(df.groupby('site').agg(cap=('capacity_mw', 'first'), n=('power_mw', 'size'),
                          pmean=('power_mw', 'mean'), pmax=('power_mw', 'max')).round(2).to_string())
P('time range', df.time.min(), df.time.max())
P('k stats (fixed envelope):')
for s, d in D.groupby('site'):
    q = d.k.quantile([.1, .5, .9]).round(1).to_dict()
    P(f"  {s}: mean {d.k.mean():.2f} std {d.k.std():.2f} p10/50/90 {q}")
r = D.kn / D.k
P('kn/k ratio: mean %.3f median %.3f p10 %.3f p90 %.3f' % (r.mean(), r.median(), r.quantile(.1), r.quantile(.9)))
P('corr(kn,k) %.3f, R2 %.3f' % (np.corrcoef(D.kn, D.k)[0, 1], np.corrcoef(D.kn, D.k)[0, 1] ** 2))
for s, d in D.groupby('site'):
    P(f"  site {s}: corr(kn,k) {np.corrcoef(d.kn, d.k)[0,1]:.3f}  mean|log(k/kn)| {(np.log(d.k/d.kn)).abs().mean():.3f}")
# 持续性
P('persistence (by site): acf1(k), acf1(kn), acf1(ek), corr(ek_t, ek_{t-1})')
for s, d in D.groupby('site'):
    d = d.sort_values('doy')
    k = d.k.to_numpy(); kn = d.kn.to_numpy(); ek = k - kn
    acf = lambda v: np.corrcoef(v[1:], v[:-1])[0, 1]
    P(f"  {s}: k {acf(k):.3f}  kn {acf(kn):.3f}  ek {acf(ek):.3f}")
P('across-day: pooled corr(k_t, k_{t-1}) within site %.3f' % np.mean([
    np.corrcoef(d.sort_values('doy').k.to_numpy()[1:], d.sort_values('doy').k.to_numpy()[:-1])[0, 1] for _, d in D.groupby('site')]))

# ================= 2. 误差分解（oracle） =================
P('=' * 20, '2. 误差分解 oracle (nMAE %)')
folds = [(90, 122), (122, 154), (154, 186), (186, 218), (218, 250), (250, 282), (282, 314), (314, 346)]
tests = {'official': (333, [340, 348, 356, 364]),
         'rolling': (None, None)}


def run_oracle(cutoff, days):
    tr = df[df.doy < cutoff] if cutoff is not None else df
    Acoef, ideal = {}, {}
    for s, d in tr.groupby('site'):
        x = d.nwp_ghi.to_numpy() / 1000
        y = (d.power_mw / d.capacity_mw).to_numpy()
        Acoef[s] = (x @ y) / (x @ x + 1.0)
        # ideal physics proxy fitted on lmd + lmd_temp (daytime only)
        xl = d.lmd_ghi.to_numpy() / 1000
        T = d.lmd_temp.to_numpy() / 10.0
        m = (xl > 0.02)
        X = np.c_[np.ones(m.sum()), xl[m], xl[m] ** 2, T[m], xl[m] * T[m]]
        b = np.linalg.lstsq(X, y[m], rcond=None)[0]
        ideal[s] = b
    rows = []
    for day in days:
        for s in 'ABC':
            drow = D[(D.site == s) & (D.doy == day)].iloc[0]
            g = df[(df.site == s) & (df.doy == day)].sort_values('time')
            cap = g.capacity_mw.iloc[0]
            y = g.power_mw.to_numpy()
            x = g.nwp_ghi.to_numpy() / 1000
            p0 = np.clip(Acoef[s] * x, 0, 1) * cap
            k, kn = drow.k, drow.kn
            nm = lambda p: np.abs(np.clip(p, 0, cap) - y).mean() / cap * 100
            rec = dict(site=s, doy=day, base=nm(p0),
                       ktrue_b1=nm(p0 * np.clip(k / kn, 0.2, 3)),
                       ktrue_b075=nm(p0 * np.clip(1 + 0.75 * (k / kn - 1), 0.2, 2.0)),
                       shape_oracle=nm(p0 * (y.sum() / p0.sum())),
                       lmd_oracle=nm(np.clip((lambda b: b[0] + b[1] * g.lmd_ghi.to_numpy() / 1000 + b[2] * (g.lmd_ghi.to_numpy() / 1000) ** 2 + b[3] * g.lmd_temp.to_numpy() / 10 + b[4] * (g.lmd_ghi.to_numpy() / 1000) * (g.lmd_temp.to_numpy() / 10))(ideal[s]), 0, 1) * cap))
            rows.append(rec)
    return pd.DataFrame(rows)


Oo = run_oracle(333, [340, 348, 356, 364])
P('-- official (12 samples) --')
P(Oo.drop(columns=['site', 'doy']).mean().round(4).to_dict())
Rr = pd.concat([run_oracle(a, list(range(a, b))) for a, b in folds])
P('-- rolling (768 site-days) --')
P(Rr.drop(columns=['site', 'doy']).mean().round(4).to_dict())
# 基线逐日误差与 k/kn 的关系
R = pd.read_csv('experiments/full_eval_days.csv')
M = R.merge(Rr[['site', 'doy', 'base', 'shape_oracle']], on=['site', 'doy'], how='left')
# D 的 k,kn merge
M = M.merge(D[['site', 'doy', 'k', 'kn']], on=['site', 'doy'], how='left')
M['logratio'] = np.log(M.k / M.kn)
P('corr(day nMAE_base, |log(k/kn)|): %.3f' % np.corrcoef(M.nmae_base, M.logratio.abs())[0, 1])
P('corr(day mean bias/true, k/kn-1): %.3f' % np.corrcoef((M.pred_mean - M.true_mean) / M.true_mean, M.k / M.kn - 1)[0, 1])
P('base day total ratio pred/true: mean %.3f p10 %.3f p90 %.3f' % ((M.pred_mean / M.true_mean).mean(), (M.pred_mean / M.true_mean).quantile(.1), (M.pred_mean / M.true_mean).quantile(.9)))
# 误差分解：baseline 中由日偏置解释的比例
P('baseline %.4f -> shape oracle %.4f (shape-only residual, %.1f%% of baseline)' % (
    M.nmae_base.mean(), M.shape_oracle.mean(), M.shape_oracle.mean() / M.nmae_base.mean() * 100))
P('baseline %.4f -> k_hat=k,beta=.75 %.4f' % (M.nmae_base.mean(), Oo.ktrue_b075.mean() if False else Rr.ktrue_b075.mean()))
P('baseline %.4f -> k_hat=k,beta=1 %.4f' % (M.nmae_base.mean(), Rr.ktrue_b1.mean()))
P('lmd oracle rolling %.4f; official %.4f' % (Rr.lmd_oracle.mean(), Oo.lmd_oracle.mean()))

# ================= 3. 消融表 与 k 预测 MAE =================
P('=' * 20, '3. 消融与 k 预测')
A = pd.read_csv('experiments/ablation_table.csv')
P(A.round(4).to_string(index=False))
# baseline 的 k 预测 MAE（预测 k = kn）
for tag, cutoff, days in [('official', 333, [340, 348, 356, 364]), ('rolling', None, None)]:
    if tag == 'rolling':
        sub = pd.concat([D[(D.doy >= a) & (D.doy < b)] for a, b in folds])
    else:
        sub = D[D.doy.isin(days)]
    P(tag, 'baseline kn kMAE=%.4f' % np.abs(sub.kn - sub.k).mean(), 'rel=%.2f%%' % (np.abs(sub.kn - sub.k).mean() / sub.k.mean() * 100))

# ================= 4. 显著性检验 =================
P('=' * 20, '4. 显著性检验')


def paired(a, b, name):
    a = np.asarray(a, float); b = np.asarray(b, float); d = b - a
    n = len(d)
    t, p = stats.ttest_rel(b, a)
    try:
        w, pw = stats.wilcoxon(b, a)
    except Exception:
        pw = np.nan
    ci = stats.t.interval(0.95, n - 1, loc=d.mean(), scale=stats.sem(d))
    P(f'{name}: n={n}  base={a.mean():.4f} sol={b.mean():.4f} diff={d.mean():.4f} (95%CI {ci[0]:.4f},{ci[1]:.4f}) '
      f't={t:.2f} p={p:.2g} wilcoxon_p={pw:.2g} win={np.mean(d>0)*100:.1f}% tie={np.mean(d==0)*100:.1f}%')


# rolling: site-day
paired(M.nmae_base, M.nmae_sol, 'rolling site-day')
# rolling: day (3-site mean)
Md = M.groupby('doy').agg(base=('nmae_base', 'mean'), sol=('nmae_sol', 'mean'), sn=('nmae_sn', 'mean'))
paired(Md.base, Md.sol, 'rolling day-mean (n=256)')
# rolling: fold (3-site x 32-day mean)
Mf = M.groupby('fold').agg(base=('nmae_base', 'mean'), sol=('nmae_sol', 'mean'), sn=('nmae_sn', 'mean'))
P('by fold:\n' + Mf.round(4).to_string())
paired(Mf.base, Mf.sol, 'rolling fold-mean (n=8)')
# official: 12 samples
O = pd.read_csv('experiments/official_cases.csv')
paired(O.nmae_base, O.nmae_sol, 'official 12 samples')
# official per day mean
Od = O.groupby('date').mean(numeric_only=True)
paired(Od.nmae_base, Od.nmae_sol, 'official day-mean (n=4)')
P('official site means:\n' + O.groupby('site')[['nmae_sn', 'nmae_base', 'nmae_sol']].mean().round(4).to_string())
P('official overall: ' + str(O[['nmae_sn', 'nmae_base', 'nmae_sol']].mean().round(4).to_dict()))
# 分季节检验
def season(doy):
    if doy < 152: return '春季(3-5月)'
    if doy < 244: return '夏季(6-8月)'
    if doy < 335: return '秋季(9-11月)'
    return '冬季(12月)'
M['season'] = M.doy.apply(season)
for sn, g in M.groupby('season'):
    d = g.nmae_base - g.nmae_sol
    t, p = stats.ttest_rel(g.nmae_base, g.nmae_sol)
    P(f'  {sn}: n={len(g)} base={g.nmae_base.mean():.4f} sol={g.nmae_sol.mean():.4f} rel={(g.nmae_base.mean()-g.nmae_sol.mean())/g.nmae_base.mean()*100:+.1f}% t={t:.2f} p={p:.3g} win={(d>0).mean()*100:.0f}%')

# ================= 5. 参数敏感表 =================
P('=' * 20, '5. beta / lambda')
P(pd.read_csv('experiments/beta_table.csv').round(4).to_string(index=False))
P(pd.read_csv('experiments/lambda_table.csv').round(4).to_string(index=False))
P(pd.read_csv('experiments/today_jump_table.csv').round(3).to_string(index=False))
P(pd.read_csv('experiments/past_std_table.csv').round(3).to_string(index=False))

# ================= 6. 官方分样本 =================
P('=' * 20, '6. official cases')
P(O.round(3).to_string(index=False))

open('experiments/report_stats.txt', 'w', encoding='utf-8').write('\n'.join(out))
print('\nsaved experiments/report_stats.txt')
