import sys; sys.path.insert(0,'experiments')
import numpy as np, pandas as pd
import pipeline_cv2 as P, eval_grid as G

folds=[(120,152),(152,184),(184,216),(216,248),(248,280),(280,312),(312,344)]
Do=G.add_ewm(G.make_daily('past',333))
DR=G.DR
# power models lin
Moff=G.fit_power(P.df[P.df.doy<333],'lin')
Mfold={a:G.fit_power(P.df[P.df.doy<a],'lin') for a,b in folds}

cands={
 'k_ewm2':['kn','k_ewm2'],
 'k_ewm3':['kn','k_ewm3'],
 'k_ewm5':['kn','k_ewm5'],
 'k_l1':['kn','k_l1'],
 'k_l2':['kn','k_l2'],
 'ewm2357':['kn','k_ewm2','k_ewm3','k_ewm5','k_ewm7'],
 'ewm2_5':['kn','k_ewm2','k_ewm5'],
 'l1_3':['kn','k_l1','k_l2','k_l3'],
 'l1_7':['kn']+[f'k_l{i}' for i in range(1,8)],
 'ewm2_k1':['kn','k_ewm2','k_l1'],
 'ewm2_season':['kn','k_ewm2','sin1','cos1'],
 'ewm2_ek2':['kn','k_ewm2','ek_ewm2'],
 'ewm2_roll7':['kn','k_ewm2','k_roll7'],
}
print('%-14s %-5s | OFF_nMAE OFF_kMAE | ROLL_nMAE ROLL_kMAE'%('feats','lam'))
for name,feats in cands.items():
    for lam in [10.0,30.0,100.0,300.0,1000.0]:
        # official
        recs=G.collect(Do,P.df,333,400,None,feats,lam)
        recs=[r for r in recs if r['doy'] in (340,348,356,364)]
        errs={s:[] for s in 'ABC'}; kerr=[]
        for r in recs:
            p0=G.pred_power(Moff,r['site'],r['g'])
            ratio=r['khat']/max(r['kn'],1e-6); p=p0*(1+0.75*(ratio-1))
            errs[r['site']].append(np.abs(p-r['y']).mean()/r['cap']*100); kerr.append(abs(r['khat']-r['k']))
        off_nmae=np.mean([np.mean(v) for v in errs.values()]); off_k=np.mean(kerr)
        # rolling
        errs={s:[] for s in 'ABC'}; kerr=[]; kbase=[]
        for a,b in folds:
            recs=G.collect(DR,P.df,a,b,None,feats,lam)
            for r in recs:
                p0=G.pred_power(Mfold[a],r['site'],r['g']); ratio=r['khat']/max(r['kn'],1e-6); p=p0*(1+0.75*(ratio-1))
                errs[r['site']].append(np.abs(p-r['y']).mean()/r['cap']*100); kerr.append(abs(r['khat']-r['k'])); kbase.append(abs(r['kn']-r['k']))
        roll_nmae=np.mean([np.mean(v) for v in errs.values()]); roll_k=np.mean(kerr); base_k=np.mean(kbase)
        print('%-14s %-5.0f | %.4f %.4f (%+.1f%%) | %.4f %.4f (%+.1f%%)'%(name,lam,off_nmae,off_k,(off_k/np.mean([abs(x) for x in []]) if False else 0),roll_nmae,roll_k,(roll_k/base_k-1)*100))
