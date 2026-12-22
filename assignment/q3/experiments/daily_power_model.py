import sys; sys.path.insert(0,'experiments')
import numpy as np, pandas as pd
import pipeline_cv2 as P, eval_grid as G
DR=G.DR
folds=[(120,152),(152,184),(184,216),(216,248),(248,280),(280,312),(312,344)]
# precompute per fold baseline M0 and daily tables
def run(feat_fn,lam=10.0,fit_site=True):
    errs={s:[] for s in 'ABC'}; daily_pred=[]
    for a,b in folds:
        tr=P.df[P.df.doy<a]
        M0={}
        for s,d in tr.groupby('site'):
            x=d.nwp_ghi.to_numpy()/1000; y=(d.power_mw/d.capacity_mw).to_numpy(); M0[s]=(x@y)/(x@x+1.0)
        dtr=DR[DR.doy<a].copy(); dtr['p0']=dtr.apply(lambda r:M0[r.site]*r.nsum/96,axis=1)
        Ftr=feat_fn(dtr); ytr=dtr.pmean.to_numpy()
        ok=np.isfinite(Ftr).all(1); Ftr=Ftr[ok]; ytr=ytr[ok]
        # standardize with intercept
        mu=Ftr.mean(0); sd=Ftr.std(0)+1e-9; Z=(Ftr-mu)/sd; Z=np.c_[np.ones(len(Z)),Z]
        A=Z.T@Z+lam*np.eye(Z.shape[1]); A[0,0]-=lam
        c=np.linalg.solve(A,Z.T@ytr)
        dte=DR[(DR.doy>=a)&(DR.doy<b)].copy(); dte['p0']=dte.apply(lambda r:M0[r.site]*r.nsum/96,axis=1)
        Fte=feat_fn(dte); pred=c[0]+((Fte-mu)/sd)@c[1:]
        for (_,r),ph in zip(dte.iterrows(),pred):
            g=P.df[(P.df.site==r.site)&(P.df.date==r.date)].sort_values('time')
            cap=g.capacity_mw.iloc[0]; p0=np.clip(M0[r.site]*g.nwp_ghi.to_numpy()/1000,0,1)*cap
            scale=ph/max(r.p0,1e-6); p=p0*scale
            errs[r.site].append(np.abs(p-g.power_mw.to_numpy()).mean()/cap*100)
    per={s:np.mean(v) for s,v in errs.items()}
    return per,np.mean(list(per.values()))
featsets={
 'p0':lambda d:d[['p0']].to_numpy(),
 'p0+p0sq':lambda d:np.c_[d.p0,d.p0**2],
 'p0+kewm':lambda d:np.c_[d.p0,d.k_ewm2],
 'p0+kn':lambda d:np.c_[d.p0,d.kn],
 'p0+hist7':lambda d:np.column_stack([d.p0.to_numpy()]+[d[f'k_l{i}'].to_numpy() for i in range(1,8)]),
 'p0+kewm+temp':lambda d:np.c_[d.p0,d.k_ewm2,d.nt_mean],
 'p0+kn+kewm':lambda d:np.c_[d.p0,d.kn,d.k_ewm2],
 'p0sq+kn+kewm':lambda d:np.c_[d.p0,d.p0**2,d.kn,d.k_ewm2],
}
for name,fn in featsets.items():
    for lam in [1.0,10.0]:
        per,avg=run(fn,lam); print('%-16s lam %-4s avg %.4f per %s'%(name,lam,avg,{k:round(v,3) for k,v in per.items()}))
