import sys; sys.path.insert(0,'experiments')
import numpy as np, pandas as pd
import pipeline_cv2 as P, eval_grid as G
Do=G.add_ewm(G.make_daily('past',333))
DR=G.DR
def fit_pred_official(feat_fn,lam=1.0):
    a=333; tr=P.df[P.df.doy<a]
    M0={}
    for s,d in tr.groupby('site'):
        x=d.nwp_ghi.to_numpy()/1000; y=(d.power_mw/d.capacity_mw).to_numpy(); M0[s]=(x@y)/(x@x+1.0)
    dtr=Do[Do.doy<a].copy(); dtr['p0']=dtr.apply(lambda r:M0[r.site]*r.nsum/96,axis=1)
    Ftr=feat_fn(dtr); ytr=dtr.pmean.to_numpy(); ok=np.isfinite(Ftr).all(1); Ftr=Ftr[ok]; ytr=ytr[ok]
    mu=Ftr.mean(0); sd=Ftr.std(0)+1e-9; Z=(Ftr-mu)/sd; Z=np.c_[np.ones(len(Z)),Z]
    A=Z.T@Z+lam*np.eye(Z.shape[1]); A[0,0]-=lam; c=np.linalg.solve(A,Z.T@ytr)
    dte=Do[Do.doy.isin([340,348,356,364])].copy(); dte['p0']=dte.apply(lambda r:M0[r.site]*r.nsum/96,axis=1)
    Fte=feat_fn(dte); pred=c[0]+((Fte-mu)/sd)@c[1:]
    errs={s:[] for s in 'ABC'}
    for (_,r),ph in zip(dte.iterrows(),pred):
        g=P.df[(P.df.site==r.site)&(P.df.date==r.date)].sort_values('time'); cap=g.capacity_mw.iloc[0]
        p0=np.clip(M0[r.site]*g.nwp_ghi.to_numpy()/1000,0,1)*cap
        p=p0*(ph/max(r.p0,1e-6)); errs[r.site].append(np.abs(p-g.power_mw.to_numpy()).mean()/cap*100)
    per={k:np.mean(v) for k,v in errs.items()}; return per,np.mean(list(per.values()))
sets={
 'p0':lambda d:d[['p0']].to_numpy(),
 'p0+kewm2':lambda d:np.c_[d.p0,d.k_ewm2],
 'p0+kewm2357':lambda d:np.c_[d.p0,d.k_ewm2,d.k_ewm3,d.k_ewm5,d.k_ewm7],
 'p0+hist7':lambda d:np.column_stack([d.p0.to_numpy()]+[d[f'k_l{i}'].to_numpy() for i in range(1,8)]),
 'p0+kewm2+temp':lambda d:np.c_[d.p0,d.k_ewm2,d.nt_mean],
 'p0+kewm2+kn':lambda d:np.c_[d.p0,d.k_ewm2,d.kn],
 'p0+kewm2+p0*kewm':lambda d:np.c_[d.p0,d.k_ewm2,d.p0*d.k_ewm2],
}
for name,fn in sets.items():
    for lam in [0.1,1.0,3.0,10.0]:
        per,avg=fit_pred_official(fn,lam); print('OFF %-18s lam %-4s avg %.4f per %s'%(name,lam,avg,{k:round(v,3) for k,v in per.items()}))
