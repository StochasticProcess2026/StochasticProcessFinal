import sys; sys.path.insert(0,'experiments')
import numpy as np, pandas as pd
import final_eval as F
fixed={s:np.array([1.0,0.03,-0.30,0.0,0.0]) for s in 'ABC'}
D=F.add_feats(F.Dall,fixed,spans=(2,3,5,7))
# extra window features
for s,d in D.groupby('site'):
    d=d.sort_values('doy'); k=d.k.to_numpy(); idx=d.index
    for W in [1,2,3,5,7]:
        v=np.full(len(d),np.nan)
        for t in range(7,len(d)): v[t]=k[t-W:t].mean()
        D.loc[idx,f'k_mean{W}']=v

def eval_D(Duse, cutoff, days, feats, lam, beta):
    tr=F.df[F.df.doy<cutoff]; Acoef={}
    for s,d in tr.groupby('site'):
        x=d.nwp_ghi.to_numpy()/1000; y=(d.power_mw/d.capacity_mw).to_numpy(); Acoef[s]=(x@y)/(x@x+1.0)
    Dtr=Duse[Duse.doy<cutoff]
    mods=F.fit_site_models(Dtr,feats,lam) if feats is not None else None
    out=[]
    for day in days:
        for s in 'ABC':
            r=Duse[(Duse.site==s)&(Duse.doy==day)].iloc[0]
            g=F.df[(F.df.site==s)&(F.df.doy==day)].sort_values('time'); cap=g.capacity_mw.iloc[0]; y=g.power_mw.to_numpy()
            p0=np.clip(Acoef[s]*g.nwp_ghi.to_numpy()/1000,0,1)*cap
            khat=r.kn
            if feats is not None:
                X=np.array([[r[f] for f in feats]])
                if np.isfinite(X).all(): khat=r.kn+F.pred_ridge(mods[s],X)[0]
            factor=np.clip(1+beta*(khat/max(r.kn,1e-3)-1),0.2,2.0)
            p=np.clip(p0*factor,0,cap)
            out.append(dict(site=s,doy=day,nmae=np.abs(p-y).mean()/cap*100,k=r.k,kn=r.kn,khat=khat))
    return pd.DataFrame(out)

folds=[(90,122),(122,154),(154,186),(186,218),(218,250),(250,282),(282,314),(314,346)]
sets={
 'Baseline (no history)':None,
 'Forecast calibration only':['kn'],
 'History 1 day':['kn','k_mean1'],
 'History 3 days':['kn','k_mean3'],
 'History 7-day mean':['kn','k_mean7'],
 'History 7-day lags':['kn']+[f'k_l{i}' for i in range(1,8)],
 'Multi-EWMA (proposed)':['kn','k_ewm2','k_ewm3','k_ewm5','k_ewm7'],
}
rows=[]
for name,fs in sets.items():
    if fs is None:
        # official baseline
        Ro=pd.DataFrame([dict(site=s,doy=day,nmae=v.k) for v in []]) # fill manually
        off=F.eval_scheme(F.Dall,F.df,333,[340,348,356,364],None,0,0,fixed)
        res_all=[]
        for a,b in folds:
            R=F.eval_scheme(F.Dall,F.df,a,list(range(a,min(b,365))),None,0,0,fixed); res_all.append(R)
        Rr=pd.concat(res_all)
        rows.append(dict(method=name,lam=0,beta=0,off_nMAE=off.nmae.mean(),roll_nMAE=Rr.nmae.mean(),off_kMAE=off.k.abs().mean()*0,roll_kMAE=np.nan))
    else:
        off=eval_D(D,333,[340,348,356,364],fs,10.0,0.75)
        res_all=[]
        for a,b in folds:
            R=eval_D(D,a,list(range(a,min(b,365))),fs,10.0,0.75); res_all.append(R)
        Rr=pd.concat(res_all)
        rows.append(dict(method=name,lam=10,beta=0.75,off_nMAE=off.nmae.mean(),roll_nMAE=Rr.nmae.mean(),
                         off_kMAE=np.mean(np.abs(off.khat-off.k)),roll_kMAE=np.mean(np.abs(Rr.khat-Rr.k)),
                         roll_kbase=np.mean(np.abs(Rr.kn-Rr.k))))
T=pd.DataFrame(rows); T.to_csv('experiments/ablation_table.csv',index=False)
print(T.round(4).to_string(index=False))

# beta sensitivity for proposed features
print('\nBeta sensitivity:')
bs=[]
fs=sets['Multi-EWMA (proposed)']
for beta in [0.0,0.25,0.5,0.75,1.0,1.25]:
    off=eval_D(D,333,[340,348,356,364],fs,10.0,beta)
    rr=pd.concat([eval_D(D,a,list(range(a,min(b,365))),fs,10.0,beta) for a,b in folds])
    bs.append(dict(beta=beta,off=off.nmae.mean(),roll=rr.nmae.mean()))
B=pd.DataFrame(bs); B.to_csv('experiments/beta_table.csv',index=False); print(B.round(4).to_string(index=False))

# lambda sensitivity
print('\nLambda sensitivity:')
ls=[]
for lam in [1.0,3.0,10.0,30.0,100.0]:
    off=eval_D(D,333,[340,348,356,364],fs,lam,0.75)
    rr=pd.concat([eval_D(D,a,list(range(a,min(b,365))),fs,lam,0.75) for a,b in folds])
    ls.append(dict(lam=lam,off=off.nmae.mean(),roll=rr.nmae.mean(),off_k=np.mean(np.abs(off.khat-off.k)),roll_k=np.mean(np.abs(rr.khat-rr.k))))
L=pd.DataFrame(ls); L.to_csv('experiments/lambda_table.csv',index=False); print(L.round(4).to_string(index=False))
