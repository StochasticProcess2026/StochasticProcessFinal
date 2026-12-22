import numpy as np, pandas as pd

df=pd.read_csv('Wanxiang_PV_Student/train.csv',parse_dates=['time'])
df['date']=df.time.dt.normalize()
df['doy']=(df.date-pd.Timestamp('2025-01-01')).dt.days

def daily_table(df):
    rows=[]
    for (s,day),g in df.groupby(['site','date']):
        g=g.sort_values('time'); doy=int((day-pd.Timestamp('2025-01-01')).days)
        ng=g.nwp_ghi.to_numpy(); lg=g.lmd_ghi.to_numpy(); cap=float(g.capacity_mw.iloc[0])
        rows.append(dict(site=s,date=day,doy=doy,nsum=ng.sum()/1000,lsum=lg.sum()/1000,nt_mean=g.nwp_temp.mean()))
    return pd.DataFrame(rows).sort_values(['site','doy']).reset_index(drop=True)

Dall=daily_table(df)

def fit_envelope(Dfit):
    pars={}
    for s,d in Dfit.groupby('site'):
        doy=d.doy.to_numpy()
        X=np.c_[np.ones(len(d)),np.sin(2*np.pi*doy/365),np.cos(2*np.pi*doy/365),np.sin(4*np.pi*doy/365),np.cos(4*np.pi*doy/365)]
        top=(d.lsum>=d.lsum.quantile(0.7)).to_numpy()
        c=np.linalg.lstsq(X[top],d.lsum.to_numpy()[top],rcond=None)[0]
        pars[s]=c
    return pars

def env_val(c,doy):
    doy=np.asarray(doy)
    X=np.c_[np.ones(len(doy)),np.sin(2*np.pi*doy/365),np.cos(2*np.pi*doy/365),np.sin(4*np.pi*doy/365),np.cos(4*np.pi*doy/365)]
    return np.maximum(X@c,1e-3)

def add_feats(D,pars,spans=(2,3,5,7)):
    D=D.copy()
    D['cs']=[env_val(pars[s],d.doy)[i] for s,d in D.groupby('site') for i in range(len(d))]
    # above list comprehension ordering matches group order sorted site,doy; safer loop
    D['cs']=np.nan
    for s,d in D.groupby('site'):
        D.loc[d.index,'cs']=env_val(pars[s],d.doy.to_numpy())
    D['k']=D.lsum/D.cs; D['kn']=D.nsum/D.cs; D['ek']=D.k-D.kn
    for span in spans:
        alpha=2.0/(span+1.0)
        w=np.array([alpha*(1-alpha)**j for j in range(7)]); w=w/w.sum()
        col=np.full(len(D),np.nan)
        for s,d in D.groupby('site'):
            d=d.sort_values('doy'); k=d.k.to_numpy(); idx=d.index.to_numpy()
            for t in range(7,len(d)):
                col[idx[t]]=np.dot(w,k[t-7:t][::-1])
        D[f'k_ewm{span}']=col
    # lags
    for l in range(1,8):
        D[f'k_l{l}']=np.nan
        for s,d in D.groupby('site'):
            d=d.sort_values('doy'); D.loc[d.index,f'k_l{l}']=d.k.shift(l).to_numpy()
    return D

def fit_ridge(X,y,lam):
    mu=X.mean(0); sd=X.std(0)+1e-9; Z=(X-mu)/sd; Z1=np.c_[np.ones(len(Z)),Z]
    A=Z1.T@Z1+lam*np.eye(Z1.shape[1]); A[0,0]-=lam
    c=np.linalg.solve(A,Z1.T@y); return mu,sd,c

def pred_ridge(mod,X):
    mu,sd,c=mod; return c[0]+((X-mu)/sd)@c[1:]

def fit_site_models(Dtr,feats,lam):
    mods={}
    for s,d in Dtr.groupby('site'):
        d=d.dropna(subset=feats+['ek']); mods[s]=fit_ridge(d[feats].to_numpy(),d.ek.to_numpy(),lam)
    return mods

def eval_scheme(Dall_eval, df_test, cutoff, dates_test, feats, lam, beta, cs_pars, cs_for_features=None):
    # fit power coefs and daily model on rows doy<cutoff (train data)
    tr=df_test[df_test.doy<cutoff]
    Acoef={}
    for s,d in tr.groupby('site'):
        x=d.nwp_ghi.to_numpy()/1000; y=(d.power_mw/d.capacity_mw).to_numpy(); Acoef[s]=(x@y)/(x@x+1.0)
    Deval=add_feats(Dall_eval,cs_pars,spans=(2,3,5,7))
    Dtr=Deval[Deval.doy<cutoff]
    mods=fit_site_models(Dtr,feats,lam) if feats is not None else None
    out=[]
    for day in dates_test:
        for s in 'ABC':
            r=Deval[(Deval.site==s)&(Deval.doy==day)].iloc[0]
            g=df_test[(df_test.site==s)&(df_test.doy==day)].sort_values('time')
            cap=g.capacity_mw.iloc[0]; y=g.power_mw.to_numpy()
            p0=np.clip(Acoef[s]*g.nwp_ghi.to_numpy()/1000,0,1)*cap
            khat=r.kn
            if feats is not None:
                X=np.array([[r[f] for f in feats]])
                if np.isfinite(X).all(): khat=r.kn+pred_ridge(mods[s],X)[0]
            ratio=khat/max(r.kn,1e-3)
            factor=1+beta*(ratio-1)
            factor=np.clip(factor,0.2,2.0)
            p=np.clip(p0*factor,0,cap)
            out.append(dict(site=s,doy=day,date=r.date,nmae=np.abs(p-y).mean()/cap*100,
                            k=r.k,kn=r.kn,khat=khat,power_true=y.mean()/cap,power_pred=p.mean()/cap))
    return pd.DataFrame(out)
