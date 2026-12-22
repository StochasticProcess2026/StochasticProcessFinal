import sys; sys.path.insert(0,'experiments')
import pandas as pd, numpy as np

df=pd.read_csv('Wanxiang_PV_Student/train.csv',parse_dates=['time'])
df['date']=df.time.dt.normalize()
df['doy']=(df.date-pd.Timestamp('2025-01-01')).dt.days

def daily_table(df):
    rows=[]
    for (s,day),g in df.groupby(['site','date']):
        g=g.sort_values('time'); doy=int((day-pd.Timestamp('2025-01-01')).days)
        ng=g.nwp_ghi.to_numpy(); lg=g.lmd_ghi.to_numpy(); nt=g.nwp_temp.to_numpy(); lt=g.lmd_temp.to_numpy(); p=g.power_mw.to_numpy(); cap=float(g.capacity_mw.iloc[0])
        rows.append(dict(site=s,date=day,doy=doy,cap=cap,nsum=ng.sum()/1000,lsum=lg.sum()/1000,nwp_mean=ng.mean(),lmd_mean=lg.mean(),
                         nmax=ng.max(),nstd=ng.std(),nrough=np.abs(np.diff(ng)).mean(),ncv=ng.std()/max(ng.mean(),1e-9),
                         nt_mean=nt.mean(),nt_std=nt.std(),lt_mean=lt.mean(),
                         diff_mae=np.abs(ng-lg).mean(),diff_rmse=np.sqrt(((ng-lg)**2).mean()),
                         psum=p.sum()/1000, pmean=p.mean()/cap))
    return pd.DataFrame(rows).sort_values(['site','date']).reset_index(drop=True)

Dall=daily_table(df)
Dall['sin1']=np.sin(2*np.pi*Dall.doy/365); Dall['cos1']=np.cos(2*np.pi*Dall.doy/365)
Dall['sin2']=np.sin(4*np.pi*Dall.doy/365); Dall['cos2']=np.cos(4*np.pi*Dall.doy/365)

def add_season_and_lags(Dall, cutoff_doy=None, cs_mode='clim'):
    parts=[]
    for s,d in Dall.groupby('site'):
        d=d.sort_values('date').reset_index(drop=True)
        Xall=np.c_[np.ones(len(d)),d.sin1,d.cos1,d.sin2,d.cos2]
        if cs_mode=='clim':
            fit_d=d
        else:
            fit_d=d[d.doy<cutoff_doy]
        Xf=np.c_[np.ones(len(fit_d)),fit_d.sin1,fit_d.cos1,fit_d.sin2,fit_d.cos2]
        top=(fit_d.lsum>=fit_d.lsum.quantile(0.7)).to_numpy()
        c=np.linalg.lstsq(Xf[top],fit_d.lsum.to_numpy()[top],rcond=None)[0]
        d['cs']=Xall@c
        d['k']=d.lsum/d.cs; d['kn']=d.nsum/d.cs; d['ek']=d.k-d.kn
        new={}
        for l in range(1,8):
            new[f'k_l{l}']=d.k.shift(l).to_numpy()
            new[f'kn_l{l}']=d.kn.shift(l).to_numpy()
            new[f'ek_l{l}']=(d.k-d.kn).shift(l).to_numpy()
        new['k_roll3']=d.k.rolling(3).mean().shift(1).to_numpy()
        new['k_roll7']=d.k.rolling(7).mean().shift(1).to_numpy()
        new['ek_roll3']=(d.k-d.kn).rolling(3).mean().shift(1).to_numpy()
        new['ek_roll7']=(d.k-d.kn).rolling(7).mean().shift(1).to_numpy()
        new['kn_roll7']=d.kn.rolling(7).mean().shift(1).to_numpy()
        d=pd.concat([d,pd.DataFrame(new)],axis=1)
        parts.append(d)
    return pd.concat(parts,ignore_index=True)

def fit_ridge(X,y,lam=10.0):
    mu=X.mean(0); sd=X.std(0)+1e-9; Z=(X-mu)/sd; Z=np.c_[np.ones(len(Z)),Z]
    A=Z.T@Z+lam*np.eye(Z.shape[1]); A[0,0]-=lam
    c=np.linalg.solve(A,Z.T@y); return mu,sd,c
def pred_ridge(m,X):
    mu,sd,c=m; return c[0]+((X-mu)/sd)@c[1:]

# predict full pipeline for a test block with training cutoff day
def eval_block(df, Dwith, start, end, feats, lam=100.0, mode='scale', use_hist=True, fit_site=True):
    """train on rows with doy < start; predict test days start<=doy<end"""
    tr=df[df.doy<start]
    # baseline power coefficients per site
    M0={}
    for s,d in tr.groupby('site'):
        x=d.nwp_ghi.to_numpy()/1000; y=(d.power_mw/d.capacity_mw).to_numpy()
        M0[s]=(x@y)/(x@x+1.0)
    # daily model per site (or pooled)
    if mode=='baseline':
        Dtr=None
    else:/n        Dtr=Dwith[(Dwith.doy<start)].dropna(subset=feats+['ek'])
    mods={}
    if mode=='baseline':
        pass
    elif fit_site:
        for s in 'ABC':
            d=Dtr[Dtr.site==s]
            mods[s]=fit_ridge(d[feats].to_numpy(),d.ek.to_numpy(),lam)
    else:
        d=Dtr
        mods['ALL']=fit_ridge(d[feats].to_numpy(),d.ek.to_numpy(),lam)
    # predictions
    out=[]
    test=Dwith[(Dwith.doy>=start)&(Dwith.doy<end)]
    for _,r in test.iterrows():
        s=r.site; day=r.date
        g=df[(df.site==s)&(df.date==day)].sort_values('time')
        p0=np.clip(M0[s]*g.nwp_ghi.to_numpy()/1000,0,1)*g.capacity_mw.to_numpy()
        if mode=='baseline': p=p0
        else:
            rowD=r
            if not use_hist:
                khat=r.kn
            else:
                X=np.array([[r[f] for f in feats]])
                m=mods[s] if fit_site else mods['ALL']
                if not np.isfinite(X).all(): khat=r.kn
                else: khat=r.kn+pred_ridge(m,X)[0]
            p=p0*(khat/max(r.kn,1e-6))
        cap=g.capacity_mw.iloc[0]; y=g.power_mw.to_numpy()
        out.append(dict(site=s,doy=int(r.doy),date=day,nmae=np.abs(p-y).mean()/cap*100,k=r.k,kn=r.kn,khat=(r.kn if mode=='baseline' else khat)))
    return pd.DataFrame(out)

if __name__=='__main__':
    folds=[(120,152),(152,184),(184,216),(216,248),(248,280),(280,312),(312,344)]
    # precompute Dwith per fold cutoff
    configs=[('baseline',None,False,True)]
    for name,feats in [('fore',['kn']),('fore+hist7',['kn']+[f'k_l{i}' for i in range(1,8)]),
                       ('fore+hist3',['kn']+[f'k_l{i}' for i in range(1,4)]),
                       ('fore+roll',['kn','k_roll3','k_roll7','ek_roll3','ek_roll7','kn_roll7']),
                       ('fore+hist7+roll',['kn']+[f'k_l{i}' for i in range(1,8)]+['k_roll3','k_roll7','ek_roll3','ek_roll7','kn_roll7'])]:
        for lam in [30.0,100.0,300.0]:
            res=[]
            for (a,b) in folds:
                Dw=add_season_and_lags(Dall,a)
                r=eval_block(df,Dw,a,b,feats,lam=lam,mode='scale',use_hist=True,fit_site=True)
                r['fold']=a; res.append(r)
            R=pd.concat(res,ignore_index=True)
            per_site=R.groupby('site').nmae.mean().round(4).to_dict()
            print('%-20s lam %-5s avg nMAE %.4f per %s | daily k MAE %.4f (kn %.4f)'%(name,lam,R.nmae.mean(),per_site,np.mean(np.abs(R.khat-R.k)),np.mean(np.abs(R.kn-R.k))))
    # baseline
    res=[]
    for (a,b) in folds:
        Dw=add_season_and_lags(Dall,a)
        r=eval_block(df,Dw,a,b,None,lam=1,mode='baseline',use_hist=False)
        r['fold']=a; res.append(r)
    R=pd.concat(res,ignore_index=True)
    print('%-20s avg nMAE %.4f per %s'%('baseline',R.nmae.mean(),R.groupby('site').nmae.mean().round(4).to_dict()))
