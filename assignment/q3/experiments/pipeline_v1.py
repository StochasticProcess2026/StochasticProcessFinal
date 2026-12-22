import sys; sys.path.insert(0,'experiments')
from harness import *
# Build daily table for each site from any df
def daily_table(df):
    df=df.copy(); df['date']=df.time.dt.normalize()
    all=[]
    for s,d in df.groupby('site'):
        g=d.groupby('date')
        day=pd.DataFrame({'lmd':g.lmd_ghi.sum()/1000,'nwp':g.nwp_ghi.sum()/1000,'lt':g.lmd_temp.mean(),'nt':g.nwp_temp.mean(),
                          'power':g.power_mw.sum()/1000,'cap':g.capacity_mw.first()}).reset_index()
        day['doy']=(day.date-pd.Timestamp('2025-01-01')).dt.days
        day['site']=s
        all.append(day)
    D=pd.concat(all,ignore_index=True)
    # fit seasonal harmonics per site (needs full year; use train only)
    return D

def fit_season(D_fit):
    out={}
    for s,d in D_fit.groupby('site'):
        doy=d.doy.to_numpy()
        Xs=np.c_[np.ones(len(d)),np.sin(2*np.pi*doy/365),np.cos(2*np.pi*doy/365),np.sin(4*np.pi*doy/365),np.cos(4*np.pi*doy/365)]
        top=d.lmd>=d.lmd.quantile(0.7); topn=d.nwp>=d.nwp.quantile(0.7)
        c=np.linalg.lstsq(Xs[top.to_numpy()],d.lmd.to_numpy()[top.to_numpy()],rcond=None)[0]
        cn=c
        ct=np.linalg.lstsq(Xs,d['lt'].to_numpy(),rcond=None)[0]
        ctn=np.linalg.lstsq(Xs,d['nt'].to_numpy(),rcond=None)[0]
        out[s]=(Xs,c,cn,ct,ctn)
    return out

def add_k(D,season):
    D=D.copy(); k=np.zeros(len(D)); kn=np.zeros(len(D)); cs=np.zeros(len(D)); csn=np.zeros(len(D)); lta=np.zeros(len(D));
    for s,(Xs,c,cn,ct,ctn) in season.items():
        m=(D.site==s).to_numpy(); doy=D.loc[m,'doy'].to_numpy()
        Z=np.c_[np.ones(m.sum()),np.sin(2*np.pi*doy/365),np.cos(2*np.pi*doy/365),np.sin(4*np.pi*doy/365),np.cos(4*np.pi*doy/365)]
        cs[m]=Z@c; csn[m]=Z@cn; k[m]=D.loc[m,'lmd']/cs[m]; kn[m]=D.loc[m,'nwp']/csn[m]
        lta[m]=D.loc[m,'lt'].to_numpy()-(Z@ct)
    D['k']=k; D['kn']=kn; D['cs']=cs; D['csn']=csn; D['lta']=lta
    # lags per site sorted by date
    D=D.sort_values(['site','date']).reset_index(drop=True)
    for s in D.site.unique():
        m=(D.site==s).to_numpy(); idx=np.where(m)[0]
        sub=D.loc[m].reset_index(drop=True)
        for l in range(1,8):
            D.loc[idx,f'k_l{l}']=sub.k.shift(l).to_numpy()
            D.loc[idx,f'kn_l{l}']=sub.kn.shift(l).to_numpy()
            D.loc[idx,f'ek_l{l}']=(sub.k-sub.kn).shift(l).to_numpy()
            D.loc[idx,f'lta_l{l}']=sub.lta.shift(l).to_numpy()
        D.loc[idx,'k_roll7']=sub.k.rolling(7).mean().shift(1).to_numpy()
        D.loc[idx,'kn_roll7']=sub.kn.rolling(7).mean().shift(1).to_numpy()
        D.loc[idx,'ek_roll7']=(sub.k-sub.kn).rolling(7).mean().shift(1).to_numpy()
    D['ek']=D.k-D.kn
    D['sin1']=np.sin(2*np.pi*D.doy/365); D['cos1']=np.cos(2*np.pi*D.doy/365)
    return D

def ridge_fit(X,y,lam=5.0):
    mu=X.mean(0); sd=X.std(0)+1e-9; Z=(X-mu)/sd; Z=np.c_[np.ones(len(Z)),Z]
    A=Z.T@Z+lam*np.eye(Z.shape[1]); A[0,0]-=lam
    c=np.linalg.solve(A,Z.T@y); return (mu,sd,c)
def ridge_pred(model,X):
    mu,sd,c=model; return c[0]+((X-mu)/sd)@c[1:]

FEATS=['kn','sin1','cos1','k_roll7','kn_roll7','ek_roll7','k_l1','ek_l1','lta_l1']

if __name__=='__main__':
    tr=train[train.time<CUTOFF].copy(); va=train[train.time>=CUTOFF].copy()
    Dtr=daily_table(tr); season=fit_season(Dtr)
    Dd=add_k(daily_table(train),season)  # all days for features, but only train days used fit
    Dtrf=Dd[(Dd.date<CUTOFF)].dropna().reset_index(drop=True)
    print('train days',len(Dtrf))
    mods={s:ridge_fit(Dtrf[Dtrf.site==s][FEATS].to_numpy(),Dtrf[Dtrf.site==s].ek.to_numpy(),lam=5.0) for s in 'ABC'}
    # power map on lmd trained on tr
    PM={}
    for s,d in tr.groupby('site'):
        x=d.lmd_ghi.to_numpy()/1000; t=d.lmd_temp.to_numpy()/30; y=(d.power_mw/d.capacity_mw).to_numpy()
        F=np.c_[x,x**2,x*t]; c=np.linalg.lstsq(F,y,rcond=None)[0]; PM[s]=c
    def pred(s,h,f,K=FEATS):
        # f columns site,time,capacity,nwp_ghi,nwp_temp
        day=f.time.dt.normalize().iloc[0]; doy=(day-pd.Timestamp('2025-01-01')).days
        Xs,c,cn,ct,ctn=season[s]; Z=np.array([1,np.sin(2*np.pi*doy/365),np.cos(2*np.pi*doy/365),np.sin(4*np.pi*doy/365),np.cos(4*np.pi*doy/365)])
        cs=Z@c; csn=Z@cn
        nsum=f.nwp_ghi.sum()/1000; kn=nsum/csn
        # history lags from Dd row of that date
        row=Dd[(Dd.site==s)&(Dd.date==day)].iloc[0]
        xrow={**row.to_dict(),'kn':kn}
        X=np.array([[xrow[k] for k in K]])
        ekhat=ridge_pred(mods[s],X)[0]
        khat=kn+ekhat
        ratio=khat*cs/max(nsum,1e-6)
        lmd=np.clip(f.nwp_ghi.to_numpy()*ratio,0,1200)
        x=lmd/1000; t=f.nwp_temp.to_numpy()/30; F=np.c_[x,x**2,x*t]
        return np.clip(F@PM[s],0,None)*f.capacity_mw.to_numpy()
    per,avg=nmae(CASES,lambda s,h,t:pred(s,h,t))
    report('daily k ridge + lmd scale',per,avg)
    # kn only (no history)
    def pred_kn(s,h,f):
        day=f.time.dt.normalize().iloc[0]; doy=(day-pd.Timestamp('2025-01-01')).days
        Xs,c,cn,ct,ctn=season[s]; Z=np.array([1,np.sin(2*np.pi*doy/365),np.cos(2*np.pi*doy/365),np.sin(4*np.pi*doy/365),np.cos(4*np.pi*doy/365)])
        cs=Z@c; csn=Z@cn; nsum=f.nwp_ghi.sum()/1000; kn=nsum/csn
        ratio=kn*cs/max(nsum,1e-6)  # = cs/csn
        lmd=f.nwp_ghi.to_numpy()*ratio; x=lmd/1000; t=f.nwp_temp.to_numpy()/30; F=np.c_[x,x**2,x*t]
        return np.clip(F@PM[s],0,None)*f.capacity_mw.to_numpy()
    per,avg=nmae(CASES,lambda s,h,t:pred_kn(s,h,t)); report('kn scale only',per,avg)
    # print per-case k actual, kn, khat
    for s,h,t in CASES:
        day=t.time.dt.normalize().iloc[0]
        row=Dd[(Dd.site==s)&(Dd.date==day)].iloc[0]
        xrow={**row.to_dict()}
        print(s,day.date(),'k_act %.3f kn %.3f khat?'%(row.k,row.kn))

    def pred_truek(s,h,f):
        day=f.time.dt.normalize().iloc[0]; doy=(day-pd.Timestamp('2025-01-01')).days
        Xs,c,cn,ct,ctn=season[s]; Z=np.array([1,np.sin(2*np.pi*doy/365),np.cos(2*np.pi*doy/365),np.sin(4*np.pi*doy/365),np.cos(4*np.pi*doy/365)])
        cs=Z@c; row=Dd[(Dd.site==s)&(Dd.date==day)].iloc[0]
        ratio=row.k*cs/max(f.nwp_ghi.sum()/1000,1e-6)
        lmd=np.clip(f.nwp_ghi.to_numpy()*ratio,0,1200)
        x=lmd/1000; tt=f.nwp_temp.to_numpy()/30; F=np.c_[x,x**2,x*tt]
        return np.clip(F@PM[s],0,None)*f.capacity_mw.to_numpy()
    per,avg=nmae(CASES,pred_truek); report('true k scale',per,avg)
    # per case compare ridge pred khat
    print('per-case diagnostics:')
    for s,h,t in CASES:
        day=t.time.dt.normalize().iloc[0]; row=Dd[(Dd.site==s)&(Dd.date==day)].iloc[0]
        Xs,c,cn,ct,ctn=season[s]; doy=(day-pd.Timestamp('2025-01-01')).days
        Z=np.array([1,np.sin(2*np.pi*doy/365),np.cos(2*np.pi*doy/365),np.sin(4*np.pi*doy/365),np.cos(4*np.pi*doy/365)])
        cs=Z@c; csn=Z@cn; kn=t.nwp_ghi.sum()/1000/csn
        xrow={**row.to_dict(),'kn':kn}
        X=np.array([[xrow[k] for k in FEATS]])
        ekhat=ridge_pred(mods[s],X)[0]
        p=pred(s,h,t); cap=t.capacity_mw.iloc[0]
        print(s,day.date(),'k %.3f kn %.3f khat %.3f ek %.3f ekhat %.3f nMAE %.2f'%(row.k,kn,kn+ekhat,row.k-row.kn,ekhat,np.abs(p-t.power_mw.to_numpy()).mean()/cap*100))
