import sys; sys.path.insert(0,'experiments')
import pandas as pd, numpy as np
from daydata import build_days

df=pd.read_csv('Wanxiang_PV_Student/train.csv',parse_dates=['time'])
D=build_days(df)
D['sin1']=np.sin(2*np.pi*D.doy/365); D['cos1']=np.cos(2*np.pi*D.doy/365)
D['sin2']=np.sin(4*np.pi*D.doy/365); D['cos2']=np.cos(4*np.pi*D.doy/365)
D['pmean']=D.psum/96
parts=[]
lagcols=['k','kn','lsum','nsum','diff_mae','diff_rmse','lt_mean','nt_mean','lmax','nmax','lcv','ncv','lrough','nrough','pmean']
for s,d in D.groupby('site'):
    d=d.sort_values('date').reset_index(drop=True)
    Xs=np.c_[np.ones(len(d)),d.sin1,d.cos1,d.sin2,d.cos2]
    top=(d.lsum>=d.lsum.quantile(0.7)).to_numpy()
    c=np.linalg.lstsq(Xs[top],d.lsum.to_numpy()[top],rcond=None)[0]
    d['cs']=Xs@c; d['k']=d.lsum/d.cs; d['kn']=d.nsum/d.cs; d['ek']=d.k-d.kn
    new={}
    for l in range(1,8):
        for col in lagcols:
            new[f'{col}_l{l}']=d[col].shift(l).to_numpy()
        new[f'ek_l{l}']=(d.k-d.kn).shift(l).to_numpy()
    new['k_roll3']=d.k.rolling(3).mean().shift(1).to_numpy()
    new['k_roll7']=d.k.rolling(7).mean().shift(1).to_numpy()
    new['ek_roll3']=(d.k-d.kn).rolling(3).mean().shift(1).to_numpy()
    new['ek_roll7']=(d.k-d.kn).rolling(7).mean().shift(1).to_numpy()
    new['kn_roll7']=d.kn.rolling(7).mean().shift(1).to_numpy()
    d=pd.concat([d,pd.DataFrame(new)],axis=1)
    parts.append(d)
D=pd.concat(parts,ignore_index=True)

def fit_ridge(X,y,lam=10.0):
    mu=X.mean(0); sd=X.std(0)+1e-9; Z=(X-mu)/sd; Z=np.c_[np.ones(len(Z)),Z]
    A=Z.T@Z+lam*np.eye(Z.shape[1]); A[0,0]-=lam
    c=np.linalg.solve(A,Z.T@y); return mu,sd,c
def pred_ridge(m,X):
    mu,sd,c=m; return c[0]+((X-mu)/sd)@c[1:]

F_fore=['kn']
F_fore2=['kn','sin1','cos1','nsum','nmax','ncv','nrough','nt_mean']
F_hist=['k_l1','k_l2','k_l3','k_l4','k_l5','k_l6','k_l7']
F_hist_ek=['ek_l1','ek_l2','ek_l3','ek_l4','ek_l5','ek_l6','ek_l7']
F_roll=['k_roll3','k_roll7','ek_roll3','ek_roll7','kn_roll7']
F_weather=[f'{c}_l{l}' for c in ['diff_mae','diff_rmse','ncv','nrough','lcv','lrough','nt_mean','lt_mean'] for l in [1,2]]
sets={
 'fore':F_fore,
 'fore2':F_fore2,
 'fore+hist':F_fore+F_hist,
 'fore2+hist':F_fore2+F_hist,
 'fore+ek':F_fore+F_hist_ek,
 'fore2+ek':F_fore2+F_hist_ek,
 'fore+roll':F_fore+F_roll,
 'fore2+roll':F_fore2+F_roll,
 'fore+hist+roll':F_fore+F_hist+F_roll,
 'fore2+hist+roll+weather':F_fore2+F_hist+F_roll+F_weather,
 'all':F_fore2+F_hist+F_hist_ek+F_roll+F_weather,
}
def expanding_cv(feats,lam=10.0,mode='ek',folds_starts=(120,152,184,216,248,280,312),horizon=32):
    need=list(set(feats+['ek','k','kn']))
    Dc=D.dropna(subset=[c for c in feats+['ek']]).copy()
    res=[]
    for st in folds_starts:
        te=(Dc.doy>=st)&(Dc.doy<st+horizon); trn=Dc.doy<st
        for s in 'ABC':
            mtr=trn&(Dc.site==s); mte=te&(Dc.site==s)
            if mte.sum()==0: continue
            X=Dc.loc[mtr,feats].to_numpy(); y=Dc.loc[mtr,'ek' if mode=='ek' else 'k'].to_numpy()
            mod=fit_ridge(X,y,lam)
            ph=pred_ridge(mod,Dc.loc[mte,feats].to_numpy())
            if mode=='ek': ph=Dc.loc[mte,'kn'].to_numpy()+ph
            res.append(pd.DataFrame({'date':Dc.loc[mte,'date'].values,'doy':Dc.loc[mte,'doy'].values,'site':s,'k':Dc.loc[mte,'k'].values,'kn':Dc.loc[mte,'kn'].values,'pred':ph,'fold':st,'ek':Dc.loc[mte,'ek'].values}))
    return pd.concat(res,ignore_index=True)

if __name__=='__main__':
    print('n days',len(D),'n test', ((D.doy>=120)&(D.doy<344)).sum()*3/3)
    for name,feats in sets.items():
        for lam in [10.0,30.0,100.0]:
            r=expanding_cv(feats,lam=lam,mode='ek')
            mae=np.mean(np.abs(r.pred-r.k)); base=np.mean(np.abs(r.kn-r.k)); rmse=np.sqrt(np.mean((r.pred-r.k)**2)); r2=1-np.sum((r.pred-r.k)**2)/np.sum((r.k-r.k.mean())**2)
            print('%-26s lam %-4s n=%d MAE %.4f (kn %.4f, %+.1f%%) RMSE %.4f R2 %.3f'%(name,lam,len(r),mae,base,(mae/base-1)*100,rmse,r2))
