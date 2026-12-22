import sys; sys.path.insert(0,'experiments')
import numpy as np, pandas as pd
import pipeline_cv2 as P

folds=[(88,120),(120,152),(152,184),(184,216),(216,248),(248,280),(280,312),(312,344)]
# build daily table with raw ratio r and ewma lags
D=P.Dall.copy().sort_values(['site','doy']).reset_index(drop=True)
D['r']=D.lsum/D.nsum
parts=[]
for s,d in D.groupby('site'):
    d=d.sort_values('doy').reset_index(drop=True); new={}
    for span in [2,3,5,7]:
        new[f'r_ewm{span}']=d.r.ewm(span=span,adjust=False).mean().shift(1).to_numpy()
    for l in range(1,5): new[f'r_l{l}']=d.r.shift(l).to_numpy()
    new['r_roll7']=d.r.shift(1).rolling(7).mean().to_numpy()
    parts.append(pd.concat([d,pd.DataFrame(new)],axis=1))
D=pd.concat(parts,ignore_index=True)

def run_rolling(feats,lam=10.0,beta=0.75):
    errs={s:[] for s in 'ABC'}
    for a,b in folds:
        tr=P.df[P.df.doy<a]
        M0={}
        for s,d in tr.groupby('site'):
            x=d.nwp_ghi.to_numpy()/1000; y=(d.power_mw/d.capacity_mw).to_numpy(); M0[s]=(x@y)/(x@x+1.0)
        # target s = pmean / p0mean, where p0mean=M0*nsum/96
        dtr=D[D.doy<a].dropna(subset=feats).copy(); dtr['p0']=dtr.apply(lambda r:M0[r.site]*r.nsum/96,axis=1)
        dtr['s']=dtr.pmean/dtr.p0
        # demean target to 1? use ridge with intercept on s
        mods={}
        for s in 'ABC':
            d=dtr[dtr.site==s]; X=d[feats].to_numpy(); y=d.s.to_numpy()
            mu=X.mean(0); sd=X.std(0)+1e-9; Z=(X-mu)/sd; Z=np.c_[np.ones(len(Z)),Z]
            A=Z.T@Z+lam*np.eye(Z.shape[1]); A[0,0]-=lam; c=np.linalg.solve(A,Z.T@y)
            mods[s]=(mu,sd,c)
        dte=D[(D.doy>=a)&(D.doy<b)].dropna(subset=feats)
        for _,r in dte.iterrows():
            mu,sd,c=mods[r.site]; X=np.array([r[f] for f in feats]); shat=c[0]+((X-mu)/sd)@c[1:]
            g=P.df[(P.df.site==r.site)&(P.df.doy==r.doy)].sort_values('time'); cap=g.capacity_mw.iloc[0]
            p0=np.clip(M0[r.site]*g.nwp_ghi.to_numpy()/1000,0,1)*cap
            p=p0*(1+beta*(shat-1))
            errs[r.site].append(np.abs(p-g.power_mw.to_numpy()).mean()/cap*100)
    per={s:np.mean(v) for s,v in errs.items()}; return per,np.mean(list(per.values()))

def run_official(feats,lam=10.0,beta=0.75,cut=333):
    tr=P.df[P.df.doy<cut]; M0={}
    for s,d in tr.groupby('site'):
        x=d.nwp_ghi.to_numpy()/1000; y=(d.power_mw/d.capacity_mw).to_numpy(); M0[s]=(x@y)/(x@x+1.0)
    dtr=D[D.doy<cut].dropna(subset=feats).copy(); dtr['p0']=dtr.apply(lambda r:M0[r.site]*r.nsum/96,axis=1); dtr['s']=dtr.pmean/dtr.p0
    mods={}
    for s in 'ABC':
        d=dtr[dtr.site==s]; X=d[feats].to_numpy(); y=d.s.to_numpy(); mu=X.mean(0); sd=X.std(0)+1e-9; Z=(X-mu)/sd; Z=np.c_[np.ones(len(Z)),Z]
        A=Z.T@Z+lam*np.eye(Z.shape[1]); A[0,0]-=lam; c=np.linalg.solve(A,Z.T@y); mods[s]=(mu,sd,c)
    dte=D[D.doy.isin([340,348,356,364])].dropna(subset=feats); errs={s:[] for s in 'ABC'}
    for _,r in dte.iterrows():
        mu,sd,c=mods[r.site]; X=np.array([r[f] for f in feats]); shat=c[0]+((X-mu)/sd)@c[1:]
        g=P.df[(P.df.site==r.site)&(P.df.doy==r.doy)].sort_values('time'); cap=g.capacity_mw.iloc[0]
        p0=np.clip(M0[r.site]*g.nwp_ghi.to_numpy()/1000,0,1)*cap
        p=p0*(1+beta*(shat-1))
        errs[r.site].append(np.abs(p-g.power_mw.to_numpy()).mean()/cap*100)
    per={s:np.mean(v) for s,v in errs.items()}; return per,np.mean(list(per.values()))
if __name__=='__main__':
    sets={'r_ewm2':['r_ewm2'],'r_ewm3':['r_ewm3'],'r_ewm2357':['r_ewm2','r_ewm3','r_ewm5','r_ewm7'],'r_roll7':['r_roll7'],'r_l1':['r_l1'],'r_l1_3':['r_l1','r_l2','r_l3'],'r_ewm2+roll7':['r_ewm2','r_roll7']}
    for name,fs in sets.items():
        for lam in [1.0,10.0,30.0]:
            per,avg=run_rolling(fs,lam); pero,avgo=run_official(fs,lam)
            print('%-14s lam %-4.0f ROLL %.4f %s | OFF %.4f %s'%(name,lam,avg,{k:round(v,3) for k,v in per.items()},avgo,{k:round(v,3) for k,v in pero.items()}))
