import sys; sys.path.insert(0,'experiments')
import pandas as pd, numpy as np, pipeline_cv2 as P

# Precompute daily features once (climatology cs from full year for rolling; for official we will refit cs on train)
def make_daily(cs_mode='clim',cutoff=None):
    return P.add_season_and_lags(P.Dall, cutoff, cs_mode=cs_mode)

def add_ewm(D):
    parts=[]
    for s,d in D.groupby('site'):
        d=d.sort_values('date').reset_index(drop=True)
        new={}
        for span in [2,3,5,7]:
            new[f'k_ewm{span}']=d.k.ewm(span=span,adjust=False).mean().shift(1).to_numpy()
            new[f'ek_ewm{span}']=(d.k-d.kn).ewm(span=span,adjust=False).mean().shift(1).to_numpy()
        d=pd.concat([d,pd.DataFrame(new)],axis=1)
        parts.append(d)
    return pd.concat(parts,ignore_index=True)

DR=add_ewm(make_daily('clim'))

def power_feats(d,spec):
    x=d.nwp_ghi.to_numpy()/1000; T=(d.nwp_temp.to_numpy()-15)/10
    if spec=='lin': return np.c_[x]
    if spec=='quad': return np.c_[x,x**2]
    if spec=='quadT': return np.c_[x,x**2,x*T]
    if spec=='quadT2': return np.c_[x,x**2,x*T,x*T**2]
    if spec=='cubic': return np.c_[x,x**2,x**3]

def fit_power(df,spec,lam=1e-4):
    # scale cols by rms, no intercept
    Ms={}
    for s,d in df.groupby('site'):
        F=power_feats(d,spec); y=(d.power_mw/d.capacity_mw).to_numpy()
        sd=np.sqrt((F**2).mean(0))+1e-12; Z=F/sd
        c=np.linalg.solve(Z.T@Z+lam*np.eye(Z.shape[1]),Z.T@y)
        Ms[s]=(sd,c,spec)
    return Ms

def pred_power(Ms,s,d):
    sd,c,spec=Ms[s]; F=power_feats(d,spec); return np.clip((F/sd)@c,0,None)*d.capacity_mw.to_numpy()

def fit_daily(Dtr,feats,lam):
    mods={}
    for s in 'ABC':
        d=Dtr[Dtr.site==s].dropna(subset=feats+['ek'])
        mods[s]=P.fit_ridge(d[feats].to_numpy(),d.ek.to_numpy(),lam)
    return mods

def collect(Duse, df, start, end, dfit_power, feats, lam=100.0):
    Dtr=Duse[Duse.doy<start]
    mods=fit_daily(Dtr,feats,lam) if feats is not None else None
    Mp=fit_power(dfit_power,'lin') if False else None
    recs=[]
    test=Duse[(Duse.doy>=start)&(Duse.doy<end)]
    for _,r in test.iterrows():
        s=r.site; g=df[(df.site==s)&(df.date==r.date)].sort_values('time')
        y=g.power_mw.to_numpy(); cap=g.capacity_mw.iloc[0]
        rec={'site':s,'doy':int(r.doy),'date':r.date,'y':y,'cap':cap,'kn':r.kn,'k':r.k,'g':g}
        if feats is not None:
            X=np.array([[r[f] if f!='kn' else r.kn for f in feats]])
            if np.isfinite(X).all():
                rec['khat']=r.kn+P.pred_ridge(mods[s],X)[0]
            else: rec['khat']=r.kn
        recs.append(rec)
    return recs

if __name__=='__main__':
    # official split
    cutoff_doy=333
    Do=add_ewm(make_daily('past',cutoff_doy))
    tr=df[P.df.doy<cutoff_doy] if False else P.df[P.df.doy<cutoff_doy]
    print('cs checks Dec A:',Do[(Do.site=='A')&(Do.doy>=333)].cs.round(0).tolist()[:12])
    specs=['lin','quad','quadT']
    feat_sets={
      'none':None,
      'kn':['kn'],
      'kn+k1':['kn','k_l1'],
      'kn+hist3':['kn','k_l1','k_l2','k_l3'],
      'kn+hist7':['kn']+[f'k_l{i}' for i in range(1,8)],
      'kn+ewm2':['kn','k_ewm2'],
      'kn+ewm2357':['kn','k_ewm2','k_ewm3','k_ewm5','k_ewm7'],
    }
    for spec in specs:
        Ms=fit_power(tr,spec)
        for fname,feats in feat_sets.items():
            if feats is None:
                # baseline p0
                errs={s:[] for s in 'ABC'}
                for s in 'ABC':
                    for day in [340,348,356,364]:
                        g=P.df[(P.df.site==s)&(P.df.doy==day)].sort_values('time'); p=pred_power(Ms,s,g)
                        errs[s].append(np.abs(p-g.power_mw.to_numpy()).mean()/g.capacity_mw.iloc[0]*100)
                per={k:np.mean(v) for k,v in errs.items()}
                print('OFFICIAL spec %-6s %-10s beta -- avg %.4f per %s'%(spec,fname,np.mean(list(per.values())),{k:round(v,3) for k,v in per.items()}))
                continue
            lam=100.0
            recs=collect(Do,P.df,cutoff_doy,400,tr,feats,lam)
            # keep official days only
            recs=[r for r in recs if r['doy'] in (340,348,356,364)]
            for beta in [0.5,0.75,1.0]:
                errs={s:[] for s in 'ABC'}
                for r in recs:
                    p0=pred_power(Ms,r['site'],r['g'])
                    ratio=r['khat']/max(r['kn'],1e-6)
                    p=p0*(1+beta*(ratio-1))
                    errs[r['site']].append(np.abs(p-r['y']).mean()/r['cap']*100)
                per={k:np.mean(v) for k,v in errs.items()}
                print('OFFICIAL spec %-6s %-10s beta %.2f avg %.4f per %s'%(spec,fname,beta,np.mean(list(per.values())),{k:round(v,3) for k,v in per.items()}))
