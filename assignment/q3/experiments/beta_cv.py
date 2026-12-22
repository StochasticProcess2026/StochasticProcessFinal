import sys; sys.path.insert(0,'experiments')
import numpy as np, pandas as pd, pipeline_cv2 as P
folds=[(120,152),(152,184),(184,216),(216,248),(248,280),(280,312),(312,344)]
# collect daily records: for each fold and day store p0, y, cap, khats dict
records=[]
for a,b in folds:
    Dw=P.add_season_and_lags(P.Dall,a,cs_mode='clim')
    # fit baseline model on past
    tr=P.df[P.df.doy<a]
    M0={}
    for s,d in tr.groupby('site'):
        x=d.nwp_ghi.to_numpy()/1000; y=(d.power_mw/d.capacity_mw).to_numpy(); M0[s]=(x@y)/(x@x+1.0)
    feats={'hist3':['kn']+[f'k_l{i}' for i in range(1,4)],
           'hist7':['kn']+[f'k_l{i}' for i in range(1,8)],
           'hist7roll':['kn']+[f'k_l{i}' for i in range(1,8)]+['k_roll3','k_roll7','ek_roll3','ek_roll7','kn_roll7']}
    mods={}
    for name,fs in feats.items():
        mods[name]={}
        Dtr=Dw[(Dw.doy<a)].dropna(subset=fs+['ek'])
        for s in 'ABC':
            d=Dtr[Dtr.site==s]; mods[name][s]=P.fit_ridge(d[fs].to_numpy(),d.ek.to_numpy(),100.0)
    test=Dw[(Dw.doy>=a)&(Dw.doy<b)]
    for _,r in test.iterrows():
        s=r.site; g=P.df[(P.df.site==s)&(P.df.date==r.date)].sort_values('time')
        cap=g.capacity_mw.iloc[0]; y=g.power_mw.to_numpy()
        p0=np.clip(M0[s]*g.nwp_ghi.to_numpy()/1000,0,1)*cap
        rec={'site':s,'doy':int(r.doy),'p0':p0,'y':y,'cap':cap,'kn':r.kn,'k':r.k}
        for name,fs in feats.items():
            X=np.array([[r[f] for f in fs]])
            rec[name]=r.kn+P.pred_ridge(mods[name][s],X)[0] if np.isfinite(X).all() else r.kn
        records.append(rec)
print('records',len(records))
for name in ['hist3','hist7','hist7roll']:
    for beta in [0,0.25,0.5,0.75,1.0]:
        errs={}
        for rec in records:
            ratio=rec[name]/max(rec['kn'],1e-6)
            p=rec['p0']*(1+beta*(ratio-1))
            e=np.abs(p-rec['y']).mean()/rec['cap']*100
            errs.setdefault(rec['site'],[]).append(e)
        per={s:np.mean(v) for s,v in errs.items()}
        print(name,'beta %.2f'%beta,'avg %.4f'%np.mean(list(per.values())),{k:round(v,4) for k,v in per.items()})
# oracle beta per day? optimal scaling factor for MAE not trivial; check truek ratio with beta
for beta in [0.5,0.75,1.0]:
    errs={}
    for rec in records:
        ratio=rec['k']/max(rec['kn'],1e-6); p=rec['p0']*(1+beta*(ratio-1))
        errs.setdefault(rec['site'],[]).append(np.abs(p-rec['y']).mean()/rec['cap']*100)
    per={s:np.mean(v) for s,v in errs.items()}; print('truek beta',beta,'avg %.4f'%np.mean(list(per.values())),{k:round(v,4) for k,v in per.items()})
