import sys; sys.path.insert(0,'experiments')
from harness import *
import pipeline_v1 as P
# rebuild inside to avoid import side effects? pipeline_v1 runs main only if main, so import safe but its globals not set.
# recreate Dd and models
tr=train[train.time<CUTOFF].copy()
Dtr=P.daily_table(tr); season=P.fit_season(Dtr)
Dd=P.add_k(P.daily_table(train),season)
Dtrf=Dd[Dd.date<CUTOFF].dropna().reset_index(drop=True)
FE=P.FEATS
mods={s:P.ridge_fit(Dtrf[Dtrf.site==s][FE].to_numpy(),Dtrf[Dtrf.site==s].ek.to_numpy(),lam=5.0) for s in 'ABC'}
mods_kn={s:(np.zeros(0),np.zeros(0),np.zeros(0)) for s in 'ABC'}
# baseline coefs
M0={}
for s,d in tr.groupby('site'):
    x=d.nwp_ghi.to_numpy()/1000; y=(d.power_mw/d.capacity_mw).to_numpy(); M0[s]=(x@y)/(x@x+1.0)
# global scaling constant c0 fit on train: actual total / baseline total
c0={}
for s,d in tr.groupby('site'):
    p0=M0[s]*d.nwp_ghi.to_numpy()/1000*d.capacity_mw.to_numpy()
    c0[s]=d.power_mw.sum()/p0.sum()
print('c0',c0)
def dayrow(s,day): return Dd[(Dd.site==s)&(Dd.date==day)].iloc[0]
def pred_scale(s,h,f,mode='ridge',c0_=None,use_feats=None):
    day=f.time.dt.normalize().iloc[0]; row=dayrow(s,day)
    Xs,c,cn,ct,ctn=season[s]; doy=(day-pd.Timestamp('2025-01-01')).days
    Z=np.array([1,np.sin(2*np.pi*doy/365),np.cos(2*np.pi*doy/365),np.sin(4*np.pi*doy/365),np.cos(4*np.pi*doy/365)])
    cs=Z@c; nsum=f.nwp_ghi.sum()/1000; kn=nsum/cs
    if mode=='ridge':
        xr={**row.to_dict(),'kn':kn}; X=np.array([[xr[k] for k in (use_feats or FE)]])
        ekhat=P.ridge_pred(mods[s],X)[0]
    elif mode=='knonly': ekhat=0.0
    elif mode=='truek': ekhat=row.k-kn
    khat=kn+ekhat
    p0=np.clip(M0[s]*f.nwp_ghi.to_numpy()/1000,0,1)*f.capacity_mw.to_numpy()
    if c0_ is None: c0_=c0[s]
    return p0*c0_*(khat/kn),khat,kn,row.k
for name,mode,c0opt in [('baseline',None,None),('ridge*k', 'ridge',1.0),('ridge*c0*k','ridge',None),('knonly*c0','knonly',None),('truek*c0','truek',None)]:
    if mode is None:
        per,avg=nmae(CASES,lambda s,h,t:np.clip(M0[s]*t.nwp_ghi.to_numpy()/1000,0,1)*t.capacity_mw.to_numpy())
    else:
        per,avg=nmae(CASES,lambda s,h,t:pred_scale(s,h,t,mode,c0opt)[0])
    report(name,per,avg)
for s,h,t in CASES:
    _,kh,kn,ka=pred_scale(s,h,t,'ridge',1.0)
    print(s,t.time.iloc[0].date(),'k %.3f kn %.3f khat %.3f'%(ka,kn,kh))
