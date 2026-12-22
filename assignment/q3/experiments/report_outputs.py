import sys; sys.path.insert(0,'Wanxiang_PV_Student')
import numpy as np, pandas as pd
import solution, final_eval as F

df=pd.read_csv('Wanxiang_PV_Student/train.csv',parse_dates=['time'])
df['date']=df.time.dt.normalize(); df['doy']=(df.date-pd.Timestamp('2025-01-01')).dt.days
# ---------- official validation per case ----------
cutoff=df.time.min()+pd.Timedelta(days=365-32)
tr=df[df.time<cutoff]
models=solution.fit(tr)
M0={}
for s,d in tr.groupby('site'):
    x=d.nwp_ghi.to_numpy()/1000; y=(d.power_mw/d.capacity_mw).to_numpy(); M0[s]=(x@y)/(x@x+1.0)
rows=[]
for s,d in df[df.time>=cutoff].groupby('site'):
    d=d.reset_index(drop=True)
    for i in range(4):
        c=d.iloc[i*768:(i+1)*768]; h=c.iloc[:-96]; t=c.iloc[-96:]
        f=t[['site','time','capacity_mw','nwp_ghi','nwp_temp']].copy()
        pred=solution.predict(models,h.copy(),f)
        base=np.clip(M0[s]*f.nwp_ghi.to_numpy()/1000,0,1)*f.capacity_mw.to_numpy()
        snap=h.power_mw.to_numpy()[-96:]
        cap=t.capacity_mw.iloc[0]; y=t.power_mw.to_numpy()
        rows.append(dict(site=s,date=str(t.time.iloc[0].date()),nmae_sn=np.abs(snap-y).mean()/cap*100,
                         nmae_base=np.abs(base-y).mean()/cap*100,nmae_sol=np.abs(pred-y).mean()/cap*100,
                         bias_sol=(pred-y).mean()/cap*100,bias_base=(base-y).mean()/cap*100))
O=pd.DataFrame(rows); O.to_csv('experiments/official_cases.csv',index=False)
print('OFFICIAL CASES'); print(O.round(3).to_string(index=False))
print('\nOFFICIAL SUMMARY'); print(O[['nmae_sn','nmae_base','nmae_sol']].mean().round(4).to_string())
print(O.groupby('site')[['nmae_sn','nmae_base','nmae_sol']].mean().round(4).to_string())
# ---------- official stored full predictions for figure? recompute later in plot script ----------
# ---------- rolling seasonal table ----------
R=pd.read_pickle('experiments/full_eval_days.pkl')
def season(doy):
    if doy<152: return '春季(3-5月)'
    if doy<244: return '夏季(6-8月)'
    if doy<335: return '秋季(9-11月)'
    return '冬季(12月)'
R['season']=R.doy.apply(season)
S=R.groupby('season').agg(n=('nmae_sol','size'),sn=('nmae_sn','mean'),base=('nmae_base','mean'),sol=('nmae_sol','mean'))
S['rel_improve_%']=(S.base/S.sol*-1+1)*100  # wrong sign? compute below
S['rel_improve_%']=(S.base-S.sol)/S.base*100
S.to_csv('experiments/seasonal_table.csv')
print('\nSEASONAL'); print(S.round(3).to_string())
print('\nSITE ROLLING'); T=R.groupby('site')[['nmae_sn','nmae_base','nmae_sol']].mean(); T['rel_impr']=(T.nmae_base-T.nmae_sol)/T.nmae_base*100
print(T.round(3).to_string()); T.to_csv('experiments/site_rolling_table.csv')
print('\nOVERALL',R[['nmae_sn','nmae_base','nmae_sol']].mean().round(4).to_dict())
