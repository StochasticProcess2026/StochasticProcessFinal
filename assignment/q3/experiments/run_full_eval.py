import sys, time
sys.path.insert(0,'Wanxiang_PV_Student')
import numpy as np, pandas as pd
import solution

df=pd.read_csv('Wanxiang_PV_Student/train.csv',parse_dates=['time'])
df['date']=df.time.dt.normalize()
df['doy']=(df.date-pd.Timestamp('2025-01-01')).dt.days
folds=[(90,122),(122,154),(154,186),(186,218),(218,250),(250,282),(282,314),(314,346)]

def eval_day_solution(s, day, tr_df, models):
    g=df[(df.site==s)&(df.doy==day)].sort_values('time')
    hist=df[(df.site==s)&(df.doy>=day-7)&(df.doy<day)].sort_values('time')
    forecast=g[['site','time','capacity_mw','nwp_ghi','nwp_temp']].copy()
    pred=solution.predict(models,hist,forecast)
    cap=g.capacity_mw.iloc[0]; y=g.power_mw.to_numpy()
    # baseline slope from tr_df computed in caller
    return pred,y,cap

rows=[]
t0=time.time()
for a,b in folds:
    tr=df[df.doy<a]
    models=solution.fit(tr)
    M0={}; 
    for s,d in tr.groupby('site'):
        x=d.nwp_ghi.to_numpy()/1000; y=(d.power_mw/d.capacity_mw).to_numpy(); M0[s]=(x@y)/(x@x+1.0)
    for day in range(a,min(b,365)):
        for s in 'ABC':
            g=df[(df.site==s)&(df.doy==day)].sort_values('time')
            hist=df[(df.site==s)&(df.doy>=day-7)&(df.doy<day)].sort_values('time')
            forecast=g[['site','time','capacity_mw','nwp_ghi','nwp_temp']].copy()
            pred=solution.predict(models,hist,forecast)
            cap=g.capacity_mw.iloc[0]; y=g.power_mw.to_numpy()
            # baseline
            p0=np.clip(M0[s]*forecast.nwp_ghi.to_numpy()/1000,0,1)*cap
            # seasonal naive = last day (96 points) power
            psn=hist.power_mw.to_numpy()[-96:]
            rows.append(dict(site=s,doy=day,date=g.date.iloc[0],fold=a,
                nmae_sol=np.abs(pred-y).mean()/cap*100,
                nmae_base=np.abs(p0-y).mean()/cap*100,
                nmae_sn=np.abs(psn-y).mean()/cap*100,
                mae_sol=np.abs(pred-y).mean(),mae_base=np.abs(p0-y).mean(),mae_sn=np.abs(psn-y).mean(),
                cap=cap, pred_mean=pred.mean()/cap, true_mean=y.mean()/cap,
                pred=pred.tolist(), y=y.tolist()))
R=pd.DataFrame(rows)
print('elapsed',time.time()-t0,'n',len(R))
print(R[['nmae_sn','nmae_base','nmae_sol']].mean().round(4).to_string())
print(R.groupby('site')[['nmae_sn','nmae_base','nmae_sol']].mean().round(4).to_string())
R.drop(columns=['pred','y']).to_csv('experiments/full_eval_days.csv',index=False)
import pickle
pickle.dump(R,open('experiments/full_eval_days.pkl','wb'))
