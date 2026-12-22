import pandas as pd, numpy as np
train=pd.read_csv('Wanxiang_PV_Student/train.csv',parse_dates=['time'])
# official split
cutoff=train.time.min()+pd.Timedelta(days=365-32)
tr=train[train.time<cutoff]
cases=[]
for site,d in train[train.time>=cutoff].groupby('site'):
    d=d.reset_index(drop=True)
    for i in range(4):
        c=d.iloc[i*768:(i+1)*768]
        cases.append((site,c.iloc[:-96],c.iloc[-96:]))

def score(pred_model):
    errs={}
    for site,h,t in cases:
        p=pred_model(site,h,t)
        errs.setdefault(site,[]).append(np.abs(p-t.power_mw.to_numpy())/t.capacity_mw.to_numpy()*100)
    return {s:np.mean(np.concatenate(v)) for s,v in errs.items()}, np.mean([np.mean(np.concatenate(v)) for v in errs.values()])

def fit_poly(df, deg=2, use_temp=True, temp_deg=1, seed=0, ridge=1e-6):
    models={}
    for s,d in df.groupby('site'):
        x=d.nwp_ghi.to_numpy()/1000; t=d.nwp_temp.to_numpy()/30
        cols=[]; 
        for i in range(1,deg+1): cols.append(x**i)
        if use_temp:
            for i in range(1,temp_deg+1): cols.append(t**i)
        for i in range(1,deg+1):
            for j in range(1,temp_deg+1): cols.append((x**i)*(t**j))
        F=np.column_stack(cols); y=(d.power_mw/d.capacity_mw).to_numpy()
        A=F.T@F+ridge*np.eye(F.shape[1]); c=np.linalg.solve(A,F.T@y)
        models[s]=(c,deg,temp_deg,use_temp)
    return models

def pred_poly(models,site,h,t):
    c,deg,tdeg,ut=models[site]
    x=t.nwp_ghi.to_numpy()/1000; tt=t.nwp_temp.to_numpy()/30
    cols=[]
    for i in range(1,deg+1): cols.append(x**i)
    if ut:
        for i in range(1,tdeg+1): cols.append(tt**i)
    for i in range(1,deg+1):
        for j in range(1,tdeg+1): cols.append((x**i)*(tt**j))
    F=np.column_stack(cols)
    return np.clip(F@c,0,None)*t.capacity_mw.to_numpy()

for deg in [1,2,3,4]:
    for ut in [False,True]:
        m=fit_poly(tr,deg=deg,use_temp=ut,temp_deg=1)
        sc,avg=score(lambda s,h,t:m and pred_poly(m,s,h,t))
        print('nwp poly deg',deg,'temp',ut,{k:round(v,4) for k,v in sc.items()},'avg %.4f'%avg)
