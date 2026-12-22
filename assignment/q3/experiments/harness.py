import pandas as pd, numpy as np
DATA='Wanxiang_PV_Student/train.csv'
train=pd.read_csv(DATA,parse_dates=['time'])
CUTOFF=train.time.min()+pd.Timedelta(days=365-32)

def official_cases():
    cases=[]
    for site,d in train[train.time>=CUTOFF].groupby('site'):
        d=d.reset_index(drop=True)
        for i in range(4):
            c=d.iloc[i*768:(i+1)*768]
            cases.append((site,c.iloc[:-96],c.iloc[-96:]))
    return cases
CASES=official_cases()

def nmae(cases, pred_fn):
    errs={}
    for site,h,t in cases:
        p=pred_fn(site,h,t)
        errs.setdefault(site,[]).append(np.abs(p-t.power_mw.to_numpy())/t.capacity_mw.to_numpy()*100)
    per={s:float(np.mean(np.concatenate(v))) for s,v in errs.items()}
    return per, float(np.mean(list(per.values())))

def report(name, per, avg):
    print('%-42s'%name, ' '.join('%s:%.4f'%(k,v) for k,v in per.items()), 'avg:%.4f'%avg)
