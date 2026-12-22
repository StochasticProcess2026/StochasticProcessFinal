import sys; sys.path.insert(0,'experiments')
import pandas as pd, numpy as np
df=pd.read_csv('Wanxiang_PV_Student/train.csv',parse_dates=['time'])
df['doy']=(df.time.dt.normalize()-pd.Timestamp('2025-01-01')).dt.days
df['hour']=df.time.dt.hour+df.time.dt.minute/60

def feats_build(d, spec):
    x=d.nwp_ghi.to_numpy()/1000; T=(d.nwp_temp.to_numpy()-15)/10
    hr=2*np.pi*d.hour.to_numpy()/24; doy=2*np.pi*d.doy.to_numpy()/365
    cols=[]; names=[]
    if 'lin' in spec: cols.append(x); names.append('x')
    if 'quad' in spec: cols.append(x**2); names.append('x2')
    if 'cubic' in spec: cols.append(x**3); names.append('x3')
    if 'T' in spec: cols.append(x*T); names.append('xT')
    if 'T2' in spec: cols.append(x*T**2); names.append('xT2')
    if 'hour' in spec:
        cols += [x*np.sin(hr), x*np.cos(hr)]; names += ['xsinh','xcosh']
    if 'doy' in spec:
        cols += [x*np.sin(doy), x*np.cos(doy)]; names += ['xsind','xcosd']
    if 'sqrt' in spec: cols.append(np.sqrt(np.maximum(x,0))); names.append('sqrtx')
    return np.column_stack(cols)

def fit_ridge_std(F,y,lam=1e-4):
    sd=np.sqrt((F**2).mean(0))+1e-9; Z=F/sd
    A=Z.T@Z+lam*np.eye(Z.shape[1]); c=np.linalg.solve(A,Z.T@y)
    return sd,c
def pred_ridge_std(m,F):
    sd,c=m; return (F/sd)@c

def eval_spec(spec, lam=1e-3, folds=[(120,152),(152,184),(184,216),(216,248),(248,280),(280,312),(312,344)]):
    errs={s:[] for s in 'ABC'}
    for a,b in folds:
        tr=df[df.doy<a]; te=df[(df.doy>=a)&(df.doy<b)]
        for s in 'ABC':
            dtr=tr[tr.site==s]; dte=te[te.site==s]
            F=feats_build(dtr,spec); y=(dtr.power_mw/dtr.capacity_mw).to_numpy()
            m=fit_ridge_std(F,y,lam)
            Fte=feats_build(dte,spec); p=np.clip(pred_ridge_std(m,Fte),0,None)
            e=np.abs(p-(dte.power_mw/dte.capacity_mw).to_numpy())
            # aggregate per day mean error: append all point errors
            errs[s].append(e)
    per={s:np.mean(np.concatenate(v))*100 for s,v in errs.items()}
    return per,np.mean(list(per.values()))

if __name__=='__main__':
    for spec in [['lin'],['lin','quad'],['lin','T'],['lin','quad','T'],['lin','quad','T','hour'],['lin','quad','T','hour','doy'],['lin','quad','cubic','T','hour','doy'],['sqrt','lin','quad','T','hour','doy'],['lin','T2','hour','doy']]:
        for lam in [1e-4,1e-2,1.0]:
            per,avg=eval_spec(spec,lam)
            print('%-38s lam %-5s avg %.4f per %s'%('+'.join(spec),lam,avg,{k:round(v,3) for k,v in per.items()}))
