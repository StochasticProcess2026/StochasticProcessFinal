import pandas as pd, numpy as np
df=pd.read_csv('Wanxiang_PV_Student/train.csv',parse_dates=['time']); df['date']=df.time.dt.normalize()
all=[]
for s,d in df.groupby('site'):
    g=d.groupby('date')
    day=pd.DataFrame({'lmd':g.lmd_ghi.sum()/1000,'nwp':g.nwp_ghi.sum()/1000,'lt':g.lmd_temp.mean(),'nt':g.nwp_temp.mean(),
                      'lmdmax':g.lmd_ghi.max(),'nwpmax':g.nwp_ghi.max(),'rmse':g.apply(lambda x:np.sqrt(((x.nwp_ghi-x.lmd_ghi)**2).mean()),include_groups=False)}).reset_index()
    day['doy']=np.arange(len(day))
    top=day.lmd>=day.lmd.quantile(0.7)
    Xs=np.c_[np.ones(len(day)),np.sin(2*np.pi*day.doy/365),np.cos(2*np.pi*day.doy/365),np.sin(4*np.pi*day.doy/365),np.cos(4*np.pi*day.doy/365)]
    c=np.linalg.lstsq(Xs[top],day.lmd[top],rcond=None)[0]; day['cs']=Xs@c
    topn=day.nwp>=day.nwp.quantile(0.7)
    c2=np.linalg.lstsq(Xs[topn],day.nwp[topn],rcond=None)[0]; day['csn']=Xs@c2
    day['k']=day.lmd/day.cs; day['kn']=day.nwp/day.csn
    for col in ['lt','nt']:
        cc=np.linalg.lstsq(Xs,day[col].to_numpy(),rcond=None)[0]; day[col+'_a']=day[col].to_numpy()-Xs@cc
    for l in range(1,8):
        day[f'k_l{l}']=day.k.shift(l); day[f'kn_l{l}']=day.kn.shift(l); day[f'ek_l{l}']=(day.k-day.kn).shift(l); day[f'lt_l{l}']=day.lt_a.shift(l)
    day['k_roll7']=day.k.rolling(7).mean().shift(1); day['kn_roll7']=day.kn.rolling(7).mean().shift(1); day['ek_roll7']=(day.k-day.kn).rolling(7).mean().shift(1)
    day['site']=s; all.append(day)
D=pd.concat(all).reset_index(drop=True).dropna().reset_index(drop=True)
D['ek']=D.k-D.kn
D['sin1']=np.sin(2*np.pi*D.doy/365); D['cos1']=np.cos(2*np.pi*D.doy/365)

def ridge_fit(X,y,lam=1.0):
    mu=X.mean(0); sd=X.std(0)+1e-9; Z=(X-mu)/sd; Z=np.c_[np.ones(len(Z)),Z]
    A=Z.T@Z+lam*np.eye(Z.shape[1]); A[0,0]-=lam
    c=np.linalg.solve(A,Z.T@y)
    return (mu,sd,c)
def ridge_pred(model,X):
    mu,sd,c=model; Z=(X-mu)/sd; return c[0]+Z@c[1:]

def eval_month_out(features,target='k',lam=5.0,per_site=True):
    preds=np.zeros(len(D))
    for month in range(1,13):
        te=(D.date.dt.month==month).to_numpy()
        for s in 'ABC':
            mte=te&(D.site==s).to_numpy(); mtr=(~te)&(D.site==s).to_numpy()
            X=D.loc[mtr,features].to_numpy(); y=D.loc[mtr,target].to_numpy()
            mod=ridge_fit(X,y,lam)
            preds[mte]=ridge_pred(mod,D.loc[mte,features].to_numpy())
    y=D[target].to_numpy()
    rmse=np.sqrt(np.mean((preds-y)**2)); mae=np.mean(np.abs(preds-y))
    r2=1-np.sum((preds-y)**2)/np.sum((y-y.mean())**2)
    per={}
    for s in 'ABC':
        m=(D.site==s).to_numpy(); per[s]=round(float(np.mean(np.abs(preds[m]-y[m]))),4)
    return rmse,mae,r2,per,preds

if __name__=='__main__':
    sets={
      'kn':['kn'],
      'kn+season':['kn','sin1','cos1'],
      'kn+lags(k)':['kn']+[f'k_l{i}' for i in range(1,8)],
      'kn+lags(ek)':['kn']+[f'ek_l{i}' for i in range(1,8)],
      'kn+roll7':['kn','k_roll7','kn_roll7','ek_roll7'],
      'kn+lags(kn)':['kn']+[f'kn_l{i}' for i in range(1,8)],
      'kn+lags(lt)':['kn']+[f'lt_l{i}' for i in range(1,8)],
      'kn+alllags':['kn','sin1','cos1']+[f'{v}_l{i}' for i in range(1,8) for v in ['k','kn','ek','lt']],
      'kn+rolls+lag1':['kn','sin1','cos1','k_roll7','kn_roll7','ek_roll7','k_l1','ek_l1','lt_l1'],
    }
    for name,f in sets.items():
        for target in ['k']:
            rmse,mae,r2,per,_=eval_month_out(f,target)
            print('%-18s target %s RMSE %.4f MAE %.4f R2 %.3f per %s'%(name,target,rmse,mae,r2,per))
    # baseline kn alone MAE
    y=D.k.to_numpy(); print('baseline kn-only MAE on k:',np.mean(np.abs(D.kn-y)), 'bias',np.mean(D.kn-y), 'R2',1-np.sum((D.kn-y)**2)/np.sum((y-y.mean())**2))
    # persistence
    print('persistence k_l1 MAE:',np.mean(np.abs(D.k_l1-y)))
