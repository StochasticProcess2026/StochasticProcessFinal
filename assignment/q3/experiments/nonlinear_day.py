import sys; sys.path.insert(0,'experiments')
import numpy as np, pandas as pd
from day_cv import D, fit_ridge, pred_ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
parts=[]
for s,d in D.groupby('site'):
    d=d.sort_values('date').reset_index(drop=True); new={}
    for span in [2,3,5,7]:
        new[f'k_ewm{span}']=d.k.ewm(span=span,adjust=False).mean().shift(1).to_numpy()
        new[f'ek_ewm{span}']=(d.k-d.kn).ewm(span=span,adjust=False).mean().shift(1).to_numpy()
    parts.append(pd.concat([d,pd.DataFrame(new)],axis=1))
DD=pd.concat(parts,ignore_index=True)
feats=['kn','sin1','cos1','k_l1','k_l2','k_l3','k_l4','k_l5','k_l6','k_l7','ek_l1','ek_l2','ek_l3','ek_l4','k_ewm2','k_ewm3','k_ewm5','k_ewm7','ek_ewm2','ek_ewm5','diff_mae_l1','diff_rmse_l1','lcv_l1','lrough_l1','ncv_l1','nrough_l1','nt_mean_l1','lt_mean_l1','nt_mean','nsum']
folds=[(120,152),(152,184),(184,216),(216,248),(248,280),(280,312),(312,344)]
def split(st,s,use_feats):
    d=DD[DD.site==s].sort_values('doy')
    tr=d[d.doy<st].dropna(subset=use_feats+['ek']); te=d[(d.doy>=st)&(d.doy<st+32)].dropna(subset=use_feats+['ek'])
    return tr,te
def ev_sklearn(maker,use_feats):
    res=[]
    for a,b in folds:
        for s in 'ABC':
            tr,te=split(a,s,use_feats)
            Xtr=tr[use_feats].to_numpy(); ytr=tr.ek.to_numpy(); Xte=te[use_feats].to_numpy()
            sc=StandardScaler().fit(Xtr); m=maker(); m.fit(sc.transform(Xtr),ytr)
            ph=te.kn.to_numpy()+m.predict(sc.transform(Xte))
            res.append(pd.DataFrame({'site':s,'k':te.k.values,'kn':te.kn.values,'pred':ph}))
    R=pd.concat(res); mae=np.mean(np.abs(R.pred-R.k)); base=np.mean(np.abs(R.kn-R.k))
    return mae,base,np.sqrt(np.mean((R.pred-R.k)**2))
def ev_ridge(use_feats,lam=100.0):
    res=[]
    for a,b in folds:
        for s in 'ABC':
            tr,te=split(a,s,use_feats)
            mod=fit_ridge(tr[use_feats].to_numpy(),tr.ek.to_numpy(),lam)
            ph=te.kn.to_numpy()+pred_ridge(mod,te[use_feats].to_numpy())
            res.append(pd.DataFrame({'site':s,'k':te.k.values,'kn':te.kn.values,'pred':ph}))
    R=pd.concat(res); return np.mean(np.abs(R.pred-R.k)),np.mean(np.abs(R.kn-R.k)),np.sqrt(np.mean((R.pred-R.k)**2))
models=[('ridge rich',lambda:None,feats),('RF rich',lambda:RandomForestRegressor(n_estimators=300,min_samples_leaf=5,max_features=0.5,random_state=0,n_jobs=-1),feats),
 ('ET rich',lambda:ExtraTreesRegressor(n_estimators=300,min_samples_leaf=5,max_features=0.7,random_state=0,n_jobs=-1),feats),
 ('GBR rich',lambda:GradientBoostingRegressor(n_estimators=100,max_depth=2,learning_rate=0.03,subsample=0.8,random_state=0),feats),
 ('HGB rich',lambda:HistGradientBoostingRegressor(max_iter=100,max_depth=2,learning_rate=0.05,l2_regularization=1.0,random_state=0),feats),
 ('MLP rich',lambda:MLPRegressor(hidden_layer_sizes=(16,),alpha=1.0,max_iter=400,random_state=0),feats),
 ('RF small',lambda:RandomForestRegressor(n_estimators=300,min_samples_leaf=8,max_features=0.6,random_state=0,n_jobs=-1),['kn','k_l1','k_l2','k_l3','k_l4','k_l5','k_l6','k_l7','sin1','cos1'])]
for name,maker,fs in models:
    if name=='ridge rich':
        mae,base,rmse=ev_ridge(fs)
    else: mae,base,rmse=ev_sklearn(maker,fs)
    print('%-12s MAE %.4f (kn %.4f, %+.1f%%) RMSE %.4f'%(name,mae,base,(mae/base-1)*100,rmse))
