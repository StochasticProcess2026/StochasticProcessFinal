import sys; sys.path.insert(0,'experiments')
import numpy as np, pandas as pd
import final_eval as F
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
fixed={s:np.array([1.0,0.03,-0.30,0.0,0.0]) for s in 'ABC'}
D=F.add_feats(F.Dall,fixed,spans=(2,3,5,7))
# add mean features
for s,d in D.groupby('site'): pass
for span in [2,3,5]:
    D[f'k_mean{span}']=np.nan
for s,d in D.groupby('site'):
    d=d.sort_values('doy'); k=d.k.to_numpy()
    for W in [1,2,3,5,7]:
        v=np.full(len(d),np.nan)
        for t in range(7,len(d)): v[t]=k[t-W:t].mean()
        D.loc[d.index,f'k_mean{W}']=v
folds=[(90,122),(122,154),(154,186),(186,218),(218,250),(250,282),(282,314),(314,346)]
basefeats=['kn','k_ewm2','k_ewm3','k_ewm5','k_ewm7']
# custom interaction features function
def add_inter(D):
    D=D.copy(); D['d2']=D.kn-D.k_ewm2; D['kn_ewm']=D.kn*D.k_ewm2; D['ewm_sq']=D.k_ewm2**2; D['kn_sq']=D.kn**2; D['abs_d']=np.abs(D.d2); D['d_sq']=D.d2**2
    return D
Di=add_inter(D)
def evaluate(feats, model_maker, lam=10.0, Duse=Di):
    kerr=[];kbase=[]; per={s:[] for s in 'ABC'}
    for a,b in folds:
        for s in 'ABC':
            tr=Duse[Duse.site==s].sort_values('doy'); tr=tr[tr.doy<a].dropna(subset=feats+['ek']); te=Duse[Duse.site==s].sort_values('doy'); te=te[(te.doy>=a)&(te.doy<b)].dropna(subset=feats+['ek'])
            Xtr=tr[feats].to_numpy(); ytr=tr.ek.to_numpy(); Xte=te[feats].to_numpy()
            if model_maker is None:
                mod=F.fit_ridge(Xtr,ytr,lam); pred=F.pred_ridge(mod,Xte)
            else:
                m=model_maker(); m.fit(Xtr,ytr); pred=m.predict(Xte)
            ph=te.kn.to_numpy()+pred; e=np.abs(ph-te.k.to_numpy()); kerr.extend(e); kbase.extend(np.abs(te.kn.to_numpy()-te.k.to_numpy())); per[s].extend(e)
    return np.mean(kerr),np.mean(kbase),{s:round(np.mean(v),4) for s,v in per.items()}
print('base ridge',evaluate(basefeats,None,10.0))
print('ridge+interactions',evaluate(basefeats+['d2','kn_ewm','ewm_sq','kn_sq','abs_d','d_sq'],None,10.0))
print('ridge+abs_d',evaluate(basefeats+['abs_d'],None,10.0))
print('ridge+interaction kewm*d',evaluate(basefeats+['kn_ewm'],None,10.0))
print('ridge windows mean',evaluate(['kn','k_mean2','k_mean3','k_mean5','k_mean7'],None,10.0))
for name,maker,feats in [
 ('HGB small',lambda:HistGradientBoostingRegressor(max_iter=100,max_depth=2,learning_rate=0.05,l2_regularization=1.0,min_samples_leaf=15,random_state=0),basefeats),
 ('HGB tiny',lambda:HistGradientBoostingRegressor(max_iter=60,max_depth=1,learning_rate=0.05,l2_regularization=1.0,min_samples_leaf=20,random_state=0),basefeats),
 ('GBR small',lambda:GradientBoostingRegressor(n_estimators=60,max_depth=1,learning_rate=0.05,subsample=0.8,random_state=0),basefeats),
 ('RF small',lambda:RandomForestRegressor(n_estimators=300,min_samples_leaf=15,max_features=0.8,random_state=0,n_jobs=-1),basefeats),
]:
    print(name,evaluate(feats,maker))
