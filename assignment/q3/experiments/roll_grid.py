import sys; sys.path.insert(0,'experiments')
import numpy as np, pandas as pd
import pipeline_cv2 as P, eval_grid as G

folds=[(120,152),(152,184),(184,216),(216,248),(248,280),(280,312),(312,344)]
feat_sets={
 'none':None,
 'kn':['kn'],
 'kn+k1':['kn','k_l1'],
 'kn+hist3':['kn','k_l1','k_l2','k_l3'],
 'kn+hist7':['kn']+[f'k_l{i}' for i in range(1,8)],
 'kn+ewm2':['kn','k_ewm2'],
 'kn+ewm2357':['kn','k_ewm2','k_ewm3','k_ewm5','k_ewm7'],
}
DR=G.DR
for spec in ['lin','quad','quadT']:
    # collect per fold power model trained on doy<a
    fold_ms={a:G.fit_power(P.df[P.df.doy<a],spec) for a,b in folds}
    for fname,feats in feat_sets.items():
        recs_all=[]
        for a,b in folds:
            recs=G.collect(DR,P.df,a,b,None,feats,lam=100.0)
            for r in recs:
                r['fold']=a; r['p0']=G.pred_power(fold_ms[a],r['site'],r['g']); recs_all.append(r)
        for beta in ([0] if feats is None else [0.5,0.75,1.0]):
            errs={s:[] for s in 'ABC'}
            for r in recs_all:
                p=r['p0']
                if feats is not None and beta>0:
                    ratio=r['khat']/max(r['kn'],1e-6); p=p*(1+beta*(ratio-1))
                errs[r['site']].append(np.abs(p-r['y']).mean()/r['cap']*100)
            per={k:np.mean(v) for k,v in errs.items()}
            print('ROLL spec %-6s %-10s beta %.2f avg %.4f per %s'%(spec,fname,beta,np.mean(list(per.values())),{k:round(v,3) for k,v in per.items()}))
