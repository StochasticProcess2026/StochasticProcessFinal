import sys; sys.path.insert(0,'experiments')
import numpy as np, pandas as pd
import final_eval as F
pars_full=F.fit_envelope(F.Dall)
folds=[(90,122),(122,154),(154,186),(186,218),(218,250),(250,282),(282,314),(314,346)]
# note doy up to 345? Dec11/12; 2025 has 365 days doy0..364. last b=346 exceeds by 1; fine date up to 364 only, clip b=min(b,365)
folds=[(a,min(b,365)) for a,b in folds]
all_res=[]
def run(name,feats,lam,beta,pars):
    for a,b in folds:
        days=list(range(a,min(b,365)))
        R=F.eval_scheme(F.Dall,F.df,a,days,feats,lam,beta,pars)
        R['fold']=a; R['scheme']=name; all_res.append(R)
run('SeasonalNaive',None,0,0,pars_full) if False else None
# baseline and schemes
run('baseline',None,0,0,pars_full)
for name,feats,lam,beta in [
 ('forecast_only',['kn'],30,0.75),
 ('ewm2_l10_b75',['kn','k_ewm2'],10,0.75),
 ('ewm2_l30_b75',['kn','k_ewm2'],30,0.75),
 ('ewm2357_l10_b75',['kn','k_ewm2','k_ewm3','k_ewm5','k_ewm7'],10,0.75),
 ('ewm2357_l30_b75',['kn','k_ewm2','k_ewm3','k_ewm5','k_ewm7'],30,0.75),
 ('ewm2357_l30_b100',['kn','k_ewm2','k_ewm3','k_ewm5','k_ewm7'],30,1.0),
 ('ewm2357_l30_b50',['kn','k_ewm2','k_ewm3','k_ewm5','k_ewm7'],30,0.5),
 ('hist7_l30_b75',['kn']+[f'k_l{i}' for i in range(1,8)],30,0.75),
]:
    run(name,feats,lam,beta,pars_full)
R=pd.concat(all_res,ignore_index=True)
R.to_csv('experiments/final_rolling_results.csv',index=False)
print('n day-site',len(R[R.scheme=='baseline']))
print(R.groupby('scheme').apply(lambda g: pd.Series({'avg':g.nmae.mean(),'A':g[g.site=='A'].nmae.mean(),'B':g[g.site=='B'].nmae.mean(),'C':g[g.site=='C'].nmae.mean()}),include_groups=False).round(4).to_string())
# seasonal breakdown for baseline, ewm2_l10_b75, ewm2357_l10_b75
def season(doy):
    m=int(doy)
    if m<152: return 'Spring(Mar-May)'
    if m<244: return 'Summer(Jun-Aug)'
    if m<335: return 'Autumn(Sep-Nov)'
    return 'Winter(Dec)'
R['season']=R.doy.apply(season)
for sc in ['baseline','forecast_only','ewm2_l10_b75','ewm2357_l10_b75']:
    print('---',sc); print(R[R.scheme==sc].groupby('season').nmae.mean().round(4).to_string())
# paired improvement stats per day-site
base=R[R.scheme=='baseline'].set_index(['site','doy']).nmae
for sc in ['forecast_only','ewm2_l10_b75','ewm2357_l10_b75']:
    x=R[R.scheme==sc].set_index(['site','doy']).nmae
    diff=base-x
    print(sc,'mean diff %.4f pp'%diff.mean(),'rel %.1f%%'%(diff.mean()/base.mean()*100),'std %.3f'%diff.std(),'win rate %.1f%%'%((diff>0).mean()*100),'t=%.2f'%(diff.mean()/(diff.std()/np.sqrt(len(diff)))))
