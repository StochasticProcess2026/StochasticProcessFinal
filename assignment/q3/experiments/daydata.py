import pandas as pd, numpy as np

def build_days(df, season=None):
    """Build daily table with features using only same-day observations (history features assigned by lag later)."""
    df=df.copy(); df['date']=df.time.dt.normalize()
    rows=[]
    for (s,day),g in df.groupby(['site','date']):
        g=g.sort_values('time')
        ng=g.nwp_ghi.to_numpy(); lg=g.lmd_ghi.to_numpy(); nt=g.nwp_temp.to_numpy(); lt=g.lmd_temp.to_numpy(); p=g.power_mw.to_numpy(); cap=g.capacity_mw.iloc[0]
        def stats(a,pre):
            d={}
            d[pre+'sum']=a.sum()/1000
            d[pre+'mean']=a.mean(); d[pre+'max']=a.max(); d[pre+'std']=a.std()
            if a.mean()>0:
                d[pre+'cv']=a.std()/a.mean()
                d[pre+'rough']=np.abs(np.diff(a)).mean()/a.mean()
            else:
                d[pre+'cv']=0; d[pre+'rough']=0
            return d
        r={'site':s,'date':day,'doy':int((day-pd.Timestamp('2025-01-01')).days),'cap':cap}
        r.update(stats(ng,'n')); r.update(stats(lg,'l')); r.update(stats(p,'p'))
        r['nt_mean']=nt.mean(); r['nt_std']=nt.std(); r['lt_mean']=lt.mean(); r['lt_std']=lt.std()
        r['diff_mean']=(ng-lg).mean(); r['diff_mae']=np.abs(ng-lg).mean(); r['diff_rmse']=np.sqrt(((ng-lg)**2).mean())
        rows.append(r)
    D=pd.DataFrame(rows).sort_values(['site','date']).reset_index(drop=True)
    return D

def add_daily_derived(D, n_lags=7):
    """Add normalized k, kn, anomalies, lags etc. Requires D sorted by site,date and containing full year or at least contiguous days."""
    D=D.copy()
    D['sin1']=np.sin(2*np.pi*D.doy/365); D['cos1']=np.cos(2*np.pi*D.doy/365)
    D['sin2']=np.sin(4*np.pi*D.doy/365); D['cos2']=np.cos(4*np.pi*D.doy/365)
    # For normalized clearness use smooth seasonal clear-sky fit computed per site from available data (train periods only ideally)
    return D
