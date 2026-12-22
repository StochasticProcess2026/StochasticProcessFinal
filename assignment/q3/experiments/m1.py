import sys; sys.path.insert(0,'experiments')
from harness import *
tr=train[train.time<CUTOFF]

def basis_xy(x,t,deg=2,tdeg=1,inter=True):
    cols=[]
    for i in range(1,deg+1): cols.append(x**i)
    for j in range(1,tdeg+1): cols.append(t**j)
    if inter:
        for i in range(1,deg+1):
            for j in range(1,tdeg+1): cols.append(x**i*t**j)
    return np.column_stack(cols)

def fit_map(df,deg=1,tdeg=0,inter=False,ridge=1e-6,clip_hi=True):
    M={}
    for s,d in df.groupby('site'):
        x=d.nwp_ghi.to_numpy()/1000; t=(d.nwp_temp.to_numpy()-15)/15
        F=basis_xy(x,t,deg,tdeg,inter)
        y=(d.power_mw/d.capacity_mw).to_numpy()
        c=np.linalg.solve(F.T@F+ridge*np.eye(F.shape[1]),F.T@y)
        M[s]=(c,deg,tdeg,inter,clip_hi)
    return M

def pred_map(M,s,h,t):
    c,deg,tdeg,inter,clip_hi=M[s]
    x=t.nwp_ghi.to_numpy()/1000; tt=(t.nwp_temp.to_numpy()-15)/15
    F=basis_xy(x,tt,deg,tdeg,inter)
    p=F@c
    return np.clip(p,0,0.82 if clip_hi else None)*t.capacity_mw.to_numpy()

if __name__=='__main__':
    for deg,tdeg,inter in [(1,0,False),(2,0,False),(3,0,False),(4,0,False),(1,1,False),(2,1,True),(3,1,True),(2,2,True),(3,2,True)]:
        M=fit_map(tr,deg,tdeg,inter)
        per,avg=nmae(CASES,lambda s,h,t:pred_map(M,s,h,t))
        report(f'pow nwp deg{deg} t{tdeg} inter{inter}',per,avg)
