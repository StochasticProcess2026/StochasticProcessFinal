import sys; sys.path.insert(0,'experiments')
from harness import *
tr=train[train.time<CUTOFF]

def basis(x, t=None, knots=None, deg=1, temp=False):
    cols=[x**i for i in range(1,deg+1)] if deg>0 else []
    if deg==0: cols=[x]
    if knots is not None:
        for k in knots: cols.append(np.maximum(0,x-k))
    F=np.column_stack(cols)
    if temp:
        F=np.column_stack([F, x*(t/10.0), x*(t/10.0)**2])
    return F

def fit_qr(F,y,lam=1e-6,quant=0.5,iters=60,eps=1e-4):
    if quant==0.5:
        w=np.ones(len(y))
        c=np.linalg.solve(F.T@F+lam*np.eye(F.shape[1]), F.T@y)
        for _ in range(iters):
            r=y-F@c; w=1.0/np.maximum(np.abs(r),eps)
            # normalized weights to avoid scale issues
            w=w/np.mean(w)
            c=np.linalg.solve(F.T@(w[:,None]*F)+lam*np.eye(F.shape[1]), F.T@(w*y))
        return c
    else:
        w=np.ones(len(y))
        c=np.linalg.solve(F.T@F+lam*np.eye(F.shape[1]), F.T@y)
        for _ in range(iters):
            r=y-F@c; w=(quant*(r>=0)+(1-quant)*(r<0))/np.maximum(np.abs(r),eps)
            w=w/np.mean(w)
            c=np.linalg.solve(F.T@(w[:,None]*F)+lam*np.eye(F.shape[1]), F.T@(w*y))
        return c

def build_models(df, knots=None, deg=1, temp=False, quant=0.5, lam=1e-4):
    M={}
    for s,d in df.groupby('site'):
        x=d.nwp_ghi.to_numpy()/1000; t=d.nwp_temp.to_numpy()
        F=basis(x,t,knots,deg,temp)
        y=(d.power_mw/d.capacity_mw).to_numpy()
        c=fit_qr(F,y,lam=lam,quant=quant)
        M[s]=(c,knots,deg,temp,quant)
    return M

def pred(M,s,h,t):
    c,knots,deg,temp,quant=M[s]
    x=t.nwp_ghi.to_numpy()/1000; tt=t.nwp_temp.to_numpy()
    F=basis(x,tt,knots,deg,temp)
    return np.clip(F@c,0,None)*t.capacity_mw.to_numpy()

if __name__=='__main__':
    configs=[
      ('linear L2',None,1,False,0.5),
      ('linear L1',None,1,False,0.5),
      ('knots.2,.4,.6,.8 L2',[.2,.4,.6,.8],1,False,0.5),
      ('knots.1..9 L2',[.1,.2,.3,.4,.5,.6,.7,.8,.9],1,False,0.5),
      ('knots.2,.4,.6,.8 L1',[.2,.4,.6,.8],1,False,0.5),
      ('knots.1..9 L1',[.1,.2,.3,.4,.5,.6,.7,.8,.9],1,False,0.5),
      ('knots+temp L2',[.2,.4,.6,.8],1,True,0.5),
      ('knots+temp L1',[.2,.4,.6,.8],1,True,0.5),
      ('quad L2',None,2,False,0.5),
      ('quad L1',None,2,False,0.5),
    ]
    for name,knots,deg,temp,q in configs:
        # q 0.5 overloaded: need explicit flag L1
        pass
    # redo with explicit flag
    def fitq(F,y,lam,is_l1):
        if not is_l1:
            return np.linalg.solve(F.T@F+lam*np.eye(F.shape[1]), F.T@y)
        w=np.ones(len(y)); r=np.zeros(len(y))
        c=np.linalg.solve(F.T@F+lam*np.eye(F.shape[1]), F.T@y)
        for _ in range(100):
            r=y-F@c; w=1.0/np.maximum(np.abs(r),1e-3); w/=w.mean()
            c=np.linalg.solve(F.T@(w[:,None]*F)+lam*np.eye(F.shape[1]), F.T@(w*y))
        return c
    for name,knots,deg,temp,is_l1 in [
      ('linear L2',None,1,False,False),('linear L1',None,1,False,True),
      ('knots4 L2',[.2,.4,.6,.8],1,False,False),('knots9 L2',[.1,.2,.3,.4,.5,.6,.7,.8,.9],1,False,False),
      ('knots4 L1',[.2,.4,.6,.8],1,False,True),('knots9 L1',[.1,.2,.3,.4,.5,.6,.7,.8,.9],1,False,True),
      ('knots4+temp L1',[.2,.4,.6,.8],1,True,True),('knots4+temp L2',[.2,.4,.6,.8],1,True,False),
      ('quad L2',None,2,False,False),('quad L1',None,2,False,True)]:
        M={}
        for s,d in tr.groupby('site'):
            x=d.nwp_ghi.to_numpy()/1000; t=d.nwp_temp.to_numpy(); F=basis(x,t,knots,deg,temp)
            y=(d.power_mw/d.capacity_mw).to_numpy(); M[s]=(fitq(F,y,1e-4,is_l1),knots,deg,temp)
        per,avg=nmae(CASES,lambda s,h,t: np.clip(basis(t.nwp_ghi.to_numpy()/1000,t.nwp_temp.to_numpy(),M[s][1],M[s][2],M[s][3])@M[s][0],0,None)*t.capacity_mw.to_numpy())
        report(name,per,avg)
