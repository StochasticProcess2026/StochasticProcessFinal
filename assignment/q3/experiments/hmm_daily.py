import pandas as pd, numpy as np
rng=np.random.default_rng(1)
df=pd.read_csv('Wanxiang_PV_Student/train.csv',parse_dates=['time']); df['date']=df.time.dt.normalize()
days={}
for s,d in df.groupby('site'):
    g=d.groupby('date')
    day=pd.DataFrame({'lmd':g.lmd_ghi.sum()/1000,'nwp':g.nwp_ghi.sum()/1000,'lt':g.lmd_temp.mean(),'nt':g.nwp_temp.mean()})
    day['doy']=np.arange(len(day))
    env=day.lmd.rolling(31,center=True,min_periods=10).quantile(0.95)
    envn=day.nwp.rolling(31,center=True,min_periods=10).quantile(0.95)
    day['k']=day.lmd/env; day['kn']=day.nwp/envn
    X=np.c_[np.ones(len(day)),np.sin(2*np.pi*day.doy/365),np.cos(2*np.pi*day.doy/365),np.sin(4*np.pi*day.doy/365),np.cos(4*np.pi*day.doy/365)]
    day['lt_a']=day['lt'].to_numpy()-X@np.linalg.lstsq(X,day['lt'].to_numpy(),rcond=None)[0]
    day['nt_a']=day['nt'].to_numpy()-X@np.linalg.lstsq(X,day['nt'].to_numpy(),rcond=None)[0]
    days[s]=day.reset_index(drop=True)

def gauss_logpdf(X,mu,var):
    return -0.5*np.sum(np.log(2*np.pi*var))-0.5*np.sum((X-mu)**2/var,axis=1)

def fit_hmm(X,K,iters=100,n_init=5,diag=True,ties=False):
    n,d=X.shape; best=None
    for init in range(n_init):
        # init from quantile bins of first PC
        order=np.argsort(X[:,0]); mu=np.array([X[order[int((i+0.5)*n/K)]].copy() for i in range(K)])
        var=np.tile(np.var(X,axis=0)+1e-3,(K,1))
        A=np.eye(K)*0.7+0.3/K; pi=np.ones(K)/K
        prev=-np.inf
        for it in range(iters):
            # forward-backward
            B=np.zeros((n,K))
            for k in range(K): B[:,k]=np.exp(gauss_logpdf(X,mu[k],var[k]))
            B=np.maximum(B,1e-300)
            al=np.zeros((n,K)); c=np.zeros(n)
            al[0]=pi*B[0]; c[0]=al[0].sum(); al[0]/=c[0]
            for t in range(1,n):
                al[t]=(al[t-1]@A)*B[t]; c[t]=al[t].sum(); al[t]/=c[t]
            be=np.zeros((n,K)); be[-1]=1
            for t in range(n-2,-1,-1):
                be[t]=(A@(B[t+1]*be[t+1]))/c[t+1]
            g=al*be; g/=g.sum(1,keepdims=True)
            ll=np.sum(np.log(c))
            # xi sum
            xi_sum=np.zeros((K,K))
            for t in range(n-1):
                xi=al[t][:,None]*A*(B[t+1]*be[t+1])[None,:]/c[t+1]
                xi_sum+=xi
            A=(xi_sum+1e-6)/ (xi_sum.sum(1,keepdims=True)+1e-6*K)
            pi=g[0]
            Nk=g.sum(0)+1e-9
            mu=(g.T@X)/Nk[:,None]
            var=np.zeros((K,d))
            for k in range(K): var[k]=(g[:,k][:,None]*(X-mu[k])**2).sum(0)/Nk[k]
            if abs(ll-prev)<1e-6: break
            prev=ll
        if best is None or ll>best[0]: best=(ll,A,mu,np.sqrt(var),g,pi,it)
    return best

if __name__=='__main__':
    for feats in [['k'],['k','lt_a'],['k','kn']]:
        print('##### feats',feats)
        for K in [2,3,4]:
            toc=0; ntot=0
            for s in 'ABC':
                day=days[s]; X=day[feats].to_numpy(); X=(X-X.mean(0))/X.std(0)
                ll,A,mu,sd,g,pi,it=fit_hmm(X,K)
                toc+=ll; ntot+=len(X)
                if K==3:
                    print('site',s,'K3 A=\n',np.round(A,2),'means raw\n',np.round(mu*day[feats].std().to_numpy()+day[feats].mean().to_numpy(),2),'sd raw',np.round(sd*day[feats].std().to_numpy(),2))
                    print('state counts',np.bincount(g.argmax(1),minlength=K))
            # params per state: mu,var diag (d*2) + A rows (K*(K-1)) per series approx
            d=len(feats)
            kpar=K*(2*d)+K*(K-1)
            bic=-2*toc+3*kpar*np.log(365)
            print('K',K,'ll/day %.4f'%(toc/ntot),'bic %.1f'%bic)
