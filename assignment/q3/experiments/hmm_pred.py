import numpy as np, pandas as pd
rng=np.random.default_rng(0)

def logpdf_mvn(X,mu,C):
    d=len(mu); sign,logdet=np.linalg.slogdet(C)
    diff=X-mu; inv=np.linalg.inv(C)
    return -0.5*(d*np.log(2*np.pi)+logdet+np.einsum('ij,jk,ik->i',diff,inv,diff))

def fit_hmm_mvn(X,K,iters=60,n_init=3,reg=1e-4):
    n,d=X.shape; best=None
    for init in range(n_init):
        # init via kmeans-ish quantiles on first dim
        order=np.argsort(X[:,0]); mu=np.array([X[order[int((i+0.5)*n/K)]].copy() for i in range(K)])
        C=np.array([np.cov(X.T)+reg*np.eye(d) for _ in range(K)])
        A=np.eye(K)*0.7+0.3/K; pi=np.ones(K)/K; prev=-1e18
        for it in range(iters):
            B=np.zeros((n,K))
            for k in range(K): B[:,k]=np.exp(logpdf_mvn(X,mu[k],C[k]))
            B=np.maximum(B,1e-300)
            al=np.zeros((n,K)); c=np.zeros(n); al[0]=pi*B[0]; c[0]=al[0].sum(); al[0]/=c[0]
            for t in range(1,n):
                al[t]=(al[t-1]@A)*B[t]; c[t]=al[t].sum(); al[t]/=c[t]
            be=np.zeros((n,K)); be[-1]=1
            for t in range(n-2,-1,-1):
                be[t]=(A@(B[t+1]*be[t+1]))/c[t+1]
            g=al*be; g/=g.sum(1,keepdims=True); ll=np.sum(np.log(c))
            xi_sum=np.zeros((K,K))
            for t in range(n-1):
                xi=al[t][:,None]*A*(B[t+1]*be[t+1])[None,:]/c[t+1]; xi_sum+=xi
            A=(xi_sum+1e-6)/(xi_sum.sum(1,keepdims=True)+1e-6*K)
            pi=g[0]; Nk=g.sum(0)+1e-9; mu=(g.T@X)/Nk[:,None]
            C=np.zeros((K,d,d))
            for k in range(K):
                diff=X-mu[k]; C[k]=(g[:,k][:,None]*diff).T@diff/Nk[k]+reg*np.eye(d)
            if abs(ll-prev)<1e-6: break
            prev=ll
        if best is None or ll>best[0]: best=(ll,A,mu,C,pi,g)
    return best

def prepare(Dall, cutoff_doy, cs_mode='clim'):
    # daily k/kn using seasonal envelope from all days (climatology) - consistent with pipeline_cv2
    import pipeline_cv2 as P
    D=P.add_season_and_lags(Dall, cutoff_doy, cs_mode='clim')
    return D

if __name__=='__main__':
    import sys; sys.path.insert(0,'experiments')
    import pipeline_cv2 as P
    Dall=P.Dall
    Dfull=P.add_season_and_lags(Dall, None, cs_mode='clim')
    folds=[(120,152),(152,184),(184,216),(216,248),(248,280),(280,312),(312,344)]
    for K in [2,3,4]:
        rows=[]
        for a,b in folds:
            for s in 'ABC':
                d=Ffull=Ffull if False else Dfull[Dfull.site==s].sort_values('doy').reset_index(drop=True)
                tr=d[d.doy<a]; te=d[(d.doy>=a)&(d.doy<b)].reset_index(drop=True)
                X=tr[['k','kn']].to_numpy()
                # standardize
                mu0=X.mean(0); sd0=X.std(0)+1e-9; Xs=(X-mu0)/sd0
                ll,A,mu,C,pi,g=fit_hmm_mvn(Xs,K,iters=50,n_init=2)
                # transform params back
                mu_raw=mu*sd0+mu0; C_raw=C*np.outer(sd0,sd0)
                # forward filter over history days through last train day? For each test day we need posterior over states given ALL observed days up to previous day + today's kn.
                # run filter over full sequence where for train and earlier test days both observed; for test day only kn observed.
                # For each te day independently, belief prior at day-1 is filtered using observed days up to d-1 (assume within block past test days' k not allowed! Prediction each day uses only 7-day history; but samples independent. However our model can use yesterday's k which is in history. For rolling evaluation day t, history includes t-1... so we can use all past up to t-1; that's valid. Good.)
                # run continuous filter over sequence; for test day compute posterior using prior (from t-1 filtered) and kn emission only, then continue filter after observing k (for next day)
                filtered=np.zeros((len(d),K)); predk=np.zeros(len(d))
                for t in range(len(d)):
                    kn_t=d.kn.iloc[t]
                    # likelihood of kn marginals
                    lik=np.array([np.exp(logpdf_mvn(np.array([[kn_t]]),mu_raw[j][1:2],C_raw[j][1:,1:])[0]) for j in range(K)])
                    # handle 1d indexing properly later
                    lik=np.maximum(lik,1e-300)
                    prior=pi if t==0 else filtered[t-1]@A
                    post=prior*lik; post/=post.sum()
                    # predicted k: sum_s post_s * E[k|kn,s]
                    ek=np.array([mu_raw[j,0]+C_raw[j,0,1]/(C_raw[j,1,1]+1e-12)*(kn_t-mu_raw[j,1]) for j in range(K)])
                    predk[t]=post@ek
                    # update filtered with observed k (available for all past; for test day we allow using k afterwards for next day, valid because next day history includes it)
                    joint=np.array([np.exp(logpdf_mvn(np.array([[d.k.iloc[t],kn_t]]),mu_raw[j],C_raw[j])[0]) for j in range(K)])
                    post2=prior*np.maximum(joint,1e-300); post2/=post2.sum()
                    filtered[t]=post2
                for t in range(len(d)):
                    if a<=d.doy.iloc[t]<b:
                        rows.append((s,d.doy.iloc[t],d.k.iloc[t],d.kn.iloc[t],predk[t]))
        R=pd.DataFrame(rows,columns=['site','doy','k','kn','pred'])
        print('K',K,'n',len(R),'k MAE %.4f (kn %.4f, %+.1f%%)'%(np.mean(np.abs(R.pred-R.k)),np.mean(np.abs(R.kn-R.k)),(np.mean(np.abs(R.pred-R.k))/np.mean(np.abs(R.kn-R.k))-1)*100))
        # downstream beta scaling need p0; skip here to save: evaluate later if promising
