import sys; sys.path.insert(0,'Wanxiang_PV_Student'); sys.path.insert(0,'experiments')
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import solution, final_eval as F
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']
plt.rcParams['axes.unicode_minus']=False
plt.rcParams['font.size']=10.5

C={'sn':'#B8B8C4','base':'#8C9BAA','ours':'#C0392B','acc':'#2E6F9E','grid':'#E3E6EA'}

# ---------- Fig 1: official validation ----------
O=pd.read_csv('experiments/official_cases.csv')
sites=['A','B','C']; x=np.arange(len(sites)+1)
vals={'SeasonalNaive':[], 'Baseline Ridge':[], 'Proposed':[]}
for s in sites:
    d=O[O.site==s]; vals['SeasonalNaive'].append(d.nmae_sn.mean()); vals['Baseline Ridge'].append(d.nmae_base.mean()); vals['Proposed'].append(d.nmae_sol.mean())
# overall avg of site means
vals={k:v+[np.mean(v)] for k,v in vals.items()}
fig,ax=plt.subplots(figsize=(7.2,4.0),dpi=200)
w=0.26; labels=list(vals.keys()); cols=[C['sn'],C['base'],C['ours']]
for i,(k,col) in enumerate(zip(labels,cols)):
    b=ax.bar(x+(i-1)*w, vals[k], width=w, color=col, label=k, edgecolor='white', linewidth=0.6)
    for rect,v in zip(b,vals[k]):
        ax.text(rect.get_x()+rect.get_width()/2, v+0.04, f'{v:.2f}', ha='center', va='bottom', fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels(['场站 A','场站 B','场站 C','三站平均'])
ax.set_ylabel('nMAE (%)'); ax.set_ylim(0,4.15)
ax.set_title('官方本地验证集（2025年12月，12个样本）', fontsize=12, pad=10)
ax.legend(frameon=False, ncol=3, loc='upper right', bbox_to_anchor=(1.0,1.0), fontsize=9)
ax.grid(axis='y', color=C['grid'], linewidth=0.8); ax.set_axisbelow(True)
for sp in ['top','right']: ax.spines[sp].set_visible(False)
plt.tight_layout(); plt.savefig('report/figures/fig1_official_validation.png'); plt.close()

# ---------- Fig 2: seasonal rolling ----------
S=pd.read_csv('experiments/seasonal_table.csv')
order=['春季(3-5月)','夏季(6-8月)','秋季(9-11月)','冬季(12月)']
S=S.set_index('season').loc[order].reset_index()
x=np.arange(len(S)); fig,ax=plt.subplots(figsize=(7.4,4.0),dpi=200)
w=0.26
for i,(col,label,c) in enumerate([('sn','SeasonalNaive',C['sn']),('base','Baseline Ridge',C['base']),('sol','Proposed',C['ours'])]):
    b=ax.bar(x+(i-1)*w,S[col],width=w,color=c,label=label,edgecolor='white',linewidth=0.6)
    for rect,v in zip(b,S[col]):
        ax.text(rect.get_x()+rect.get_width()/2,v+0.05,f'{v:.2f}',ha='center',va='bottom',fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(S.season); ax.set_ylabel('nMAE (%)'); ax.set_ylim(0,5.9)
ax.set_title('滚动验证的分季节误差（8个32天区间，共768个场站-日样本）',fontsize=11.5,pad=10)
ax.legend(frameon=False,ncol=3,loc='upper right')
ax.grid(axis='y',color=C['grid'],linewidth=0.8); ax.set_axisbelow(True)
for sp in ['top','right']: ax.spines[sp].set_visible(False)
plt.tight_layout(); plt.savefig('report/figures/fig2_seasonal_rolling.png'); plt.close()

# ---------- Fig 3: regime analysis ----------
T=pd.read_csv('experiments/today_jump_table.csv'); P7=pd.read_csv('experiments/past_std_table.csv')
fig,axes=plt.subplots(1,2,figsize=(8.4,3.6),dpi=200,sharey=True)
for ax,tab,title in [(axes[0],T,'按预测日天气突变幅度分组\n（|k_t − k_{t-1}| 三分位）'),(axes[1],P7,'按过去7天天气波动分组\n（历史 k 标准差三分位）')]:
    x=np.arange(len(tab)); w=0.34
    ax.bar(x-w/2,tab.base,width=w,color=C['base'],label='Baseline Ridge')
    ax.bar(x+w/2,tab.sol,width=w,color=C['ours'],label='Proposed')
    for i in range(len(tab)):
        rel=(tab.sol.iloc[i]/tab.base.iloc[i]-1)*100
        yy=max(tab.base.iloc[i],tab.sol.iloc[i])+0.12
        ax.text(x[i],yy,f'{rel:+.1f}%',ha='center',va='bottom',fontsize=8.5,color=(C['ours'] if rel<0 else '#7D3C98'),fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(tab.iloc[:,0]); ax.set_ylim(0,4.55)
    ax.set_title(title,fontsize=10.5,pad=8)
    ax.grid(axis='y',color=C['grid'],linewidth=0.8); ax.set_axisbelow(True)
    for sp in ['top','right']: ax.spines[sp].set_visible(False)
axes[0].set_ylabel('nMAE (%)'); axes[0].legend(frameon=False,loc='upper left',fontsize=9)
plt.tight_layout(); plt.savefig('report/figures/fig3_regime_analysis.png'); plt.close()

# ---------- Fig 4: failure and success cases ----------
fixed={s:np.array([1.0,0.03,-0.30,0.0,0.0]) for s in 'ABC'}
D=F.add_feats(F.Dall,fixed,spans=(2,3,5,7))
feats=list(solution.FEATURES)
def case_data(site,day):
    tr=df[df.doy<day]
    mods=F.fit_site_models(D[D.doy<day],feats,solution.LAM)
    r=D[(D.site==site)&(D.doy==day)].iloc[0]
    X=np.array([[r[f] for f in feats]]); khat=r.kn+float(F.pred_ridge(mods[site],X)[0])
    # power curves
    trs=df[df.site==site]; x=trs[trs.doy<day].nwp_ghi.to_numpy()/1000; yy=(trs[trs.doy<day].power_mw/trs[trs.doy<day].capacity_mw).to_numpy(); co=(x@yy)/(x@x+1)
    g=df[(df.site==site)&(df.doy==day)].sort_values('time'); cap=g.capacity_mw.iloc[0]
    hist=df[(df.site==site)&(df.doy>=day-7)&(df.doy<day)].sort_values('time')
    fc=g[['site','time','capacity_mw','nwp_ghi','nwp_temp']].copy()
    models=solution.fit(tr); psol=solution.predict(models,hist.copy(),fc)
    pbase=np.clip(co*g.nwp_ghi.to_numpy()/1000,0,1)*cap
    # daily history k values
    hd=D[(D.site==site)&(D.doy>=day-7)&(D.doy<=day)].sort_values('doy')
    return dict(khat=khat,k=r.k,kn=r.kn,hist_k=hd[hd.doy<day].k.to_numpy(),y=g.power_mw.to_numpy(),psol=psol,pbase=pbase,time=g.time,co=co)
df=pd.read_csv('Wanxiang_PV_Student/train.csv',parse_dates=['time']); df['date']=df.time.dt.normalize(); df['doy']=(df.date-pd.Timestamp('2025-01-01')).dt.days
cases=[('B',250,'失败案例：场站 B，2025-09-08','过去一周持续多云，预测日转晴'),('A',161,'成功案例：场站 A，2025-06-11','前期晴稳，预测日前两天转多云')]
fig,axes=plt.subplots(2,2,figsize=(9.2,6.2),dpi=200,gridspec_kw={'height_ratios':[1,1.25]})
for j,(site,day,title,sub) in enumerate(cases):
    d=case_data(site,day)
    ax=axes[0,j]
    hk=d['hist_k']; xh=np.arange(len(hk))
    ax.bar(xh,hk,color=C['acc'],width=0.68,label='过去7天观测晴空指数')
    xt=[8.2,9.2,10.2]; tv=[float(d['k']),float(d['kn']),float(d['khat'])]; tc=['#5D6D7E',C['base'],'#E6A23C']; tl=['实际','预报','预测']
    ax.bar(xt,tv,color=tc,width=0.72)
    for xi,vi,lab in zip(xt,tv,tl):
        ax.text(xi,vi+max(tv)*0.03,f'{lab}\n{vi:.1f}',ha='center',va='bottom',fontsize=8)
    ax.set_xticks([3,9.2]); ax.set_xticklabels(['过去7天历史观测','预测日'],fontsize=9)
    ax.set_title(title+'\n'+sub,fontsize=10.3)
    ax.set_ylim(0,max(list(hk)+list(tv))*1.24)
    ax.grid(axis='y',color=C['grid'],linewidth=0.8); ax.set_axisbelow(True)
    for sp in ['top','right']: ax.spines[sp].set_visible(False)
    if j==0: ax.set_ylabel('归一化日晴空指数 (%)')
    ax2=axes[1,j]; tt=np.arange(96)/4.0
    ax2.plot(tt,d['y'],color='#1F2D3D',lw=1.8,label='实测功率')
    ax2.plot(tt,d['pbase'],color=C['base'],lw=1.5,label='Baseline Ridge')
    ax2.plot(tt,d['psol'],color=C['ours'],lw=1.6,ls='--',label='Proposed')
    ax2.set_xlim(0,23.75); ax2.set_xticks([0,4,8,12,16,20,24]); ax2.set_xlabel('本地时间 (小时)')
    ax2.set_ylabel('功率 (MW)')
    ax2.grid(color=C['grid'],linewidth=0.7); ax2.set_axisbelow(True)
    for sp in ['top','right']: ax2.spines[sp].set_visible(False)
    if j==1: ax2.legend(frameon=False,fontsize=8.5,loc='upper right')
    else: ax2.legend(frameon=False,fontsize=8.5,loc='upper right')
plt.tight_layout(); plt.savefig('report/figures/fig4_failure_success.png'); plt.close()
print('figures done')
