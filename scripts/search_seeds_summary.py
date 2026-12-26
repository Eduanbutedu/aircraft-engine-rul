"""Experiment 41: summary of the repeated searches (FD002, XGBoost and LSTM)."""
import json,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import wilcoxon
S=Path(sys.argv[1]); I=Path(sys.argv[2])
seeds=[42,0,1,2,3]
x=pd.read_parquet(S/'41_search_seeds_xgb.parquet')
dl=pd.read_parquet(I/'10_dl_final_v2.parquet')
l=[dl[(dl.subset=='FD002')&(dl.model=='LSTM')].assign(sampler_seed=42)]
for s in (0,1,2,3):
    p=S/f'41_lstm_sampler{s}.parquet'
    if p.exists(): l.append(pd.read_parquet(p).assign(sampler_seed=s))
l=pd.concat(l); refit=pd.read_parquet(S/'41_lstm_refit42.parquet')
def mat(d):
    p=d.pivot(index='unit',columns='seed',values='y_pred'); t=d.groupby('unit').y_true.first().loc[p.index].to_numpy(); return p.to_numpy(),t
cvx={r['sampler_seed']:r['cv_rmse'] for r in json.load(open(S/'41_best_params_xgb.json'))}
cvl={42:json.load(open(S/'41_lstm_fold_check.json'))['stored_cv']}
best={}
for s in (0,1,2,3):
    t=json.load(open(S/f'41_lstm_trials/sampler{s}.json')); assert len(t)==30,(s,len(t))
    b=min(t.values(),key=lambda r:r['value']); cvl[s]=b['value']; best[s]=b['params']
rm=lambda p,t:np.sqrt(((p-t[:,None])**2).mean(0))
R={};P={}
for nm,d,cv in(('XGBoost',x,cvx),('LSTM',l,cvl)):
    for s in seeds:
        q=d[d.sampler_seed==s]
        if not len(q): continue
        p,t=mat(q); assert p.shape==(259,5) and np.isfinite(p).all(); r=rm(p,t); P[nm,s]=(p,t); R[nm,s]=dict(cv=cv[s],mean=r.mean(),sd=r.std(ddof=1),mae=abs(p-t[:,None]).mean())
print(pd.DataFrame(R).T.round(3)); print(best)
p,t=mat(refit); r=rm(p,t); print('refit42',r.mean().round(3),r.std(ddof=1).round(3)); rf=(r.mean(),r.std(ddof=1))
rng=np.random.default_rng(0); rng.integers(0,100,(10000,100))  # the paper draws FD001 first; same draws as its table
idx=rng.integers(0,259,(10000,259)); rows=[]
for s in seeds:
    if ('LSTM',s) not in P: continue
    (a,ta),(b,tb)=P['XGBoost',s],P['LSTM',s]; assert np.allclose(ta,tb)
    ea=(a-ta[:,None])**2; eb=(b-tb[:,None])**2
    # as in the paper's Table of RMSE differences: squared errors averaged over seeds first; LSTM minus XGBoost
    ea,eb=ea.mean(1),eb.mean(1); bt=np.sqrt(eb[idx].mean(1))-np.sqrt(ea[idx].mean(1)); df=np.sqrt(eb.mean())-np.sqrt(ea.mean())
    da,db=abs(a-ta[:,None]).mean(1),abs(b-tb[:,None]).mean(1)
    rows.append(dict(sampler_seed=s,xgb_cv=cvx[s],xgb=R['XGBoost',s]['mean'],xgb_sd=R['XGBoost',s]['sd'],lstm_cv=cvl[s],lstm=R['LSTM',s]['mean'],lstm_sd=R['LSTM',s]['sd'],diff=df,lo=np.quantile(bt,.025),hi=np.quantile(bt,.975),p=wilcoxon(da,db).pvalue,xgb_better=int((da<db).sum()),median_abs_diff=np.median(da-db)))
T=pd.DataFrame(rows); print(T.round(4).to_string())
X=T.xgb.to_numpy();L=T.lstm.to_numpy(); n=len(T)
summ=dict(xgb_min=X.min(),xgb_max=X.max(),xgb_sd_between=X.std(ddof=1),xgb_sd_within=T.xgb_sd.mean(),lstm_min=L.min(),lstm_max=L.max(),lstm_sd_between=L.std(ddof=1),lstm_sd_within=T.lstm_sd.mean(),pairs_xgb_lower=int((X[:,None]<L[None]).sum()),pairs=n*n,refit42=rf[0],refit42_sd=rf[1])
print(summ); T.to_csv(S/'41_search_seeds_summary.csv',index=False); json.dump({k:float(v) for k,v in summ.items()},open(S/'41_search_seeds_summary.json','w'),indent=1)
