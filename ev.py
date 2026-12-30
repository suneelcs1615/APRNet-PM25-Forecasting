import numpy as np,pickle,glob,pandas as pd
from common import *
from scipy.stats import norm
R=pickle.load(open('ml.pkl','rb'))
Y={s:np.expm1(D[s][1][D[s][3]=='te']) for s in D}
M={s:D[s][2][D[s][3]=='te'].reset_index(drop=True) for s in D}
def met(y,p):
    e=p-y; h=((p>60)&(y>60)).sum(); mi=((p<=60)&(y>60)).sum(); fa=((p>60)&(y<=60)).sum()
    return dict(RMSE=np.sqrt((e**2).mean()),MAE=np.abs(e).mean(),R2=1-(e**2).sum()/((y-y.mean())**2).sum(),POD=h/max(h+mi,1),CSI=h/max(h+mi+fa,1))
P={}
def load(s,n,key,src=None):
    fs=sorted(glob.glob(f'preds/{src or s}__{n.replace(" ","_").replace(":","")}__*.npz'))
    return [np.load(f)[key] for f in fs]
names=['MLP','DLinear','LSTM','GRU','BiLSTM','CNN-LSTM','Transformer','LSTM+anchor','APR-Net','APR: no variable gate','APR: no dilated CNN','APR: no GRU','APR: no attention','APR: no anchor','APR: no mask','APR: no meteorology']
for setting in ['AP','TS','KA','zero_TS','zero_KA']:
    s=setting[-2:]; zero=setting.startswith('zero'); y=Y[s]; rows={}; P[setting]={}
    cl=R['AP'] if zero else R[s]
    for k,v in cl.items():
        if zero:
            if k.startswith(setting+'_'): rows[k.split('_',2)[2]]=met(y,v); P[setting][k.split('_',2)[2]]=v
        elif not k.startswith('zero'): rows[k]=met(y,v); P[setting][k]=v
    for n in names:
        pr=load(s,n,setting if zero else 'test','AP' if zero else None)
        if not pr: continue
        ms=[met(y,p) for p in pr]
        rows[n]={k:np.mean([m[k] for m in ms]) for k in ms[0]}; rows[n]['sd']=np.std([m['RMSE'] for m in ms]); P[setting][n]=np.mean(pr,0); rows[n]['ensRMSE']=met(y,P[setting][n])['RMSE']
    print('\n##',setting,len(y),'exceed>60:',int((y>60).sum()),'mean',round(y.mean(),1),'sd',round(y.std(),1))
    print(pd.DataFrame(rows).T.round(3).to_string())
def dm(setting,a,b):
    s=setting[-2:]; y=Y[s]; d=pd.Series((P[setting][a]-y)**2-(P[setting][b]-y)**2).groupby(M[s].date).mean().values
    n=len(d); u=d-d.mean(); v=u@u/n
    for l in range(1,8): v+=2*(1-l/8)*(u[l:]@u[:-l])/n
    z=d.mean()/np.sqrt(v/n); return round(float(z),2), float(f'{2*norm.sf(abs(z)):.3g}')
print('\nDM (negative = APR-Net better)')
for st in P:
    for b in ['Persistence','Ridge','LightGBM','LightGBM+anchor','Random forest','LSTM','GRU','LSTM+anchor','APR: no anchor','APR: no meteorology']:
        if b in P[st]: print(st,b,dm(st,'APR-Net',b))
for n in ['APR-Net','GRU','Ridge','LightGBM+anchor','Persistence']:
    e=(P['AP'][n]-Y['AP'])**2
    print(n,'by year',e.groupby if False else pd.Series(e).groupby(M['AP'].date.dt.year).mean().pow(.5).round(2).to_dict())
    print(pd.Series(e).groupby(M['AP'].city).mean().pow(.5).round(2).to_dict())
pickle.dump((P,Y,M),open('P.pkl','wb'))
g=pd.DataFrame({'y':Y['AP'],'s':M['AP'].name,'mo':M['AP'].date.dt.to_period('M').astype(str)})
print(g[g.mo>='2026-01'].groupby('mo').y.mean().round(1).to_dict())
