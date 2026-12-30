import pickle,numpy as np,pandas as pd
from exp import data
P,Y,M,C,ref=pickle.load(open('an.pkl','rb'))
X,y,m,sp=data('AP',1);te=sp=='te';today=np.expm1(np.nan_to_num(X[te,-1,0]));yt=Y['AP',1]
E={n:np.mean(r,0) for n,r in P['AP',1].items()}
names=['Persistence','Ridge','LightGBM','LightGBM+anchor','GRU','GRU+anchor','APR','APR+anchor']
on=(today<=60)&(yt>60);calm=today<=60;off=(today>60)&(yt<=60);jump=np.abs(yt-today)>=np.quantile(np.abs(yt-today),.9)
print('onsets',on.sum(),'calm days',calm.sum(),'offsets',off.sum(),'jump thr',np.quantile(np.abs(yt-today),.9),jump.sum())
for n in names:
    p=E[n];fa=((p>60)&calm&(yt<=60)).sum();hit=((p>60)&on).sum()
    print(n,'onsetPOD',round(hit/on.sum(),3),'onsetFAR',round(fa/max(hit+fa,1),3),'jumpRMSE',round(np.sqrt(((p-yt)[jump]**2).mean()),2),'quietRMSE',round(np.sqrt(((p-yt)[~jump]**2).mean()),2),'skill%',round(100*(1-((p-yt)**2).mean()/((E['Persistence']-yt)**2).mean()),1))
t=[]
for name,ix in M['AP',1].groupby('name').indices.items():
    r={n:np.sqrt(((E[n][ix]-yt[ix])**2).mean()) for n in ['Persistence','LightGBM+anchor','APR+anchor']};t.append((name,len(ix),round(yt[ix].mean(),1),*[round(v,2) for v in r.values()]))
for r in t:print(r)
