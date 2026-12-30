import numpy as np,json,time,pickle,os
from exp import *
R=json.load(open('roll.json')) if os.path.exists('roll.json') else {}
X,y,m,sp=data('AP',1);t0=time.time()
for yr in (2022,2023,2024):
    tr=(m.date<f'{yr-1}-01-01').values;va=(m.date.dt.year==yr-1).values;te=(m.date.dt.year==yr).values
    A=X[tr].reshape(-1,NF);mu=np.nan_to_num(np.nanmean(A,0));sd=np.nan_to_num(np.nanstd(A,0),nan=1);sd[sd<1e-6]=1;st=(mu,sd)
    Z,T=inputs('AP',1,st);yt=np.expm1(y[te])
    for a in ['GRU','N-BEATS','PatchTST','APR','Transformer']:
        for anc in (False,True):
            k=f'{yr}|{a}|{int(anc)}'
            if k in R: continue
            if time.time()-t0>255: raise SystemExit(print('partial',len(R)))
            ps=[]
            for s in range(3):
                p,f,_=train(a,anc,CFG[best_cfg(a,anc)],s,Z[tr],T[tr],Z[va],T[va]);ps.append(inv(predict(f,p,Z[te]),st))
            R[k]=float(np.mean([np.sqrt(((q-yt)**2).mean()) for q in ps]));json.dump(R,open('roll.json','w'))
    R[f'{yr}|persist|0']=float(np.sqrt(((np.expm1(X[te,-1,0])-yt)**2).mean()));R[f'{yr}|n']=int(te.sum());R[f'{yr}|shift']=float(yt.mean()-np.expm1(y[va]).mean())
    json.dump(R,open('roll.json','w'))
print('done',json.dumps(R))
