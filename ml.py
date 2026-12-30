import numpy as np,pickle,warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import lightgbm as lgb
from common import *
R={}
T={s:tab(s) for s in D}
def fit_lgb(Xa,ya,Xv,yv,seed):
    m=lgb.train({'objective':'huber','alpha':0.3,'learning_rate':0.02,'num_leaves':15,'min_data_in_leaf':80,'feature_fraction':0.6,'bagging_fraction':0.8,'bagging_freq':1,'lambda_l2':5,'verbosity':-1,'seed':seed,'num_threads':1},
        lgb.Dataset(Xa,ya),3000,valid_sets=[lgb.Dataset(Xv,yv)],callbacks=[lgb.early_stopping(100,verbose=False)])
    return m
import os
if os.path.exists('ml.pkl'): R=pickle.load(open('ml.pkl','rb'))
for s in D:
    if s in R: continue
    X,Y,m,sp=D[s]; A=T[s]; tr,va,te=[sp==k for k in('tr','va','te')]
    last=X[:,-1,P]; o={}
    o['Persistence']=np.expm1(last[te]); o['7-day mean']=np.expm1(np.nanmean(X[te,-7:,P],1))
    rid=[(a,make_pipeline(SimpleImputer(keep_empty_features=True,add_indicator=True),StandardScaler(),Ridge(a)).fit(A[tr],Y[tr])) for a in(1,10,100,1000)]
    best=min(rid,key=lambda t:((t[1].predict(A[va])-Y[va])**2).mean())[1]; o['Ridge']=np.expm1(best.predict(A[te]))
    rf=make_pipeline(SimpleImputer(keep_empty_features=True),RandomForestRegressor(80,n_jobs=1,min_samples_leaf=8,max_features=0.15,max_samples=min(1.0,8000/tr.sum()),random_state=0)).fit(A[tr],Y[tr]); o['Random forest']=np.expm1(rf.predict(A[te]))
    for name,res in (('LightGBM',False),('LightGBM+anchor',True)):
        base=last if res else 0*last
        mm=fit_lgb(A[tr],(Y-base)[tr],A[va],(Y-base)[va],0); o[name]=np.expm1(mm.predict(A[te])+base[te])
        if s=='AP':
            for q in('TS','KA'):
                mq=D[q][3]=='te'; bq=D[q][0][mq,-1,P] if res else 0
                o['zero_'+q+'_'+name]=np.expm1(mm.predict(T[q][mq])+bq)
            if name=='LightGBM':
                for q in('TS','KA'): 
                    mq=D[q][3]=='te'; o['zero_'+q+'_Persistence']=np.expm1(D[q][0][mq,-1,P]); o['zero_'+q+'_Ridge']=np.expm1(best.predict(T[q][mq]))
    R[s]=o; pickle.dump(R,open('ml.pkl','wb')); print(s,flush=True)
pickle.dump(R,open('ml.pkl','wb'))
