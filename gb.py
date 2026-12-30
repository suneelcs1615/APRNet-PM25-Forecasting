import os,json,time,pickle,numpy as np,warnings,sys; warnings.filterwarnings('ignore')
import lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from exp import data
def tab(X,m):
    f=[X.reshape(len(X),-1)]
    for w in(3,7,14): f+=[np.nanmean(X[:,-w:],1),np.nanstd(X[:,-w:],1)]
    f.append(m[['sin','cos']].values);return np.hstack(f).astype(np.float32)
rs=np.random.default_rng(11)
CFG=[dict(num_leaves=int(rs.choice([7,15,31])),learning_rate=float(rs.choice([.01,.02,.05])),min_data_in_leaf=int(rs.choice([40,80,160])),feature_fraction=float(rs.choice([.4,.6,.9])),lambda_l2=float(rs.choice([1,5,20]))) for _ in range(8)]
def anc(X): return np.where(np.isnan(X[:,-1,0]),0,X[:,-1,0])
def fit(A,t,tr,va,c,seed,key):
    fn=f'gbm/{key}_{CFG.index(c)}_{seed}.txt'
    if os.path.exists(fn): return lgb.Booster(model_file=fn)
    if time.time()-T0>LIM: sys.exit(0)
    mm=lgb.train(dict(objective='huber',alpha=.3,bagging_fraction=.8,bagging_freq=1,verbosity=-1,seed=seed,num_threads=1,**c),lgb.Dataset(A[tr],t[tr]),1500,valid_sets=[lgb.Dataset(A[va],t[va])],callbacks=[lgb.early_stopping(60,verbose=False)])
    mm.save_model(fn,num_iteration=mm.best_iteration);return mm
R=pickle.load(open('gb.pkl','rb')) if os.path.exists('gb.pkl') else {}
t0=time.time();T0=t0;LIM=int(sys.argv[1])
for q,h in [('AP',1),('AP',3),('AP',7),('TS',1),('KA',1)]:
    if (q,h) in R: continue
    X,Y,m,sp=data(q,h);A=tab(X,m);tr,va,te=[sp==k for k in('tr','va','te')];o={}
    for a in(0,1):
        base=anc(X) if a else 0*anc(X);t=Y-base
        sc=[((fit(A,t,tr,va,c,0,f'{q}{h}{a}').predict(A[va])-t[va])**2).mean() for c in CFG];c=CFG[int(np.argmin(sc))]
        ms=[fit(A,t,tr,va,c,s,f'{q}{h}{a}') for s in range(5 if q!='KA' else 3)];name='LightGBM+anchor' if a else 'LightGBM'
        o[name]=[np.expm1(mm.predict(A[te])+base[te]) for mm in ms];o['val_'+name]=[np.expm1(mm.predict(A[va])+base[va]) for mm in ms]
        if (q,h)==('AP',1):
            for z in('TS','KA'):
                Xz,_,mz,sz=data(z,1);Az=tab(Xz,mz)[sz=='te'];bz=anc(Xz)[sz=='te'] if a else 0
                o['zero_'+z+'_'+name]=[np.expm1(mm.predict(Az)+bz) for mm in ms]
            if a:
                contrib=ms[0].predict(A[te],pred_contrib=True)[:,:-1]
                o['shap']=np.abs(contrib).mean(0)
    rid=[make_pipeline(SimpleImputer(keep_empty_features=True,add_indicator=True),StandardScaler(),Ridge(al)).fit(A[tr],Y[tr]) for al in(1,10,100,1000)]
    best=min(rid,key=lambda r:((r.predict(A[va])-Y[va])**2).mean());o['Ridge']=[np.expm1(best.predict(A[te]))]
    o['Persistence']=[np.expm1(anc(X)[te])]
    clim={}
    mo=m.date.dt.month.values
    for sid in m.sid.unique():
        for k in range(1,13):
            s=tr&(m.sid.values==sid)&(mo==k);s2=tr&(mo==k)
            clim[sid,k]=Y[s].mean() if s.sum()>10 else Y[s2].mean()
    o['Climatology']=[np.expm1(np.array([clim[s,k] for s,k in zip(m.sid.values[te],mo[te])]))]
    R[q,h]=o;pickle.dump(R,open('gb.pkl','wb'));print(q,h,round(time.time()-t0),flush=True)
