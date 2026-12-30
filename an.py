import numpy as np,pickle,glob,pandas as pd,json,warnings; warnings.filterwarnings('ignore')
from scipy.stats import t as tdist,wilcoxon,friedmanchisquare,rankdata
from exp import data,ARCH,CFG,best_cfg
G=pickle.load(open('gb.pkl','rb'))
def runs(q,h,a,anc,key='test'):
    return [np.load(f)[key] for f in sorted(glob.glob(f'e2/{q}_h{h}_{a}_{int(anc)}_[0-9].npz'))]
Y={};M={}
for q,h in [('AP',1),('AP',3),('AP',7),('TS',1),('KA',1)]:
    X,y,m,sp=data(q,h);Y[q,h]=np.expm1(y[sp=='te']);M[q,h]=m[sp=='te'].reset_index(drop=True)
rmse=lambda y,p:float(np.sqrt(((p-y)**2).mean()))
def met(y,p):
    h=((p>60)&(y>60)).sum();mi=((p<=60)&(y>60)).sum();fa=((p>60)&(y<=60)).sum()
    return dict(RMSE=rmse(y,p),MAE=float(np.abs(p-y).mean()),R2=float(1-((p-y)**2).sum()/((y-y.mean())**2).sum()),POD=h/max(h+mi,1),FAR=fa/max(h+fa,1),CSI=h/max(h+mi+fa,1))
def models(q,h):
    o={}
    for k,v in G[q,h].items():
        if k.startswith(('val_','zero_','shap')):continue
        o[k]=v
    for a in ARCH:
        for anc in(False,True):
            r=runs(q,h,a,anc)
            if r:o[a+('+anchor' if anc else '')]=r
    return o
P={k:models(*k) for k in Y}
def boot(q,h,p,B=2000,blk=7):
    y=Y[q,h];d=M[q,h].date;g=pd.DataFrame({'d':d,'e':(p-y)**2}).groupby('d').e.agg(['sum','count']).sort_index().values
    n=len(g);rng=np.random.default_rng(0);st=rng.integers(0,n-blk,(B,n//blk+1));idx=(st[:,:,None]+np.arange(blk)).reshape(B,-1)[:,:n]
    s=g[idx].sum(1);return np.percentile(np.sqrt(s[:,0]/s[:,1]),[2.5,97.5])
def dm(q,h,pa,pb):
    y=Y[q,h];d=pd.Series((pa-y)**2-(pb-y)**2).groupby(M[q,h].date.values).mean().values;n=len(d);u=d-d.mean();v=u@u/n
    L=max(7,h)
    for l in range(1,L+1):v+=2*(1-l/(L+1))*(u[l:]@u[:-l])/n
    z=d.mean()/np.sqrt(v/n)*np.sqrt((n+1-2*h+h*(h-1)/n)/n);return float(z),float(2*tdist.sf(abs(z),n-1))
def holm(ps):
    o=np.argsort(ps);adj=np.empty(len(ps));run=0
    for r,i in enumerate(o):run=max(run,min(1,(len(ps)-r)*ps[i]));adj[i]=run
    return adj
for k in P:
    rows={}
    for n,r in P[k].items():
        ms=[met(Y[k],p) for p in r];e=np.mean(r,0)
        rows[n]=dict(mean=np.mean([x['RMSE'] for x in ms]),sd=np.std([x['RMSE'] for x in ms]),**met(Y[k],e))
        if k==('AP',1):rows[n]['lo'],rows[n]['hi']=boot(*k,e)
    print('\n##',k,len(Y[k]));print(pd.DataFrame(rows).T.round(3).to_string())
# validation choice of reference model
def valr(a,anc):
    X,y,m,sp=data('AP',1);yv=np.expm1(y[sp=='va']);return rmse(yv,np.mean(runs('AP',1,a,anc,'val'),0))
V={a+('+anchor' if c else ''):valr(a,c) for a in ARCH for c in(False,True)}
X,y,m,sp=data('AP',1);yv=np.expm1(y[sp=='va'])
for n in ['LightGBM','LightGBM+anchor']:V[n]=rmse(yv,np.mean(G['AP',1]['val_'+n],0))
ref=min(V,key=V.get);print('\nVAL',{k:round(v,3) for k,v in sorted(V.items(),key=lambda t:t[1])},'ref',ref)
E={n:np.mean(r,0) for n,r in P['AP',1].items()}
others=[n for n in E if n!=ref];res=[dm('AP',1,E[ref],E[n]) for n in others]
for n,(z,p),a in zip(others,res,holm([r[1] for r in res])):print('DM',ref,'vs',n,round(z,2),f'{p:.2g}',f'holm {a:.2g}')
# anchor effect pairs
pairs=ARCH+['LightGBM']
for k in [('AP',1),('AP',3),('AP',7)]:
    ps=[a for a in pairs if a in P[k] and a+'+anchor' in P[k]]
    diff=[np.mean([rmse(Y[k],p) for p in P[k][a+'+anchor']])-np.mean([rmse(Y[k],p) for p in P[k][a]]) for a in ps]
    tests=[dm(*k,np.mean(P[k][a+'+anchor'],0),np.mean(P[k][a],0)) for a in ps];adj=holm([t[1] for t in tests])
    print('\nANCHOR',k,'wilcoxon p',wilcoxon(diff).pvalue,'mean diff',np.mean(diff))
    for a,d,t,q_ in zip(ps,diff,tests,adj):print(a,round(d,3),round(t[0],2),f'holm {q_:.2g}')
# Friedman over stations, AP-trained models
fm=['Persistence','Ridge','LightGBM','LightGBM+anchor','GRU','GRU+anchor','N-BEATS','N-BEATS+anchor','PatchTST','PatchTST+anchor','APR','APR+anchor']
tab=[]
for q in ['AP','TS','KA']:
    mq=M[q,1];yq=Y[q,1]
    preds={}
    for n in fm:
        if q=='AP':preds[n]=E[n]
        elif n in('Persistence',):preds[n]=P[q,1][n][0]
        elif n=='Ridge':preds[n]=None
        elif n.startswith('LightGBM'):preds[n]=np.mean(G['AP',1]['zero_'+q+'_'+n],0)
        else:
            a=n.replace('+anchor','');preds[n]=np.mean(runs('AP',1,a,'+anchor' in n,'zero_'+q),0)
    tab.append((q,mq,yq,preds))
fm.remove('Ridge')
R=[]
for q,mq,yq,pr in tab:
    for sid,ix in mq.groupby('sid').indices.items():
        if len(ix)>=60:R.append([rmse(yq[ix],pr[n][ix]) for n in fm])
    if q!='AP':
        print('\nZERO',q);print(pd.DataFrame({n:met(yq,pr[n]) for n in fm}).T.round(3).to_string())
        for n in fm:
            if n!='APR+anchor':print(' DM APR+anchor vs',n,[round(x,4) for x in dm(q,1,pr['APR+anchor'],pr[n])])
R=np.array(R);rk=np.array([rankdata(r) for r in R]).mean(0);print('\nFRIEDMAN',len(R),friedmanchisquare(*R.T),dict(zip(fm,rk.round(2))))
pickle.dump((fm,rk,len(R)),open('fr.pkl','wb'))
# conformal intervals
C={}
for h in(1,3,7):
    X,y,m,sp=data('AP',h);yv=y[sp=='va']
    for n in ['APR+anchor','LightGBM+anchor']:
        vp=np.mean(G['AP',h]['val_'+n],0) if n.startswith('Light') else np.mean(runs('AP',h,'APR',True,'val'),0)
        tp=np.mean(P['AP',h][n],0)
        r=np.sort(np.abs(np.log1p(np.expm1(yv))-np.log1p(vp)));qh=r[int(np.ceil(.9*(len(r)+1)))-1]
        lo=np.expm1(np.log1p(tp)-qh);hi=np.expm1(np.log1p(tp)+qh);yt=Y['AP',h];cov=(yt>=lo)&(yt<=hi)
        C[h,n]=(lo,hi);print('PI',h,n,'cov',round(cov.mean(),3),'width',round((hi-lo).mean(),1),'cov>60',round(cov[yt>60].mean(),3))
season=M['AP',1].date.dt.month.map(lambda k:'Winter (Dec-Feb)' if k in(12,1,2) else 'Pre-monsoon (Mar-May)' if k<6 else 'Monsoon (Jun-Sep)' if k<10 else 'Post-monsoon (Oct-Nov)')
for n in ['Persistence','LightGBM+anchor','APR+anchor','GRU']:
    print(n,{s:round(rmse(Y['AP',1][season==s],E[n][season==s]),2) for s in season.unique()})
print(season.value_counts().to_dict())
print('CFG',{a+str(int(c)):CFG[best_cfg(a,c)] for a in ARCH for c in(False,True)})
pickle.dump((P,Y,M,C,ref),open('an.pkl','wb'))
