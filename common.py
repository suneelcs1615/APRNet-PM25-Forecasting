import numpy as np, pickle
from prep import FEATS
D=pickle.load(open('data.pkl','rb'))
P=FEATS.index('pm25')
def stats(s):
    X,Y,m,sp=D[s]; A=X[sp=='tr'].reshape(-1,len(FEATS))
    mu=np.nan_to_num(np.nanmean(A,0)); sd=np.nan_to_num(np.nanstd(A,0),nan=1); sd[sd<1e-6]=1
    return mu,sd
def inputs(s,st):
    X,Y,m,sp=D[s]; mu,sd=st
    mask=np.isfinite(X).astype(np.float32)
    Z=np.nan_to_num((X-mu)/sd).astype(np.float32)
    cyc=np.repeat(m[['sin','cos']].values[:,None,:],14,1).astype(np.float32)
    return np.concatenate([Z,mask,cyc],-1), ((Y-mu[P])/sd[P]).astype(np.float32)
def inv(z,st): return np.expm1(z*st[1][P]+st[0][P])
def tab(s):
    X,Y,m,sp=D[s]; n=len(X)
    f=[X.reshape(n,-1)]
    import warnings; warnings.filterwarnings('ignore')
    for w in(3,7,14): f+=[np.nanmean(X[:,-w:],1),np.nanstd(X[:,-w:],1)]
    f.append(m[['sin','cos']].values)
    return np.hstack(f).astype(np.float32)
