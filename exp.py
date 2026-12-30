import os,sys,time,json,pickle,numpy as np,jax,jax.numpy as jnp,optax
import prep
from prep import FEATS
NF=len(FEATS); F=2*NF+2; P=0
def build_h(state,h):
    fn=f'h{h}_{state[:2]}.pkl'
    if os.path.exists(fn): return pickle.load(open(fn,'rb'))
    import pandas as pd
    X=[];Y=[];meta=[];L=14
    for sid,g in prep.d[prep.d.State==state].groupby('Station ID'):
        s=prep.station(g);v=s[FEATS].values;p=s.pm25.values;idx=s.index
        for t in range(L-1,len(s)-h):
            w=p[t-L+1:t+1]
            if np.isnan(p[t+h]) or np.isnan(p[t]) or np.isfinite(w).sum()<10: continue
            X.append(v[t-L+1:t+1]);Y.append(p[t+h]);doy=idx[t+h].dayofyear*2*np.pi/365.25
            meta.append((sid,g.City.iloc[0],g['Station Name'].iloc[0],idx[t+h],np.sin(doy),np.cos(doy)))
    m=pd.DataFrame(meta,columns=['sid','city','name','date','sin','cos'])
    n=m[m.date<'2024-01-01'].sid.value_counts();keep=m.sid.isin(n[n>=365].index).values
    X=np.array(X,np.float32)[keep];Y=np.array(Y,np.float32)[keep];m=m[keep].reset_index(drop=True)
    r=(X,Y,m,np.where(m.date<'2024-01-01','tr',np.where(m.date<'2025-01-01','va','te')));pickle.dump(r,open(fn,'wb'));return r
NAMES={'AP':'Andhra Pradesh','TS':'Telangana','KA':'Karnataka'}
_c={}
def data(s,h):
    if (s,h) not in _c: _c[s,h]=build_h(NAMES[s],h)
    return _c[s,h]
def stats(s,h):
    X,Y,m,sp=data(s,h);A=X[sp=='tr'].reshape(-1,NF)
    mu=np.nan_to_num(np.nanmean(A,0));sd=np.nan_to_num(np.nanstd(A,0),nan=1);sd[sd<1e-6]=1;return mu,sd
def inputs(s,h,st):
    X,Y,m,sp=data(s,h);mu,sd=st;mask=np.isfinite(X).astype(np.float32)
    cyc=np.repeat(m[['sin','cos']].values[:,None,:],14,1).astype(np.float32)
    return np.concatenate([np.nan_to_num((X-mu)/sd).astype(np.float32),mask,cyc],-1),((Y-mu[P])/sd[P]).astype(np.float32)
def inv(z,st): return np.expm1(z*st[1][P]+st[0][P])

def dense(k,i,o): return {'w':jax.random.normal(k,(i,o))*np.sqrt(1/i),'b':jnp.zeros(o)}
def lin(p,x): return x@p['w']+p['b']
def conv(k,i,o,w=3): return {'w':jax.random.normal(k,(w,i,o))*np.sqrt(2/(w*i)),'b':jnp.zeros(o)}
def cconv(p,x,d=1):
    w=p['w'].shape[0];x=jnp.pad(x,((0,0),((w-1)*d,0),(0,0)))
    return jax.lax.conv_general_dilated(x,p['w'],(1,),'VALID',rhs_dilation=(d,),dimension_numbers=('NWC','WIO','NWC'))+p['b']
def rnn(k,i,h,n):
    a,b=jax.random.split(k);return {'w':jax.random.normal(a,(i,n*h))*np.sqrt(1/i),'u':jax.random.orthogonal(b,n*h)[:h,:],'b':jnp.zeros(n*h)}
def gru(p,x):
    H=p['u'].shape[0];xs=(x@p['w']+p['b']).swapaxes(0,1)
    def step(h,z):
        g=h@p['u'];r=jax.nn.sigmoid(z[:,:H]+g[:,:H]);u=jax.nn.sigmoid(z[:,H:2*H]+g[:,H:2*H])
        c=jnp.tanh(z[:,2*H:]+(r*h)@p['u'][:,2*H:]);h=(1-u)*h+u*c;return h,h
    return jax.lax.scan(step,jnp.zeros((x.shape[0],H)),xs)[1].swapaxes(0,1)
def lstm(p,x):
    H=p['u'].shape[0];xs=(x@p['w']+p['b']).swapaxes(0,1)
    def step(s,z):
        h,c=s;i,f,o,g=jnp.split(z+h@p['u'],4,-1)
        c=jax.nn.sigmoid(f+1)*c+jax.nn.sigmoid(i)*jnp.tanh(g);h=jax.nn.sigmoid(o)*jnp.tanh(c);return (h,c),h
    z=jnp.zeros((x.shape[0],H));return jax.lax.scan(step,(z,z),xs)[1].swapaxes(0,1)

ARCH=['MLP','DLinear','LSTM','GRU','CNN-LSTM','TCN','Transformer','PatchTST','N-BEATS','APR']
def init(a,k,H):
    ks=jax.random.split(k,16)
    if a=='MLP': p={'a':dense(ks[0],14*F,2*H),'o':dense(ks[1],2*H,1)}
    elif a=='DLinear': p={'t':dense(ks[0],14,1),'s':dense(ks[1],14,1),'o':dense(ks[2],F,1)}
    elif a=='LSTM': p={'r':rnn(ks[0],F,H,4),'o':dense(ks[1],H,1)}
    elif a=='GRU': p={'r':rnn(ks[0],F,H,3),'o':dense(ks[1],H,1)}
    elif a=='CNN-LSTM': p={'c':conv(ks[0],F,H),'r':rnn(ks[1],H,H,4),'o':dense(ks[2],H,1)}
    elif a=='TCN': p={'e':dense(ks[0],F,H),'c':[conv(ks[i],H,H) for i in (1,2,3)],'o':dense(ks[4],H,1)}
    elif a in('Transformer','PatchTST'):
        n,i=(14,F) if a=='Transformer' else (6,4*F)     # patches: length 4, stride 2
        p={'e':dense(ks[0],i,H),'pos':0.02*jax.random.normal(ks[1],(n,H)),'q':dense(ks[2],H,H),'k':dense(ks[3],H,H),'v':dense(ks[4],H,H),
           'f1':dense(ks[5],H,2*H),'f2':dense(ks[6],2*H,H),'o':dense(ks[7],H if a=='Transformer' else n*H,1)}
    elif a=='N-BEATS':
        p={'b':[{'a':dense(ks[3*i],14*F,H),'h':dense(ks[3*i+1],H,H),'back':dense(ks[3*i+2],H,14*F),'fore':dense(ks[12+i],H,1)} for i in range(3)]}
        for b in p['b']: b['back']['w']=b['back']['w']*0.1
    else:
        p={'g1':dense(ks[0],F,16),'g2':dense(ks[1],16,F),'e':dense(ks[2],F,H),'c':[conv(ks[i],H,H) for i in (3,4,5)],
           'r':rnn(ks[6],H,H,3),'att':dense(ks[7],H,16),'v':dense(ks[8],16,1),'h':dense(ks[9],2*H,H),'o':dense(ks[10],H,1)}
        p['o']['w']=p['o']['w']*0.1
    return p
def drop(x,k,r): return x if k is None else x*jax.random.bernoulli(k,1-r,x.shape)/(1-r)
def backbone(a,p,x,k,r):
    B=len(x)
    if a=='MLP': return lin(p['o'],drop(jax.nn.gelu(lin(p['a'],x.reshape(B,-1))),k,r))[:,0]
    if a=='DLinear':
        xt=x.swapaxes(1,2);pad=jnp.pad(xt,((0,0),(0,0),(6,0)),mode='edge');tr=sum(pad[:,:,i:i+14] for i in range(7))/7
        return lin(p['o'],(lin(p['t'],tr)+lin(p['s'],xt-tr))[:,:,0])[:,0]
    if a=='LSTM': return lin(p['o'],drop(lstm(p['r'],x)[:,-1],k,r))[:,0]
    if a=='GRU': return lin(p['o'],drop(gru(p['r'],x)[:,-1],k,r))[:,0]
    if a=='CNN-LSTM': return lin(p['o'],drop(lstm(p['r'],jax.nn.relu(cconv(p['c'],x)))[:,-1],k,r))[:,0]
    if a=='TCN':
        h=lin(p['e'],x)
        for c,d in zip(p['c'],(1,2,4)): h=h+drop(jax.nn.gelu(cconv(c,h,d)),None if k is None else jax.random.fold_in(k,d),r)
        return lin(p['o'],h[:,-1])[:,0]
    if a in('Transformer','PatchTST'):
        if a=='PatchTST': x=jnp.stack([x[:,i:i+4].reshape(B,-1) for i in range(0,12,2)],1)
        h=lin(p['e'],x)+p['pos'];n=h.shape[1];H=h.shape[2]
        q,kk,v=[lin(p[z],h).reshape(B,n,4,H//4) for z in 'qkv']
        w=jax.nn.softmax(jnp.einsum('bthd,bshd->bhts',q,kk)/np.sqrt(H//4))
        h=h+jnp.einsum('bhts,bshd->bthd',w,v).reshape(h.shape);h=h+lin(p['f2'],jax.nn.gelu(lin(p['f1'],h)))
        return lin(p['o'],drop(h.mean(1) if a=='Transformer' else h.reshape(B,-1),k,r))[:,0]
    if a=='N-BEATS':
        res=x.reshape(B,-1);y=0
        for i,b in enumerate(p['b']):
            h=jax.nn.relu(lin(b['a'],res));h=drop(jax.nn.relu(lin(b['h'],h)),None if k is None else jax.random.fold_in(k,i),r)
            res=res-lin(b['back'],h);y=y+lin(b['fore'],h)[:,0]
        return y
    xi=x*(2*jax.nn.sigmoid(lin(p['g2'],jax.nn.gelu(lin(p['g1'],x)))));h=lin(p['e'],xi)
    for c,d in zip(p['c'],(1,2,4)): h=h+jax.nn.gelu(cconv(c,h,d))*0.5
    h=gru(p['r'],h);w=jax.nn.softmax(lin(p['v'],jnp.tanh(lin(p['att'],h))),axis=1)
    return lin(p['o'],drop(jax.nn.gelu(lin(p['h'],jnp.concatenate([h[:,-1],(w*h).sum(1)],-1))),k,r))[:,0]
def anchors(x):
    v=x[:,:,0];m=x[:,:,NF];mean=lambda w:(v[:,-w:]*m[:,-w:]).sum(1)/jnp.maximum(m[:,-w:].sum(1),1)
    return jnp.stack([v[:,-1],mean(7),mean(14)],1)
def apply(a,anc,p,x,k=None,r=0.15):
    y=backbone(a,p['net'],x,k,r)
    if anc: y=y+(jax.nn.softmax(lin(p['an'],jnp.concatenate([x[:,:,0],x[:,:,NF]],1)))*anchors(x)).sum(1)
    return y
def predict(f,p,x): return np.concatenate([np.asarray(f(p,x[i:i+1024])) for i in range(0,len(x),1024)])
def train(a,anc,cfg,seed,Xtr,Ytr,Xva,Yva):
    H,lr,r,wd=cfg;key=jax.random.PRNGKey(seed);k1,k2=jax.random.split(key)
    p={'net':init(a,k1,H),'an':dense(k2,28,3)};rng=np.random.default_rng(seed)
    opt=optax.adamw(lr,weight_decay=wd);s=opt.init(p)
    @jax.jit
    def step(p,s,x,y,k):
        g=jax.grad(lambda p:optax.huber_loss(apply(a,anc,p,x,k,r),y,delta=1.0).mean())(p)
        u,s=opt.update(g,s,p);return optax.apply_updates(p,u),s
    f=jax.jit(lambda p,x:apply(a,anc,p,x))
    best=1e9;bp=p;wait=0
    for ep in range(50):
        perm=rng.permutation(len(Xtr))
        for i in range(0,len(perm)-127,128):
            j=perm[i:i+128];key,k=jax.random.split(key);p,s=step(p,s,Xtr[j],Ytr[j],k)
        v=float(((predict(f,p,Xva)-Yva)**2).mean())
        if v<best-1e-5: best,bp,wait=v,p,0
        else: wait+=1
        if wait>=7: break
    return bp,f,best
# 8 random configurations: the same set for every architecture
rs=np.random.default_rng(7)
CFG=[(32,3e-3,0.15,1e-2)]+[(int(rs.choice([16,32,64])),float(rs.choice([1e-3,3e-3,6e-3])),float(rs.choice([0.0,0.15,0.3])),float(rs.choice([1e-3,1e-2,5e-2]))) for _ in range(7)]
os.makedirs('e2',exist_ok=True)
def best_cfg(a,anc):
    v=[json.load(open(f'e2/tune_{a}_{int(anc)}_{i}.json')) for i in range(len(CFG))];return int(np.argmin(v))
def run(t0,budget):
    for a in ARCH:
        for anc in (False,True):
            for i,c in enumerate(CFG):
                fn=f'e2/tune_{a}_{int(anc)}_{i}.json'
                if os.path.exists(fn): continue
                if time.time()-t0>budget: return 'tuning'
                st=stats('AP',1);X,Y=inputs('AP',1,st);sp=data('AP',1)[3]
                _,_,v=train(a,anc,c,0,X[sp=='tr'],Y[sp=='tr'],X[sp=='va'],Y[sp=='va']);json.dump(v,open(fn,'w'))
    jobs=[('AP',1,a,anc,s) for s in range(5) for a in ARCH for anc in(False,True)]
    jobs+=[('AP',h,a,anc,s) for h in(3,7) for s in range(5) for a in ['DLinear','GRU','PatchTST','N-BEATS','TCN','APR'] for anc in(False,True)]
    jobs+=[(q,1,a,True,s) for q in('TS','KA') for s in range(3) for a in ['GRU','APR','N-BEATS','PatchTST']]
    for q,h,a,anc,seed in jobs:
        fn=f'e2/{q}_h{h}_{a}_{int(anc)}_{seed}.npz'
        if os.path.exists(fn): continue
        if time.time()-t0>budget: return 'final'
        st=stats(q,h);X,Y=inputs(q,h,st);sp=data(q,h)[3]
        p,f,v=train(a,anc,CFG[best_cfg(a,anc)],seed,X[sp=='tr'],Y[sp=='tr'],X[sp=='va'],Y[sp=='va'])
        out={'test':inv(predict(f,p,X[sp=='te']),st),'val':inv(predict(f,p,X[sp=='va']),st)}
        if q=='AP':
            for o in('TS','KA'):
                Xo,_=inputs(o,h,st);out['zero_'+o]=inv(predict(f,p,Xo[data(o,h)[3]=='te']),st)
        np.savez(fn,**out)
    return 'done'
if __name__=='__main__':
    print(run(time.time(),int(sys.argv[1])),len(os.listdir('e2')))
