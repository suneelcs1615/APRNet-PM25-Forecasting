import sys,time,os,numpy as np,jax,jax.numpy as jnp,optax
from functools import partial
from common import *
F=34; H=32; NF=len(FEATS)
def dense(k,i,o): return {'w':jax.random.normal(k,(i,o))*np.sqrt(1/i),'b':jnp.zeros(o)}
def lin(p,x): return x@p['w']+p['b']
def conv(k,i,o,w=3): return {'w':jax.random.normal(k,(w,i,o))*np.sqrt(2/(w*i)),'b':jnp.zeros(o)}
def cconv(p,x,d=1):
    w=p['w'].shape[0]; x=jnp.pad(x,((0,0),((w-1)*d,0),(0,0)))
    return jax.lax.conv_general_dilated(x,p['w'],(1,),'VALID',rhs_dilation=(d,),dimension_numbers=('NWC','WIO','NWC'))+p['b']
def rnn_init(k,i,h,n):
    a,b=jax.random.split(k); p={'w':jax.random.normal(a,(i,n*h))*np.sqrt(1/i),'u':jax.random.orthogonal(b,n*h)[:h,:]*1.0,'b':jnp.zeros(n*h)}
    return p
def gru(p,x,h_=H):
    xs=(x@p['w']+p['b']).swapaxes(0,1)
    def step(h,z):
        g=h@p['u']; r=jax.nn.sigmoid(z[:,:h_]+g[:,:h_]); u=jax.nn.sigmoid(z[:,h_:2*h_]+g[:,h_:2*h_])
        c=jnp.tanh(z[:,2*h_:]+(r*h)@p['u'][:,2*h_:]); h=(1-u)*h+u*c; return h,h
    h,hs=jax.lax.scan(step,jnp.zeros((x.shape[0],h_)),xs); return hs.swapaxes(0,1)
def lstm(p,x,h_=H):
    xs=(x@p['w']+p['b']).swapaxes(0,1)
    def step(c_,z):
        h,c=c_; a=z+h@p['u']; i,f,o,g=jnp.split(a,4,-1)
        c=jax.nn.sigmoid(f+1)*c+jax.nn.sigmoid(i)*jnp.tanh(g); h=jax.nn.sigmoid(o)*jnp.tanh(c); return (h,c),h
    z=jnp.zeros((x.shape[0],h_)); _,hs=jax.lax.scan(step,(z,z),xs); return hs.swapaxes(0,1)
def drop(x,k,r=0.15): return x if k is None else x*jax.random.bernoulli(k,1-r,x.shape)/(1-r)
def anchors(x):
    v=x[:,:,0]; m=x[:,:,NF]   # standardized PM2.5 and its mask
    mean=lambda w:(v[:,-w:]*m[:,-w:]).sum(1)/jnp.maximum(m[:,-w:].sum(1),1)
    return jnp.stack([v[:,-1],mean(7),mean(14)],1)

def init(name,k):
    ks=jax.random.split(k,16); p={}
    if name=='MLP': p={'a':dense(ks[0],14*F,64),'o':dense(ks[1],64,1)}
    elif name=='DLinear': p={'t':dense(ks[0],14,1),'s':dense(ks[1],14,1),'o':dense(ks[2],F,1)}
    elif name in('LSTM','LSTM+anchor'): p={'r':rnn_init(ks[0],F,H,4),'o':dense(ks[1],H,1),'an':dense(ks[2],H,3)}
    elif name=='GRU': p={'r':rnn_init(ks[0],F,H,3),'o':dense(ks[1],H,1)}
    elif name=='BiLSTM': p={'r':rnn_init(ks[0],F,H,4),'r2':rnn_init(ks[3],F,H,4),'o':dense(ks[1],2*H,1)}
    elif name=='CNN-LSTM': p={'c':conv(ks[0],F,H),'r':rnn_init(ks[1],H,H,4),'o':dense(ks[2],H,1)}
    elif name=='Transformer':
        p={'e':dense(ks[0],F,H),'pos':0.02*jax.random.normal(ks[1],(14,H)),'q':dense(ks[2],H,H),'k':dense(ks[3],H,H),'v':dense(ks[4],H,H),
           'f1':dense(ks[5],H,64),'f2':dense(ks[6],64,H),'o':dense(ks[7],H,1)}
    else:  # APR family
        p={'g1':dense(ks[0],F,16),'g2':dense(ks[1],16,F),'e':dense(ks[2],F,H),'c1':conv(ks[3],H,H),'c2':conv(ks[4],H,H),'c3':conv(ks[5],H,H),
           'r':rnn_init(ks[6],H,H,3),'att':dense(ks[7],H,16),'v':dense(ks[8],16,1),'h':dense(ks[9],2*H,H),'o':dense(ks[10],H,1),'an':dense(ks[11],H,3)}
        p['o']={'w':p['o']['w']*0.1,'b':p['o']['b']}
    return p

def apply(name,p,x,k=None):
    if name=='NoMask' or name=='APR: no mask': pass
    if name=='MLP': return lin(p['o'],drop(jax.nn.gelu(lin(p['a'],x.reshape(len(x),-1))),k))[:,0]
    if name=='DLinear':
        xt=x.swapaxes(1,2); pad=jnp.pad(xt,((0,0),(0,0),(6,0)),mode='edge')
        tr=sum(pad[:,:,i:i+14] for i in range(7))/7
        return lin(p['o'],(lin(p['t'],tr)+lin(p['s'],xt-tr))[:,:,0])[:,0]
    if name in('LSTM','LSTM+anchor'):
        h=drop(lstm(p['r'],x)[:,-1],k); y=lin(p['o'],h)[:,0]
        if name=='LSTM': return y
        return (jax.nn.softmax(lin(p['an'],h))*anchors(x)).sum(1)+y
    if name=='GRU': return lin(p['o'],drop(gru(p['r'],x)[:,-1],k))[:,0]
    if name=='BiLSTM': return lin(p['o'],drop(jnp.concatenate([lstm(p['r'],x)[:,-1],lstm(p['r2'],x[:,::-1])[:,-1]],-1),k))[:,0]
    if name=='CNN-LSTM': return lin(p['o'],drop(lstm(p['r'],jax.nn.relu(cconv(p['c'],x)))[:,-1],k))[:,0]
    if name=='Transformer':
        h=lin(p['e'],x)+p['pos']
        q,kk,v=[lin(p[n],h).reshape(len(x),14,4,8) for n in 'qkv']
        a=jax.nn.softmax(jnp.einsum('bthd,bshd->bhts',q,kk)/np.sqrt(8))
        h=h+jnp.einsum('bhts,bshd->bthd',a,v).reshape(h.shape)
        h=h+lin(p['f2'],jax.nn.gelu(lin(p['f1'],h)))
        return lin(p['o'],drop(h.mean(1),k))[:,0]
    # APR family
    xin=x
    if name=='APR: no mask': xin=x.at[:,:,NF:2*NF].set(0)
    if name=='APR: no meteorology':
        xin=x.at[:,:,8:16].set(0).at[:,:,NF+8:NF+16].set(0)
    if name!='APR: no variable gate': xin=xin*(2*jax.nn.sigmoid(lin(p['g2'],jax.nn.gelu(lin(p['g1'],xin)))))
    h=lin(p['e'],xin)
    if name!='APR: no dilated CNN':
        for c,d in (('c1',1),('c2',2),('c3',4)): h=h+jax.nn.gelu(cconv(p[c],h,d))*0.5
    if name!='APR: no GRU': h=gru(p['r'],h)
    last=h[:,-1]
    if name!='APR: no attention':
        a=jax.nn.softmax(lin(p['v'],jnp.tanh(lin(p['att'],h))),axis=1); ctx=(a*h).sum(1)
    else: ctx=h.mean(1)
    z=drop(jax.nn.gelu(lin(p['h'],jnp.concatenate([last,ctx],-1))),k); y=lin(p['o'],z)[:,0]
    if name=='APR: no anchor': return y
    return (jax.nn.softmax(lin(p['an'],z))*anchors(x)).sum(1)+y

def predict(name,p,x,f):
    return np.concatenate([np.asarray(f(p,x[i:i+1024])) for i in range(0,len(x),1024)])
def train(name,seed,Xtr,Ytr,Xva,Yva):
    key=jax.random.PRNGKey(seed); p=init(name,key); rng=np.random.default_rng(seed)
    opt=optax.adamw(3e-3,weight_decay=1e-2); st=opt.init(p)
    @jax.jit
    def step(p,st,x,y,k):
        g=jax.grad(lambda p:optax.huber_loss(apply(name,p,x,k),y,delta=1.0).mean())(p)
        u,st=opt.update(g,st,p); return optax.apply_updates(p,u),st
    f=jax.jit(lambda p,x:apply(name,p,x))
    best=1e9;bp=p;wait=0
    for ep in range(50):
        perm=rng.permutation(len(Xtr))
        for i in range(0,len(perm)-127,128):
            j=perm[i:i+128]; key,k=jax.random.split(key); p,st=step(p,st,Xtr[j],Ytr[j],k)
        v=float(((predict(name,p,Xva,f)-Yva)**2).mean())
        if v<best-1e-5: best,bp,wait=v,p,0
        else: wait+=1
        if wait>=7: break
    return bp,f,ep+1,best

BASE=['MLP','DLinear','LSTM','GRU','BiLSTM','CNN-LSTM','Transformer','LSTM+anchor','APR-Net']
ABL=['APR: no variable gate','APR: no dilated CNN','APR: no GRU','APR: no attention','APR: no anchor','APR: no mask','APR: no meteorology']
os.makedirs('preds',exist_ok=True)
jobs=[('AP',n,s) for s in range(5) for n in BASE+ABL]+[(st,n,s) for st in('TS','KA') for s in range(3) for n in ['LSTM','GRU','CNN-LSTM','LSTM+anchor','APR-Net']]
t0=time.time()
for st_,name,seed in jobs:
    fn=f'preds/{st_}__{name.replace(" ","_").replace(":","")}__{seed}.npz'
    if os.path.exists(fn): continue
    if time.time()-t0>215: break
    st=stats(st_); X,Y=inputs(st_,st); sp=D[st_][3]
    p,f,ep,v=train(name,seed,X[sp=='tr'],Y[sp=='tr'],X[sp=='va'],Y[sp=='va'])
    out={'test':inv(predict(name,p,X[sp=='te'],f),st),'val':inv(predict(name,p,X[sp=='va'],f),st)}
    if st_=='AP':
        for o in('TS','KA'):
            Xo,_=inputs(o,st); out['zero_'+o]=inv(predict(name,p,Xo[D[o][3]=='te'],f),st)
    np.savez(fn,**out); print(fn,ep,round(v,3),round(time.time()-t0),flush=True)
print('done',len(os.listdir('preds')),'of',len(jobs))
