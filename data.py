from prep import *
import pickle
D={s:build(n) for s,n in [('AP','Andhra Pradesh'),('TS','Telangana'),('KA','Karnataka')]}
pickle.dump(D,open('data.pkl','wb'))
for s,(X,Y,m,sp) in D.items():
    print(s,X.shape,pd.Series(sp).value_counts().to_dict(),m.sid.nunique())
    print(m.groupby(['name']).size().to_string())
    print(pd.DataFrame({'y':np.expm1(Y),'yr':m.date.dt.year}).groupby('yr').y.agg(['count','mean','median','max']).round(1))
    print('missing frac',dict(zip(FEATS,np.isnan(X[:,-1]).mean(0).round(2))))
