import pandas as pd, numpy as np
d=pd.read_parquet('daily.parquet'); d['date']=pd.to_datetime(d['Timestamp']).dt.tz_localize(None).dt.normalize()
C={'PM2.5 (µg/m³)':('pm25',0,1000,1),'PM10 (µg/m³)':('pm10',0,2000,1),'NO2 (µg/m³)':('no2',0,500,1),'NOx (ppb)':('nox',0,500,1),'NH3 (µg/m³)':('nh3',0,500,1),'SO2 (µg/m³)':('so2',0,500,1),'CO (mg/m³)':('co',0,30,1),'Ozone (µg/m³)':('o3',0,500,1),
'AT (°C)':('at',5,50,0),'RH (%)':('rh',1,100,0),'WS (m/s)':('ws',0,30,1),'WD (deg)':('wd',0,360,0),'SR (W/mt2)':('sr',0,1200,0),'BP (mmHg)':('bp',600,800,0),'RF (mm)':('rf',0,500,1)}
LOG=['pm25','pm10','no2','nox','nh3','so2','co','o3','ws','rf']
FEATS=['pm25','pm10','no2','nox','nh3','so2','co','o3','at','rh','ws','wds','wdc','sr','bp','rf']
L=14; START='2017-01-01'
def station(g):
    g=g.drop_duplicates('date').set_index('date').sort_index()
    g=g.reindex(pd.date_range(START,'2026-12-16'))
    out=pd.DataFrame(index=g.index)
    for col,(n,lo,hi,_) in C.items():
        x=g[col].astype(float); x=x.where((x>=lo)&(x<=hi))
        if n=='pm25': x=x.where(x>0)
        if n not in('rf','wd'):   # stuck sensor: >=4 identical daily values
            run=(x!=x.shift()).cumsum(); x=x.where(x.groupby(run).transform('size')<4)
        out[n]=x
    out['wds']=np.sin(np.deg2rad(out.wd)); out['wdc']=np.cos(np.deg2rad(out.wd))
    for n in LOG: out[n]=np.log1p(out[n])
    return out
def build(state):
    X=[];M=[];Y=[];meta=[]
    for sid,g in d[d.State==state].groupby('Station ID'):
        s=station(g); v=s[FEATS].values; p=s.pm25.values; idx=s.index
        for t in range(L-1,len(s)-1):
            w=p[t-L+1:t+1]
            if np.isnan(p[t+1]) or np.isnan(p[t]) or np.isfinite(w).sum()<10: continue
            X.append(v[t-L+1:t+1]); Y.append(p[t+1])
            doy=idx[t+1].dayofyear*2*np.pi/365.25
            meta.append((sid,g.City.iloc[0],g['Station Name'].iloc[0],idx[t+1],np.sin(doy),np.cos(doy)))
    m=pd.DataFrame(meta,columns=['sid','city','name','date','sin','cos'])
    n=m[m.date<'2024-01-01'].sid.value_counts(); keep=m.sid.isin(n[n>=365].index).values
    X=np.array(X,dtype=np.float32)[keep]; Y=np.array(Y,dtype=np.float32)[keep]; m=m[keep].reset_index(drop=True)
    split=np.where(m.date<'2024-01-01','tr',np.where(m.date<'2025-01-01','va','te'))
    return X,Y,m,split
