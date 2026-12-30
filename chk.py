import pickle,numpy as np,pandas as pd
P,Y,M=pickle.load(open('P.pkl','rb'))
for s in ['AP','TS','KA']:
    y=Y[s]; k=y<=250
    print(s,'n>250:',int((~k).sum()),{n:round(float(np.sqrt(((P[s][n]-y)[k]**2).mean())),3) for n in ['Persistence','LightGBM+anchor','LSTM+anchor','APR-Net','GRU']})
d=pd.read_parquet('daily.parquet',columns=['State','City','Station ID','Timestamp','PM2.5 (µg/m³)','PM10 (µg/m³)'])
d.columns=['st','city','sid','t','p25','p10']; d['y']=d.t.dt.year; a=d[(d.st=='Andhra Pradesh')&(d.t.dt.month==1)&(d.y>=2022)]
print(a.groupby(['city','y']).p25.mean().unstack().round(0).to_string())
a=d[d.st.isin(['Andhra Pradesh','Telangana','Karnataka'])&(d.y>=2025)]
print('PM2.5>PM10 share',a.dropna().groupby('st').apply(lambda x:(x.p25>x.p10).mean()).round(4).to_dict())
