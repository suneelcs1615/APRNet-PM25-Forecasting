import numpy as np,pickle,json,pandas as pd,matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Polygon
from prep import FEATS
from exp import data
P,Y,M,C,ref=pickle.load(open('an.pkl','rb'));G=pickle.load(open('gb.pkl','rb'));fm,rk,N=pickle.load(open('fr.pkl','rb'));R=json.load(open('roll.json'))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':170,'savefig.bbox':'tight','savefig.facecolor':'white'})
B,O,Gr='#2b6cb0','#dd6b20','#718096'
def save(n):plt.savefig(f'figs/{n}.png');plt.close()
# 1 map
g=json.load(open('g.json'));st=pd.read_parquet('st.parquet')
fig,ax=plt.subplots(figsize=(7,7.2))
cols={'Andhra Pradesh':('#feebc8',O,'o'),'Telangana':('#bee3f8',B,'s'),'Karnataka':('#e2e8f0','#4a5568','^')}
for f in g['features']:
    n=f['properties']['NAME_1']
    if n not in cols:continue
    gm=f['geometry'];polys=gm['coordinates'] if gm['type']=='MultiPolygon' else [gm['coordinates']]
    for p in polys:ax.add_patch(Polygon(np.array(p[0]),closed=True,fc=cols[n][0],ec='#555',lw=.5))
for q,n in [('AP','Andhra Pradesh'),('TS','Telangana'),('KA','Karnataka')]:
    ids=data(q,1)[2].sid.unique();s=st[st.station_id.isin(ids)]
    print(q,'mapped',len(s),'of',len(ids))
    ax.scatter(s.longitude.astype(float),s.latitude.astype(float),c=cols[n][1],marker=cols[n][2],s=34,ec='white',lw=.6,label=f'{n} ({len(s)} stations)',zorder=3)
    if q=='AP':
        for c,x in s.groupby('city'):ax.annotate(c,(float(x.longitude.iloc[0]),float(x.latitude.iloc[0])),fontsize=7.5,xytext=(4,3),textcoords='offset points')
ax.set_xlim(73.8,85);ax.set_ylim(11.3,20.1);ax.set_aspect(1/np.cos(np.deg2rad(16)));ax.legend(loc='upper right',frameon=False,fontsize=8);ax.set_xlabel('Longitude (°E)');ax.set_ylabel('Latitude (°N)');save('f1_map')
# 2,3 diagrams
def box(ax,x,y,w,h,t,c='#ebf8ff',fs=8.5):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02',fc=c,ec='#2d3748',lw=.8));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs)
def arr(ax,a,b):ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',lw=.9,color='#2d3748'))
fig,ax=plt.subplots(figsize=(7.5,6.2));ax.set_xlim(0,10);ax.set_ylim(0,10);ax.axis('off')
steps=['CPCB daily station records, 2017 – 16 Dec 2026\nAndhra Pradesh, Telangana, Karnataka','Quality control: range limits, repeated-value filter,\nlog transform, scaling on training data, missing-value mask','14-day input windows; targets 1, 3 and 7 days ahead','Time-ordered split\ntrain ≤ 2023  |  validate 2024  |  test 2025–2026','11 model families, each with and without anchor\n8 tuning settings each, repeated seeds','Evaluation: RMSE, MAE, R², CSI, bootstrap intervals,\nDiebold–Mariano + Holm, Wilcoxon, Friedman, conformal intervals','Robustness: other states, 2022–2024 rolling tests']
for i,s in enumerate(steps):
    y=8.85-i*1.42;box(ax,1.2,y,7.6,1.0,s,'#ebf8ff' if i<4 else '#fefcbf',9)
    if i:arr(ax,(5,y+1.42),(5,y+1.02))
save('f2_method')
fig,ax=plt.subplots(figsize=(8,4));ax.set_xlim(0,12);ax.set_ylim(0,6);ax.axis('off')
box(ax,.1,2.6,1.7,1.4,'Input window\n14 days × 34\n(values, masks,\nday of year)','#e2e8f0')
for i,(t) in enumerate(['Variable\ngate','Dilated CNN\nd = 1, 2, 4','GRU','Attention +\nlast state','Dense\nhead']):
    x=2.2+i*1.75;box(ax,x,2.75,1.4,1.1,t);arr(ax,(x-.35,3.3),(x-.02,3.3))
box(ax,2.9,.5,6.3,1.0,'Anchor = w1·today + w2·7-day mean + w3·14-day mean\nweights ≥ 0, sum to 1, learned from the PM2.5 window','#feebc8')
arr(ax,(.95,2.6),(2.85,1.0));box(ax,10.9,.6,.9,.8,'+','#ffffff',16);arr(ax,(9.25,1.0),(10.85,1.0));arr(ax,(10.6,3.3),(11.35,1.45));ax.plot([10.62,10.62],[3.3,3.3])
box(ax,10.4,4.6,1.6,.9,'Forecast\nPM2.5 (t+h)','#c6f6d5');arr(ax,(11.35,1.42),(11.9,4.55))
ax.text(9.9,2.3,'correction',fontsize=8);save('f3_arch')
# 4 climatology
import prep
fig,ax=plt.subplots(figsize=(7,3.6))
for n,c in [('Andhra Pradesh',O),('Telangana',B),('Karnataka','#4a5568')]:
    ids=data(n[:2].upper() if False else {'Andhra Pradesh':'AP','Telangana':'TS','Karnataka':'KA'}[n],1)[2].sid.unique()
    x=prep.d[(prep.d.State==n)&prep.d['Station ID'].isin(ids)&(prep.d.date>='2017-01-01')]
    v=x['PM2.5 (µg/m³)'];v=v.where((v>0)&(v<=1000));ax.plot(range(1,13),v.groupby(x.date.dt.month).median(),marker='o',c=c,label=n)
ax.axhline(60,ls='--',c='#c53030',lw=.8);ax.text(6,61.5,'24-hour standard (60)',fontsize=8,color='#c53030');ax.set_xticks(range(1,13),'J F M A M J J A S O N D'.split());ax.set_ylabel('Median PM2.5 (µg/m³)');ax.set_ylim(0,68);ax.legend(frameon=False,fontsize=8);save('f4_season')
# 5 anchor effect
fams=['MLP','DLinear','LSTM','GRU','CNN-LSTM','TCN','Transformer','PatchTST','N-BEATS','APR','LightGBM'];lab=[f if f!='APR' else 'Hybrid' for f in fams]
fig,ax=plt.subplots(figsize=(7,4.4));Yt=Y['AP',1]
for i,f in enumerate(fams):
    a,b=[np.mean([np.sqrt(((p-Yt)**2).mean()) for p in P['AP',1][n]]) for n in (f,f+'+anchor')]
    ax.plot([a,b],[i,i],c=Gr,lw=1.5);ax.scatter(a,i,c=Gr,zorder=3,label='Without anchor' if i==0 else None);ax.scatter(b,i,c=O,zorder=3,label='With anchor' if i==0 else None)
ax.axvline(10.622,ls='--',c=B,lw=.9);ax.text(10.63,-.8,'persistence',color=B,fontsize=8);ax.set_yticks(range(len(fams)),lab);ax.invert_yaxis();ax.set_xlabel('Test RMSE, next day (µg/m³)');ax.legend(frameon=False,loc='lower right');save('f5_anchor')
# 6 horizons
fig,ax=plt.subplots(figsize=(7,4))
for n,l,c,m in [('Persistence','Persistence',B,'o'),('Climatology','Monthly average',Gr,'x'),('LightGBM+anchor','LightGBM + anchor','#2f855a','s'),('APR+anchor','Hybrid + anchor',O,'o'),('APR','Hybrid, no anchor','#805ad5','^')]:
    ax.plot([1,3,7],[np.sqrt(((np.mean(P['AP',h][n],0)-Y['AP',h])**2).mean()) for h in(1,3,7)],marker=m,c=c,label=l)
ax.set_xticks([1,3,7]);ax.set_xlabel('Days ahead');ax.set_ylabel('Test RMSE (µg/m³)');ax.legend(frameon=False,fontsize=8);save('f6_horizon')
# 7 time series
m=M['AP',1];pred=np.mean(P['AP',1]['APR+anchor'],0);lo,hi=C[1,'APR+anchor']
fig,axs=plt.subplots(3,1,figsize=(8,6.5),sharex=True)
for ax,city in zip(axs,['Visakhapatnam','Amaravati','Rajamahendravaram']):
    ix=np.where(m.city==city)[0];idx=pd.date_range('2025-01-01','2026-12-16')
    s=lambda v:pd.Series(v[ix],index=m.date.values[ix]).reindex(idx)
    ax.fill_between(idx,s(lo),s(hi),color=O,alpha=.18,lw=0,label='90% interval');ax.plot(idx,s(Y['AP',1]),c='#1a202c',lw=.8,label='Observed');ax.plot(idx,s(pred),c=O,lw=.8,label='Forecast')
    ax.set_title(city,fontsize=9);ax.set_ylabel('PM2.5')
axs[0].legend(frameon=False,fontsize=7,ncol=3);save('f7_series')
# 8 scatter
fig,axs=plt.subplots(1,3,figsize=(9,3.2),sharey=True)
for ax,h in zip(axs,(1,3,7)):
    y=Y['AP',h];p=np.mean(P['AP',h]['APR+anchor'],0);ax.scatter(y,p,s=3,alpha=.25,c=B,lw=0);ax.plot([0,180],[0,180],c='k',lw=.7);ax.set_xlim(0,180);ax.set_ylim(0,180)
    ax.set_title(f'{h} day(s) ahead, R² = {1-((p-y)**2).sum()/((y-y.mean())**2).sum():.2f}',fontsize=9);ax.set_xlabel('Observed')
axs[0].set_ylabel('Forecast (µg/m³)');save('f8_scatter')
# 9 CD
cd=3.219*np.sqrt(len(fm)*(len(fm)+1)/(6*N));o=np.argsort(rk)
fig,ax=plt.subplots(figsize=(7,4.2));names=[fm[i].replace('APR','Hybrid') for i in o]
ax.barh(range(len(o)),rk[o],color=[O if rk[i]<=rk.min()+cd else '#cbd5e0' for i in o]);ax.set_yticks(range(len(o)),names);ax.invert_yaxis()
ax.axvline(rk.min()+cd,ls='--',c='k',lw=.8);ax.set_xlabel(f'Mean rank over {N} stations (lower is better); Nemenyi critical difference = {cd:.2f}');save('f9_rank')
# 10 importance
sh=G['AP',1]['shap'];imp={f:0 for f in FEATS}
for j,f in enumerate(FEATS):
    idx=[t*16+j for t in range(14)]+[224+k*32+j for k in range(3)]+[240+k*32+j for k in range(3)];imp[f]=sh[idx].sum()
imp['day of year']=sh[-2:].sum();s=pd.Series(imp).sort_values()
fig,ax=plt.subplots(figsize=(7,4.2));ax.barh([{'wds':'wind dir (sin)','wdc':'wind dir (cos)'}.get(i,i) for i in s.index],s.values,color=B);ax.set_xlabel('Mean |SHAP| summed over lags (correction to anchor, log scale)');save('f10_shap')
print('cd',cd,dict(zip(fm,rk.round(2))));print(s.round(3).to_dict(),len(sh))
for yr in(2022,2023,2024):print(yr,{a:round(R[f'{yr}|{a}|0']-R[f'{yr}|{a}|1'],2) for a in ['GRU','N-BEATS','PatchTST','APR','Transformer']},R[f'{yr}|persist|0'])
