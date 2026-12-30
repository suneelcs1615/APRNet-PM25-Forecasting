import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig=plt.figure(figsize=(11,5.6),dpi=180);ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,11);ax.set_ylim(0,5.6);ax.axis('off')
def box(x,y,w,h,c,e='#2d3748'):ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04',fc=c,ec=e,lw=1))
def t(x,y,s,fs=9,**k):ax.text(x,y,s,ha='center',va='center',fontsize=fs,**k)
def arr(a,b):ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',lw=1.6,color='#2d3748'))
t(5.5,5.3,'Anchored residual learning for multi-horizon PM2.5 forecasting',13,weight='bold')
for x,w,h in [(.15,2.5,'1. Data'),(3.05,3.1,'2. Method'),(6.55,4.3,'3. Findings (test 2025–2026)')]:t(x+w/2,4.85,h,11,weight='bold')
box(.15,1.35,2.5,3.2,'#ebf8ff')
t(1.4,3.95,'CPCB daily records\n2017 – 2026',9.5);t(1.4,3.05,'Andhra Pradesh\ndevelopment',9.5,color='#c05621');t(1.4,2.25,'Telangana and Karnataka\nexternal validation',9);t(1.4,1.65,'14-day input window',8.5)
box(3.05,3.35,3.1,1.2,'#e2e8f0');t(4.6,3.95,'11 model families\n(gradient boosting, deep\nnetworks and hybrid APR-Net)',9)
box(3.05,1.35,3.1,1.5,'#feebc8');t(4.6,2.1,'Forecast =\nrecent PM2.5 anchor\n+ learned correction\n(1, 3 and 7 days ahead)',9.5)
t(4.6,3.1,'with and without',8.5,style='italic');arr((2.72,2.95),(2.98,2.95));arr((6.22,2.95),(6.48,2.95))
for y,c,big,small in [(3.55,'#c6f6d5','11 / 11','model families improved by anchoring\nat one day (mean RMSE −0.71 µg/m³)'),(2.45,'#c6f6d5','9.92','APR-Net RMSE, µg/m³ (persistence 10.62);\nnot significantly ahead of other anchored models'),(1.35,'#fed7d7','≤ 11%','of new high-pollution episodes detected\n(eight models examined)')]:
    box(6.55,y,4.3,.95,c);t(7.3,y+.48,big,15,weight='bold');t(9.4,y+.48,small,7.8)
box(.15,.2,10.7,.75,'#fefcbf');t(5.5,.57,'Output formulation mattered more than architectural complexity; average accuracy alone does not show readiness for early warning',9.5,weight='bold')
plt.savefig('/mnt/user-data/outputs/figs/graphical_abstract.png',facecolor='white')
