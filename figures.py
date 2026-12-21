"""Regenerate manuscript figures from the calculated tables."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import pandas as pd
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
def read(s):
    return pd.read_csv(s if Path(s).exists() else Path('expected_'+s))
def save(fig,n):
    for ext in ['png','pdf','eps']:
        fig.savefig('Fig'+str(n)+'.'+ext,dpi=600)
a=read('curve.csv');c=read('scores_C.csv')
fig,ax=plt.subplots(figsize=(6,2.9),layout='constrained')
ax.axhline(0,color='#454c58',lw=1)
for df,lab,col,style,sym in [(a[a.capture=='A'],'A','#005882','-','o'),(a[a.capture=='B'],'B','#a7490c','--','s'),(c[c.method=='KNN'],'C','#06765b',':','^')]:
    ax.plot(df.alpha,df.delta,lw=1.9,ls=style,color=col,label=lab,marker=sym,markersize=4,markevery=25)
ax.set(xlabel='Frequency exponent α',ylabel='Balanced accuracy gap (points)',ylim=(-8,33))
ax.legend(frameon=False,ncol=3);ax.grid(axis='y',color='#e2e8ea',zorder=0);ax.set_axisbelow(True)
save(fig,1)
d=read('label_contributions.csv')
fig,axs=plt.subplots(1,2,figsize=(6,2.3),layout='constrained')
for ax,k in zip(axs,'AB'):
    z=d[d.target==k].sort_values('change_pp')
    ax.set_title('Target '+k,fontsize=10)
    ax.barh(z.label.str.replace('BENIGN','Benign'),z.change_pp,color=['#005882' if v<0 else '#a7490c' for v in z.change_pp],height=.48)
    ax.axvline(0,color='#445260',lw=.8);ax.set_xlim(-46,15)
    ax.invert_yaxis();ax.tick_params(length=0);ax.set_xticks([])
    for j,v in enumerate(z.change_pp):
        ax.text(v+(-.6 if v<0 else .6),j,('−0.0003' if abs(v)<.001 else f'{v:+.2f}'.replace('-','−')),va='center',ha='right' if v<0 else 'left',fontsize=8)
save(fig,2)
