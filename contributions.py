"""Decompose the nearest-neighbor BA gap by recorded label, in percentage points."""
import numpy as np
import pandas as pd
out=[]
for target in 'ABC':
    d=pd.read_csv(target+'.csv')
    h=d.copies.to_numpy()
    c=d.iloc[:,2:-1].to_numpy(float)
    n=c.sum(axis=1)
    diff=d.p18.to_numpy()-d.p17.to_numpy()
    totals=h@c
    factors=np.r_[-50.,50*totals[1:]/totals[1:].sum()]
    def component(alpha):
        mass=c*(h/n**alpha)[:,None]
        return factors*((diff@mass)/mass.sum(axis=0))
    flow=component(0)
    adjusted=component(1)
    for lab,u,v in zip(d.columns[2:-1],flow,adjusted):
        out.append([target,lab,u,v,v-u])
df=pd.DataFrame(out,columns=['target','label','flow_pp','adjusted_pp','change_pp'])
df.to_csv('label_contributions.csv',index=False)
print(df.round(4).to_string(index=False))
print(df.groupby('target').sum(numeric_only=True))
