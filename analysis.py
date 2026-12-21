"""Run from the directory containing A.csv and B.csv. No raw traffic needed."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
rng=np.random.default_rng(42)
rows=[]; intervals=[]
with threadpool_limits(1):
 for part in 'AB':
    d=pd.read_csv(part+'.csv')
    pred=d.iloc[:,:2].to_numpy(float)
    C=d.iloc[:,2:-1].to_numpy(float)
    n=C.sum(1)
    h=d.copies.to_numpy()
    def rates(mult,alpha,share=None):
        mult=np.atleast_2d(mult)
        u=C/n[:,None]**alpha
        mass=mult@u
        if share is None: share=mass[:,1:]/mass[:,1:].sum(1,keepdims=True)
        result=[]
        for a in pred.T:
            proba=(mult@(u*a[:,None]))/mass
            r=(proba[:,1:]*share).sum(1)
            f=proba[:,0]
            result.extend([r*100,f*100,50*(1+r-f)])
        result.append(result[-1]-result[2])
        return np.array(result).T
    def fixed(m,alpha):
        counts=np.atleast_2d(m)@C[:,1:]
        return rates(m,alpha,counts/counts.sum(1,keepdims=True))
    for x in np.linspace(0,1,101):
        rows.append([part,x,*fixed(h,x)[0]])
    print(part,'top10 percent',100*np.sort(np.repeat(n,h))[-10:].sum()/(h@n),'max',n.max())
    print('mix only',rates(h,0,(h@(C/n[:,None]))[None,1:]/(h@(C/n[:,None]))[1:].sum()))
    print('unconstrained',rates(h,1))
    for j in range(2):
        print('family rates',100*(h@(C*pred[:,j,None]))/(h@C))
    # Each draw samples distinct patterns with replacement, carrying both predictions
    # and the entire label-count vector. A draw's family proportions are shared.
    out=[]
    for _ in range(40):
        m=rng.multinomial(h.sum(),h/h.sum(),size=250)
        m=m[(m@C>0).all(1)]
        out.append(np.c_[fixed(m,0)[:,-1],fixed(m,1)[:,-1]])
    boot=np.vstack(out)
    for name,v in zip(['flow','fixed','change'],[boot[:,0],boot[:,1],boot[:,1]-boot[:,0]]):
        intervals.append([part,name,len(v),*np.percentile(v,[2.5,97.5]),np.mean((boot[:,0]>0)&(boot[:,1]<0))])
df=pd.DataFrame(rows,columns=['capture','alpha','recall17','fpr17','ba17','recall18','fpr18','ba18','delta'])
df.to_csv('curve.csv',index=False)
stats=pd.DataFrame(intervals,columns=['capture','contrast','valid','low','high','joint_fraction'])
stats.to_csv('resampling.csv',index=False)
print(stats.to_string(index=False))
print(df.iloc[::100].to_string(index=False))
