"""Run from the folder containing C.csv and C_tree.csv. No raw records required."""
import pandas as pd,numpy as np
from threadpoolctl import threadpool_limits
scores=[]
for tag,file in [('KNN','C.csv'),('Tree','C_tree.csv')]:
 d=pd.read_csv(file)
 counts=d[['Normal','DDoS']].to_numpy(float)
 h=d.copies.to_numpy()
 preds=d[['p17','p18']].to_numpy(float)
 n=counts.sum(1)
 assert (h@counts==[68424,121942]).all() and h.sum()==57061
 def score(m,a):
    u=counts/n[:,None]**a
    den=m@u
    f=(m@(u[:,0,None]*preds))/den[:,0,None]
    r=(m@(u[:,1,None]*preds))/den[:,1,None]
    b=50*(1+r-f)
    return np.column_stack([100*r,100*f,b,b[:,1]-b[:,0]])
 for a in np.linspace(0,1,101):
    scores.append([tag,a,*score(h[None,:],a)[0]])
 if tag=='KNN':
    rng=np.random.default_rng(42)
    with threadpool_limits(1):
        m=rng.multinomial(h.sum(),h/h.sum(),size=10000)
        assert (m@counts>0).all()
        flow=score(m,0)[:,-1]
        adj=score(m,1)[:,-1]
        bounds=np.percentile([flow,adj,adj-flow],[2.5,97.5],axis=1).T
        res=pd.DataFrame(bounds,columns=['low','high'],index=['flow','adjusted','change'])
        res['joint_fraction']=((flow>0)&(adj<0)).mean()
        print(res)
        res.to_csv('intervals_C.csv')
t=pd.DataFrame(scores,columns=['method','alpha','R17','R18','F17','F18','BA17','BA18','delta'])
t.to_csv('scores_C.csv',index=False)
print(t[t.alpha.isin([0,1])].to_string(index=False))
print(t.groupby('method').delta.agg(['min','max']))
