import pandas as pd
import numpy as np
rows=[]
for pair in 'AB':
    for suffix in ('','_tree'):
        data=pd.read_csv(pair+suffix+'.csv')
        counts=data.iloc[:,2:-1].to_numpy(float)
        m=data.copies.to_numpy()
        total=m@counts
        preds=data[['p17','p18']].to_numpy()
        assert m.sum()=={'A':102785,'B':231044}[pair]
        assert total.sum()=={'A':916859,'B':1953286}[pair]
        for a in (0,1):
            mass=counts*m[:,None]/counts.sum(1)[:,None]**a
            rates=100*(preds.T@mass)/mass.sum(axis=0)
            recall=rates[:,1:]@total[1:]/total[1:].sum()
            fpr=rates[:,0]
            ba=50+(recall-fpr)/2
            rows.append(dict(pair=pair,method='Tree' if suffix else 'KNN',alpha=a,
                     r17=recall[0],r18=recall[1],f17=fpr[0],f18=fpr[1],ba17=ba[0],ba18=ba[1],
                     delta=ba[1]-ba[0],recall_term=(recall[1]-recall[0])/2,
                     false_alarm_term=(fpr[0]-fpr[1])/2))
df=pd.DataFrame(rows)
print(df.round(4).to_string(index=False))
df.to_csv('diagnostics.csv',index=False)
