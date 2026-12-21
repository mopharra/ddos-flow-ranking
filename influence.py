import numpy as np,pandas as pd
for k in 'AB':
 d=pd.read_csv(k+'.csv')
 C=d.iloc[:,2:-1].to_numpy(float)
 P=d.iloc[:,:2].to_numpy()
 delta=P[:,1]-P[:,0]
 h=d.copies.to_numpy()
 n=C.sum(1)
 full=h@C
 remain=full-C
 def drop_gap(m):
    hit=(h*delta)@m-m*delta[:,None]
    rate=hit/(h@m-m)
    return 50*((rate[:,1:]*remain[:,1:]).sum(1)/remain[:,1:].sum(1)-rate[:,0])
 gap=drop_gap(C)
 other=drop_gap(C/n[:,None])
 print(k,gap.min(),gap.max(),other.min(),other.max(),h[other>=0].sum(),n[np.argmax(other)])
 print(d.iloc[n.argmax()].to_dict())
