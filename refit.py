"""Optional full model check. Uses compact numeric files in inputs/."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
root=Path('inputs')
sel=[0,1,2,3,5]
with np.load(root/'CICIDS_Data.npz',allow_pickle=False) as t:
    x17=t['X'].T.astype(float).copy(order='C')
    x18=t['Z'].T.astype(float).copy(order='C')
    y17=t['y'].astype(int)
    y18=(t['label']>0).astype(int)
assert len(x17)==221286 and len(x18)==1048575
for key,name in [('A','CIC2019_Test.npz'),('B','Day18.npz')]:
    with np.load(root/name,allow_pickle=False) as f:
        V=f['matrix'].T[:,sel] if key=='A' else f['V'].T
        g=f['ids' if key=='A' else 'g'].ravel()
        labels=f['labels']
    assert labels[0]=='BENIGN' and np.isfinite(V).all()
    U,idx=np.unique(V,axis=0,return_inverse=True)
    C=np.zeros((len(U),len(labels)),int)
    np.add.at(C,(idx.ravel(),g),1)
    answers=[]
    for X,y in [(x17,y17),(x18,y18)]:
        m=make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=9,weights='distance',n_jobs=1))
        m.fit(X[:,sel],y)
        a=np.concatenate([m.predict(U[j:j+20000]) for j in range(0,len(U),20000)])
        answers.append(a)
        print(key,len(y),'training flows scored',flush=True)
    signatures,counts=np.unique(np.c_[answers[0],answers[1],C],axis=0,return_counts=True)
    d=pd.DataFrame(signatures,columns=['p17','p18']+list(labels))
    d['copies']=counts
    d.to_csv(key+'_refit.csv',index=False)
    print(key,'matches saved grouped counts:',d.equals(pd.read_csv(key+'.csv')))
