"""Optional. From root with inputs/CICIDS_Data.npz and insdn.zip."""
from pathlib import Path
import numpy as np,pandas as pd,zipfile,hashlib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
cols=['Pkt Len Mean','Pkt Size Avg','Bwd Pkt Len Min','Fwd Pkts/s','Down/Up Ratio']
dfs=[]
with zipfile.ZipFile('insdn.zip') as z:
 for name in sorted(z.namelist()):
    d=pd.read_csv(z.open(name),usecols=cols+['Label'])
    y=d.Label.str.strip().str.casefold()
    ok=y.isin(['normal','ddos'])
    finite=np.isfinite(d[cols]).all(axis=1)
    print(name,len(d),ok.sum(),(ok&~finite).sum(),hashlib.sha256(z.read(name)).hexdigest())
    d['target']=(y=='ddos').astype(int)
    dfs.append(d[ok&finite])
d=pd.concat(dfs,ignore_index=True)
V=d[cols].to_numpy(float)
U,i=np.unique(V,axis=0,return_inverse=True)
C=np.zeros((len(U),2),int)
np.add.at(C,(i.ravel(),d.target.to_numpy()),1)
print(C.sum(0),len(C),np.sum(C.min(axis=1)>0),np.sort(C.sum(1))[-10:].sum()/C.sum())
with np.load('inputs/CICIDS_Data.npz',allow_pickle=False) as t:
 sources=[(t['X'].T.astype(float),t['y'].astype(int)),(t['Z'].T.astype(float),(t['label']>0).astype(int))]
for suffix in ['','_tree']:
 preds=[]
 for X,y in sources:
    model=make_pipeline(StandardScaler(),DecisionTreeClassifier(random_state=42) if suffix else KNeighborsClassifier(n_neighbors=9,weights='distance',n_jobs=1))
    model.fit(X[:,[0,1,2,3,5]],y)
    pred=np.concatenate([model.predict(U[j:j+20000]) for j in range(0,len(U),20000)])
    preds.append(pred)
    print(suffix,len(y),'predicted attacks by true class',pred@C)
 sig,h=np.unique(np.c_[preds[0],preds[1],C],axis=0,return_counts=True)
 out=pd.DataFrame(sig,columns=['p17','p18','Normal','DDoS'])
 out['copies']=h
 out.to_csv('C'+suffix+'.csv',index=False)
