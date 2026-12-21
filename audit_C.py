"""Independent CSV reader and direct check of predictions on attack inputs."""
import zipfile,csv,io,collections,numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
cols=['Pkt Len Mean','Pkt Size Avg','Bwd Pkt Len Min','Fwd Pkts/s','Down/Up Ratio']
normal,attack=collections.Counter(),collections.Counter()
with zipfile.ZipFile('insdn.zip') as z:
 for name in z.namelist():
    reader=csv.DictReader(io.TextIOWrapper(z.open(name),encoding='utf-8-sig'))
    for row in reader:
        label=row['Label'].strip().casefold()
        if label in ('ddos','normal'):
            k=tuple(float(row[x]) for x in cols)
            assert all(np.isfinite(k))
            (normal if label=='normal' else attack)[k]+=1
zero=(0.,)*5
print('attack, normal, distinct attack inputs, shared inputs, zero attack, zero normal')
print(sum(attack.values()),sum(normal.values()),len(attack),len(attack.keys()&normal.keys()),attack[zero],normal[zero])
assert (attack[zero],normal[zero])==(121422,2381)
print('zero attack percent',100*attack[zero]/sum(attack.values()))
print('zero normal percent',100*normal[zero]/sum(normal.values()))
with np.load('inputs/CICIDS_Data.npz',allow_pickle=False) as t:
 for k,y in [('X','y'),('Z','label')]:
    for est in (KNeighborsClassifier(n_neighbors=9,weights='distance'),DecisionTreeClassifier(random_state=42)):
        model=make_pipeline(StandardScaler(),est)
        model.fit(t[k][[0,1,2,3,5]].T.astype(float).copy(order='C'),(t[y]>0).astype(int))
        pred=model.predict(np.array(list(attack)))
        print(k,type(est).__name__,int(pred@np.array(list(attack.values()))),int(pred[list(attack).index(zero)]))
        assert pred@np.array(list(attack.values()))==int(k=='Z')
