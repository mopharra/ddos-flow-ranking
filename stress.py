"""Post hoc diagnostics. Run in the directory containing A.csv and B.csv."""
import numpy as np
import pandas as pd

rows = []
for pair in 'AB':
    d = pd.read_csv(pair+'.csv')
    C = d.iloc[:, 2:-1].to_numpy(float)
    delta = d.p18.to_numpy() - d.p17.to_numpy()
    h = d.copies.to_numpy()
    n = C.sum(axis=1)
    full = h @ C
    mixed = (C[:,0]>0) & (C[:,1:].sum(1)>0)
    masks = {'all':n>0, 'exclude_mixed':~mixed}
    for k in (1, 5, 10, 50, 100):
        threshold = np.sort(np.repeat(n,h))[-k]
        masks['drop_top_'+str(k)] = n < threshold
    for name,keep in masks.items():
        m = keep*h
        remain = m @ C
        assert (remain>0).all()
        row = dict(pair=pair,case=name,removed_patterns=sum(h-m),
                   removed_pct=100*(1-remain.sum()/full.sum()))
        for a,tag in [(0,'flow'), (1,'adjusted')]:
            w = C / n[:,None]**a
            diff = ((m*delta) @ w)/(m @ w)
            for label,counts in [('original',full),('remaining',remain)]:
                recall_diff = counts[1:] @ diff[1:]/counts[1:].sum()
                row[tag+'_'+label]=50*(recall_diff-diff[0])
        rows.append(row)
out=pd.DataFrame(rows)
out.to_csv('stress.csv',index=False)
print(out.round(3).to_string(index=False))
