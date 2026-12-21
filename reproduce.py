"""Recreate the manuscript analyses from grouped predictions."""
import subprocess,sys
from pathlib import Path
import pandas as pd
import numpy as np
for script in ['analysis','influence','analyse_C','diagnostics','stress','contributions','figures']:
    subprocess.run([sys.executable,script+'.py'],check=True)
for name in ['curve','resampling','scores_C','intervals_C','diagnostics','stress','label_contributions']:
    tbl=name+'.csv'
    pd.testing.assert_frame_equal(pd.read_csv(tbl),pd.read_csv(Path('expected_'+tbl)),rtol=1e-8,atol=1e-9)
    print(tbl,'OK')
df=pd.read_csv('label_contributions.csv')
tot=df.groupby('target').sum(numeric_only=True)
s=pd.read_csv('curve.csv')
c=pd.read_csv('scores_C.csv')
for k in 'ABC':
    sel=s[s.capture==k] if k!='C' else c[c.method=='KNN']
    np.testing.assert_allclose(tot.loc[k,['flow_pp','adjusted_pp']],sel[sel.alpha.isin([0,1])].delta,atol=1e-9)
print('All label sums match')
