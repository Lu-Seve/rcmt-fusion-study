"""Synthetic integration test only. All test artifacts are under smoke_fixture/."""
from pathlib import Path
import pandas as pd
import numpy as np
import run_ppmi, evaluate_ppmi, sys
path=run_ppmi.ROOT/'smoke_fixture'
run_ppmi.ROOT=evaluate_ppmi.ROOT=path
data=path/'processed_data/PPMI/overlap'
data.mkdir(parents=True,exist_ok=True)
gen=np.random.default_rng(2026)
for subset,n in [('train',64),('val',12),('test',12)]:
    ident=pd.Index([f'mock-{subset}-{i}' for i in range(n)],name='PATNO Visit')
    pd.DataFrame(gen.normal(size=(n,1500)),index=ident).to_csv(data/f'X_{subset}_transpot.csv')
    pd.DataFrame({'label':np.arange(n)%4},index=ident).to_csv(data/f'y_{subset}.csv')
    pd.DataFrame({'image':list(gen.normal(size=(n,3,72,72)).astype('float32'))},index=ident).to_pickle(data/f'X_{subset}_img.pkl')
print('SYNTHETIC ONLY, NO COURSE DATA')
run_ppmi.main()
evaluate_ppmi.evaluate(sys.argv[1])
