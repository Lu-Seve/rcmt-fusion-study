from pathlib import Path
import numpy as np,pandas as pd,json
D=Path(__file__).resolve().parent
P=D.parents[1]/'p2'
ref=pd.read_csv(P/'frozen_agent11/epochs.csv')
current=pd.read_csv(D/'agent/epochs.csv')
for k in ['loss','train_f1','val_single_f1']:
    np.testing.assert_array_equal(ref[k],current[k])
rows=[]
for arm in ['fixed','agent','nokl','equal','noskip','agent_ce','fixed_ce','noskip_nokl','noskip_equal']:
    sub=P/'frozen_fixed11' if arm=='fixed' else D/arm
    if not (sub/'epochs.csv').exists():continue
    df=pd.read_csv(sub/'epochs.csv')
    if len(df)!=250:continue
    best=df.loc[df.val_single_f1.idxmax()]
    rows.append(dict(arm=arm,epoch=int(best.epoch),train=best.train_f1,val=best.val_single_f1,last_train=df.train_f1.iloc[-1],last_val=df.val_single_f1.iloc[-1],tail_mean=df.val_single_f1.iloc[-50:].mean(),time_s=df.seconds.iloc[-1]))
out=pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv(D/'summary.csv',index=False)
