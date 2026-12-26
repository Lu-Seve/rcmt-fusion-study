"""Check the paired controls and output a compact comparison without individual rows."""
import csv, json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score,roc_auc_score
P2=Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text())

def audit(arms):
    base=P2/arms[0]
    b=read(base/'meta.json')
    rows=[]
    for name in arms:
        path=P2/name
        m=read(path/'meta.json')
        r=read(path/'metrics.json')
        assert read(path/'inputs.json')==read(base/'inputs.json')
        for key in ('orders_sha256','frozen','weights','cache_hash'):
            assert m[key]==b[key],key
        for key in ('rna','mri','head'):
            assert m['initial'][key]==b['initial'][key]
        if m['config']['arm'] in ('orig','fixed'):
            assert m['initial']['fusion']==b['initial']['fusion']
        assert r['frozen_final']==m['frozen']
        with (path/'epochs.csv').open() as f:
            epochs=list(csv.DictReader(f))
        assert len(epochs)==m['config']['epochs']==b['config']['epochs']
        best=max(epochs,key=lambda row:float(row['val_single_f1']))
        assert int(best['epoch'])==r['best_epoch']
        pred=np.load(path/'internal_predictions.npz')
        labels=pred['label']
        for which in ('single','whole','raw'):
            scores=pred[which]
            acc=np.mean(labels==scores.argmax(1))
            f1=f1_score(labels,scores.argmax(1),average='macro')
            auc=roc_auc_score(labels,scores,multi_class='ovr')
            stored=r['raw_whole' if which=='raw' else which]
            np.testing.assert_allclose([acc,f1,auc],[stored['report']['accuracy'],stored['report']['macro avg']['f1-score'],stored['macro_auc']])
            rows.append(dict(run=name,mode=which,epoch=r['best_epoch'],val_f1=r['best_val_single_f1'],
                             accuracy=acc,macro_f1=f1,macro_auc=auc,changed_vs_single=int((scores.argmax(1)!=pred['single'].argmax(1)).sum()),
                             max_abs_delta=float(np.abs(scores-pred['single']).max())))
    with (P2/('_'.join(arms)+'.csv')).open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('All paired checks passed')
    for row in rows: print(row)
if __name__=='__main__':
    assert len(sys.argv)>=3 and all(a.isidentifier() for a in sys.argv[1:])
    audit(sys.argv[1:])
