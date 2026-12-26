"""Run from RCMT_work with .venv/Scripts/python.exe p2_diag/check.py."""
import sys,json,hashlib
from pathlib import Path
import torch,pandas as pd,numpy as np
from sklearn.metrics import f1_score,roc_auc_score
root=Path(__file__).resolve().parent
p2=root.parent/'p2'
sys.path.insert(0,str(p2))
import train_agent as t
torch.set_num_threads(1)
ns=t.load_cells()
def read(p): return json.loads(p.read_text())
ref=read(p2/'frozen_agent11/meta.json')
orders=p2/'frozen_agent11/orders.npy'
assert t.sha(orders)==ref['orders_sha256']
assert np.all(np.sort(np.load(orders))==np.arange(201))
assert len(list((root/'train').glob('*/result.json')))==8
replayed=pd.read_csv(root/'train/agent/epochs.csv')
original=pd.read_csv(p2/'frozen_agent11/epochs.csv')
for key in ['train_f1','loss','val_single_f1']:
    np.testing.assert_array_equal(replayed[key],original[key])
@torch.no_grad()
def check():
    rows=[]; bank={}
    for d in [p2/'frozen_agent11',p2/'frozen_fixed11']+sorted((root/'train').glob('*/result.json')):
        old=d.is_dir()
        if not old:d=d.parent
        arm=d.name
        fixed='fixed' in arm
        kind='fixed' if fixed else 'agent'
        meta=read(d/'meta.json')
        assert meta['initial']==read(p2/f'frozen_{kind}11/meta.json')['initial']
        for key in ['cache_hash','orders_sha256','frozen']: assert meta[key]==ref[key]
        model=t.build(ns,kind,'cpu')
        model.load_state_dict(torch.load(d/'best.pth',map_location='cpu',weights_only=True))
        model.eval()
        assert t.frozen_hash(model)==meta['frozen']
        def get(split):
            if split not in bank:
                gpu=t.build(ns,'agent','cuda')
                torch.backends.cudnn.allow_tf32=False
                torch.backends.cuda.matmul.allow_tf32=False
                bank[split]=[q.cpu() for q in t.encode(gpu,t.cohort(split,ns,'cuda'))]
                assert [hashlib.sha256(q.numpy().tobytes()).hexdigest() for q in bank[split]]==ref['cache_hash'][3 if split=='val' else 0:6 if split=='val' else 3]
            x,y,l=bank[split]
            return model.plasma_modal.fc4(x),model.img_modal.fc(y),l.numpy()
        a,b,y=get('val')
        if fixed:
            prob=t.forward(model,*bank['val'][:2])
        else:
            za,zb,w,_=model.transformer.evidence(a,b)
            def score(g,skip=1,fuse=1):
                return model.mlp2(torch.cat([skip*a,skip*b,fuse*g[:,0:1]*za,fuse*g[:,1:]*zb],1)).softmax(1)
            eq=torch.full_like(w,.5)
            prob=score(eq if 'equal' in arm else w,int('noskip' not in arm))
            if old:
                g=read(root/'gate/results.json')
                assert g['sha256']==t.sha(d/'best.pth')
                x,z,_=get('train')
                avg=model.transformer.evidence(x,z)[2].mean(0,keepdim=True)
                for k,p in dict(base=prob,mean=score(avg),equal=score(eq),skip_only=score(w,1,0),fusion_only=score(w,0),reverse_gate=score(w.flip(0))).items():
                    rec=g['val']['probes'][k]
                    assert (p.argmax(1)!=prob.argmax(1)).sum()==rec['flips']
                    assert abs(f1_score(y,p.argmax(1),average='macro')-rec['f1'])<1e-9
        df=pd.read_csv(d/'epochs.csv')
        assert len(df)==250 and np.isfinite(df.loss).all()
        v=df.val_single_f1
        i=v.idxmax()
        assert abs(v.max()-f1_score(y,prob.argmax(1),average='macro'))<1e-9
        err=None
        auc=roc_auc_score(y,prob.numpy(),multi_class='ovr',average='macro')
        if not old:
            saved=np.load(d/'val.npz')
            np.testing.assert_array_equal(y,saved['y'])
            err=np.max(abs(prob.numpy()-saved['prob']))
            assert err<1e-5,(arm,err)
            result=read(d/'result.json')
            assert i+1==result['epoch'] and abs(auc-result['validation']['macro_auc'])<1e-6
        rows.append([arm,i+1,v.max(),auc,v.iloc[max(0,i-4):i+5].mean(),v.tail(25).mean(),err])
    tab=pd.DataFrame(rows,columns=['arm','epoch','f1','auc','near','last25','cpu_max_error'])
    print(tab.to_string(index=False))
    tab.to_csv(root/'audit.csv',index=False)
check()


