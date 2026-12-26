"""Independent evaluation of a local non-OGM checkpoint on the unchanged test order."""
import json, time, argparse, hashlib
from pathlib import Path
from run_ppmi import load_cells, ROOT, MODE

def evaluate(run):
    start=time.perf_counter()
    dest=ROOT/'runs'/run
    prev=json.loads((dest/'metrics.json').read_text())
    pretrain=prev['config'].get('pretrain')
    ns=load_cells(pretrain)
    import torch, pandas as pd, numpy as np
    from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
    device=ns['device']
    seed=prev['config']['seed']
    prefix=MODE+'_OGM_0.2' if pretrain else MODE
    ckpt=dest/'testmodels'/f'{prefix}_best_{seed}.pth'
    assert hashlib.sha256(ckpt.read_bytes()).hexdigest()==prev['sha256']
    source=ROOT/'processed_data/PPMI/overlap'
    paths=sorted(source.glob('*test*'))
    checksums={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    trans=pd.read_csv(source/'X_test_transpot.csv')
    outcomes=pd.read_csv(source/'y_test.csv')
    key='PATNO Visit'
    assert trans[key].equals(outcomes[key])
    labels=outcomes.drop(columns=[key]).values.astype(int).ravel()
    x=torch.tensor(trans.drop(columns=[key]).values,dtype=torch.float32,device=device)
    y=torch.tensor(ns['make_img'](source/'X_test_img.pkl'),dtype=torch.float32,device=device)
    model=ns['multi_modal_model_OGM' if pretrain else 'multi_modal_model'](MODE,x.shape[1]).to(device)
    model.load_state_dict(torch.load(ckpt,weights_only=True))
    model.eval()
    torch.cuda.synchronize()
    loaded=time.perf_counter()
    with torch.inference_mode():
        whole=model(x,y)[2].cpu().numpy()
        batch=time.perf_counter()
        single=torch.cat([model(a[None],b[None])[2] for a,b in zip(x,y)]).cpu().numpy()
        end=time.perf_counter()
    old=np.load(dest/'internal_predictions.npz')
    np.testing.assert_allclose(whole,old['probs'],atol=1e-5)
    np.testing.assert_array_equal(labels,old['label'])
    def report(probs):
        pred=probs.argmax(1)
        return dict(auc=roc_auc_score(labels,probs,multi_class='ovr'),
                    confusion=confusion_matrix(labels,pred).tolist(),
                    report=classification_report(labels,pred,output_dict=True,zero_division=0))
    delta=abs(whole-single).max(axis=1)
    result=dict(test_sha256=checksums,whole=report(whole),single=report(single),
                n=len(delta),changed=int((whole.argmax(1)!=single.argmax(1)).sum()),
                mean_max_delta=float(delta.mean()),max_delta=float(delta.max()),
                seconds=dict(load=loaded-start,batch=batch-loaded,serial=end-batch))
    print(json.dumps(result,indent=2))
    np.savez(dest/'internal_single.npz',probs=single)
    (dest/'sensitivity.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('run')
    name=arg.parse_args().run
    assert name.isidentifier()
    evaluate(name)
