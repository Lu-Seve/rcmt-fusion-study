"""Paired frozen-encoder training and singleton evaluation of PPMI heads."""
import argparse, csv, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight

P2=Path(__file__).resolve().parent
ROOT=P2.parent
sys.path.insert(0,str(ROOT))
from run_ppmi import load_cells, MODE
from attention_fix import fix_attention
from multi_agent import MultiAgentFusion
DATA=ROOT/'processed_data/PPMI/overlap'
WEIGHTS=ROOT/'runs/paired_pre'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def signature(module):
    digest=hashlib.sha256()
    for name,arr in module.state_dict().items():
        digest.update(name.encode())
        digest.update(arr.detach().cpu().numpy().tobytes())
    return digest.hexdigest()

def save(path,values):
    path.write_text(json.dumps(values,indent=2,allow_nan=False))

def cohort(split,ns,device):
    cols=pd.read_csv(DATA/f'X_{split}_transpot.csv')
    img=pd.read_pickle(DATA/f'X_{split}_img.pkl')
    labels=pd.read_csv(DATA/f'y_{split}.csv')
    key='PATNO Visit'
    assert cols[key].equals(img[key]) and cols[key].equals(labels[key])
    return (torch.tensor(cols.drop(columns=[key]).values,dtype=torch.float32,device=device),
            torch.tensor(np.stack(img.iloc[:,0]),dtype=torch.float32,device=device),
            torch.tensor(labels.label.values,dtype=torch.long,device=device))

def build(ns,arm,device):
    model=ns['multi_modal_model'](MODE,1500)
    model.requires_grad_(False)
    for name,encoder,attr in [('Transcriptomics',model.plasma_modal,'fc4'),('MRI',model.img_modal,'fc')]:
        ckpt=WEIGHTS/f'{name}.pth'
        assert sha(ckpt)==json.loads((WEIGHTS/f'{name}.json').read_text())['sha256']
        projection=getattr(encoder,attr)
        setattr(encoder,attr,nn.Linear(projection.in_features,4))
        encoder.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True),strict=True)
        setattr(encoder,attr,projection.requires_grad_(True))
    if arm=='fixed':
        model=fix_attention(model)
    if arm=='agent':
        model.transformer=MultiAgentFusion()
    model.mlp2.requires_grad_(True)
    model.transformer.requires_grad_(True)
    return model.to(device).eval()

def modules(model):
    return dict(rna=model.plasma_modal.fc4,mri=model.img_modal.fc,head=model.mlp2,fusion=model.transformer)

def frozen_hash(model):
    h=hashlib.sha256()
    for name,arr in model.state_dict().items():
        if name.startswith(('plasma_modal.fc4.','img_modal.fc.','mlp2.','transformer.')):
            continue
        h.update(name.encode())
        h.update(arr.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.no_grad()
def encode(model,batch,serial=True):
    x,y,labels=batch
    encoders=(model.plasma_modal,model.img_modal)
    assert not any(m.training for m in encoders)
    a,b=encoders
    proj1,proj2=a.fc4,b.fc
    try:
        a.fc4,b.fc=nn.Identity(),nn.Identity()
        if not serial:
            return a(x),b(y),labels
        return (torch.cat([a(v) for v in x.split(1)]),torch.cat([b(v) for v in y.split(1)]),labels)
    finally:
        a.fc4,b.fc=proj1,proj2

def forward(model,x,y):
    p,q=model.plasma_modal.fc4(x),model.img_modal.fc(y)
    if isinstance(model.transformer,MultiAgentFusion):
        merged,_,_=model.transformer.head_input(p,q)
        return model.mlp2(merged).softmax(dim=1)
    u,v=model.transformer(p,q,layer_num=1)
    return model.mlp2(torch.cat((p,q,u,v),dim=1)).softmax(dim=1)

@torch.no_grad()
def predict(model,batch,serial):
    model.eval()
    x,y,_=batch
    if serial:
        out=torch.cat([forward(model,a,b) for a,b in zip(x.split(1),y.split(1))])
    else:
        out=forward(model,x,y)
    return out.cpu().numpy()

def smoke(model,batch,cache,loss_fn):
    x,y,label=batch
    model.eval()
    raw=model(x[:32],y[:32])[2]
    whole=encode(model,(x[:32],y[:32],label[:32]),serial=False)
    cached=forward(model,*whole[:2])
    with torch.no_grad():
        for i in range(4):
            torch.testing.assert_close(model(x[i:i+1],y[i:i+1])[2],
                forward(model,cache[0][i:i+1],cache[1][i:i+1]),atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(raw,cached,atol=1e-6,rtol=1e-5)
    loss=loss_fn(raw,label[:32])
    loss.backward()
    norms={}
    for k,m in modules(model).items():
        grads=[p.grad for p in m.parameters() if p.requires_grad]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        norms[k]=float(torch.stack([g.norm() for g in grads]).norm())
        assert norms[k]>0
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    model.zero_grad(set_to_none=True)
    return dict(max_error=float((raw-cached).abs().max().detach()),loss=loss.item(),grad_norm=norms)

def report(labels,probs):
    pred=probs.argmax(axis=1)
    return dict(macro_auc=roc_auc_score(labels,probs,multi_class='ovr'),
                report=classification_report(labels,pred,output_dict=True,zero_division=0),
                confusion=confusion_matrix(labels,pred).tolist())

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('run')
    cli.add_argument('--arm',choices=['orig','fixed','agent'],required=True)
    cli.add_argument('--seed',type=int,default=11)
    cli.add_argument('--epochs',type=int,default=250)
    args=cli.parse_args()
    assert args.run.isidentifier()
    dest=P2/args.run
    dest.mkdir(exist_ok=False)
    ns=load_cells()
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    device=ns['device']
    print(time.ctime(),args,torch.__version__,torch.cuda.get_device_name())
    manifest=json.loads((ROOT/'runs/ppmi11/inputs.json').read_text())
    for k,v in manifest.items():
        assert sha(DATA/k)==v
    save(dest/'inputs.json',manifest)
    ns['set_random_seed'](args.seed)
    model=build(ns,args.arm,device)
    initial={k:signature(m) for k,m in modules(model).items()}
    frozen=frozen_hash(model)
    start=time.perf_counter()
    train=cohort('train',ns,device)
    val=cohort('val',ns,device)
    train_cache=encode(model,train)
    val_cache=encode(model,val)
    torch.cuda.synchronize()
    cache_time=time.perf_counter()-start
    y=train[2].cpu().numpy()
    weights=compute_class_weight('balanced',classes=np.arange(4),y=y)
    loss_fn=nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32,device=device))
    check=smoke(model,train,train_cache,loss_fn)
    ids=np.stack([np.random.default_rng(args.seed+i).permutation(len(y)) for i in range(args.epochs)])
    np.save(dest/'orders.npy',ids)
    meta=dict(config=vars(args),initial=initial,frozen=frozen,orders_sha256=sha(dest/'orders.npy'),cache_s=cache_time,
              weights=weights.tolist(),trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
              cache_hash=[hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest() for t in (*train_cache,*val_cache)],
              smoke=check,torch_version=torch.__version__)
    print(meta)
    save(dest/'meta.json',meta)
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.Adam(params,lr=1e-5)
    ns['set_random_seed'](args.seed)
    labels_val=val[2].cpu().numpy()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    best=-1
    with (dest/'epochs.csv').open('w',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(['epoch','loss','train_f1','val_single_f1','best','order_sha256','seconds'])
        for epoch,order in enumerate(ids,1):
            model.eval()
            for m in modules(model).values():
                m.train()
            losses,preds=[],[]
            for idx in torch.tensor(order,device=device).split(32):
                optimizer.zero_grad(set_to_none=True)
                p=forward(model,train_cache[0][idx],train_cache[1][idx])
                loss=loss_fn(p,train_cache[2][idx])
                if args.arm=='agent':
                    a=model.plasma_modal.fc4(train_cache[0][idx])
                    b=model.img_modal.fc(train_cache[1][idx])
                    _,_,kl=model.transformer.head_input(a,b)
                    loss=loss+0.01*kl
                loss.backward()
                optimizer.step()
                losses.append(loss.detach())
                preds.append(p.detach().argmax(1))
            loss_avg=torch.stack(losses).mean().item()
            assert np.isfinite(loss_avg)
            train_f1=f1_score(y[order],torch.cat(preds).cpu().numpy(),average='macro')
            prob=predict(model,val_cache,True)
            assert np.isfinite(prob).all()
            val_f1=f1_score(labels_val,prob.argmax(1),average='macro')
            if val_f1>best:
                best,best_epoch=val_f1,epoch
                torch.save(model.state_dict(),dest/'best.pth')
            row=[epoch,loss_avg,train_f1,val_f1,best,hashlib.sha256(order.tobytes()).hexdigest(),time.perf_counter()-start]
            writer.writerow(row)
            out.flush()
            if epoch%10==0 or epoch==1:
                print(*row)
    elapsed=time.perf_counter()-start
    peak=torch.cuda.max_memory_allocated()/2**20
    assert frozen_hash(model)==frozen
    model.load_state_dict(torch.load(dest/'best.pth',weights_only=True))
    assert frozen_hash(model)==frozen
    val_single=predict(model,val_cache,True)
    assert f1_score(labels_val,val_single.argmax(1),average='macro')==best
    val_whole=predict(model,val_cache,False)
    save(dest/'validation.json',dict(single=report(labels_val,val_single),whole=report(labels_val,val_whole)))
    start=time.perf_counter()
    test=cohort('test',ns,device)
    test_cache=encode(model,test)
    labels=test[2].cpu().numpy()
    single=predict(model,test_cache,True)
    whole=predict(model,test_cache,False)
    with torch.no_grad():
        raw=model(*test[:2])[2].cpu().numpy()
        raw_single=torch.cat([model(a,b)[2] for a,b in zip(test[0].split(1),test[1].split(1))]).cpu().numpy()
    matched=predict(model,encode(model,test,serial=False),False)
    np.testing.assert_allclose(raw,matched,atol=1e-5)
    np.testing.assert_allclose(raw_single,single,atol=1e-5)
    if args.arm in ('fixed','agent'):
        np.testing.assert_allclose(whole,single,atol=1e-5)
    test_time=time.perf_counter()-start
    np.savez(dest/'internal_predictions.npz',single=single,whole=whole,raw=raw,label=labels)
    result=dict(best_epoch=best_epoch,best_val_single_f1=best,train_val_s=elapsed,peak_mib=peak,
                test_s_including_raw_audit=test_time,raw_error=float(np.abs(raw-matched).max()),
                raw_whole=report(labels,raw),encoder_batch_effect=float(np.abs(raw-whole).max()),
                raw_single_error=float(np.abs(raw_single-single).max()),frozen_final=frozen_hash(model),
                changed=int((single.argmax(1)!=whole.argmax(1)).sum()),max_delta=float(np.abs(single-whole).max()),
                single=report(labels,single),whole=report(labels,whole),sha256=sha(dest/'best.pth'))
    print(result)
    save(dest/'metrics.json',result)
    print(time.ctime(),'OK')

if __name__=='__main__':
    main()
