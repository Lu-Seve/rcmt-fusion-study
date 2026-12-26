import sys,time,json,csv,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
P=D.parents[1]/"p2"
sys.path.insert(0,str(P))
import train_agent as t
import numpy as np
import torch
from sklearn.metrics import f1_score
torch.set_num_threads(1)
ns=t.load_cells()
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
device=ns['device']
ref=P/'frozen_agent11'
meta=json.loads((ref/'meta.json').read_text())
order=np.load(ref/'orders.npy')
assert t.sha(ref/'orders.npy')==meta['orders_sha256']
ce=torch.nn.CrossEntropyLoss(weight=torch.tensor(meta['weights'],device=device))
def logits(model,x,y,arm):
    p,q=model.plasma_modal.fc4(x),model.img_modal.fc(y)
    if arm.startswith("fixed"):
        u,v=model.transformer(p,q,layer_num=1)
    else:
        a,b,w,_=model.transformer.evidence(p,q)
        if arm in ('equal','noskip_equal'):
            w=torch.full_like(w,0.5)
        u,v=w[:,:1]*a,w[:,1:]*b
    if arm.startswith('noskip'):
        p,q=torch.zeros_like(p),torch.zeros_like(q)
    return model.mlp2(torch.cat((p,q,u,v),1))
@torch.no_grad()
def val(model,batch,arm):
    model.eval()
    return torch.cat([logits(model,x,y,arm).softmax(1) for x,y in zip(batch[0].split(1),batch[1].split(1))]).cpu().numpy()
def run(arm,cache):
    assert arm in ['agent','nokl','equal','noskip','agent_ce','fixed_ce','fixed','noskip_nokl','noskip_equal']
    dest=D/arm
    dest.mkdir()
    ns['set_random_seed'](11)
    kind='fixed' if arm.startswith('fixed') else 'agent'
    model=t.build(ns,kind,device)
    init={k:t.signature(m) for k,m in t.modules(model).items()}
    assert init==json.loads((P/f'frozen_{kind}11/meta.json').read_text())['initial']
    assert t.frozen_hash(model)==meta['frozen']
    if not cache:
        for split in ['train','val']:
            cache.append(t.encode(model,t.cohort(split,ns,device)))
    train,valid=cache
    h=[hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest() for x in (*train,*valid)]
    assert h==meta['cache_hash']
    t.save(dest/'meta.json',dict(arm=arm,initial=init,cache_hash=h,frozen=meta['frozen'],orders_sha256=meta['orders_sha256']))
    yt,yv=train[2].cpu().numpy(),valid[2].cpu().numpy()
    opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=1e-5)
    ns['set_random_seed'](11)
    best=-1
    start=time.perf_counter()
    with (dest/'epochs.csv').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['epoch','loss','train_f1','val_single_f1','seconds'])
        for ep,perm in enumerate(order,1):
            model.eval()
            for m in t.modules(model).values(): m.train()
            losses,preds=[],[]
            for idx in torch.tensor(perm,device=device).split(32):
                opt.zero_grad(set_to_none=True)
                x,y=train[0][idx],train[1][idx]
                z=logits(model,x,y,arm)
                prob=z.softmax(1)
                loss=ce(z if arm.endswith('_ce') else prob,train[2][idx])
                if arm in ('agent','agent_ce','noskip'):
                    a,b=model.plasma_modal.fc4(x),model.img_modal.fc(y)
                    loss=loss+0.01*model.transformer.head_input(a,b)[2]
                loss.backward()
                opt.step()
                losses.append(loss.detach())
                preds.append(prob.detach().argmax(1))
            tf=f1_score(yt[perm],torch.cat(preds).cpu().numpy(),average='macro')
            vp=val(model,valid,arm)
            vf=f1_score(yv,vp.argmax(1),average='macro')
            loss=torch.stack(losses).mean().item()
            assert np.isfinite(loss) and np.isfinite(vp).all()
            if vf>best:
                best,epoch=vf,ep
                torch.save(model.state_dict(),dest/'best.pth')
                np.savez(dest/'val.npz',y=yv,prob=vp)
            wr.writerow([ep,loss,tf,vf,time.perf_counter()-start])
            f.flush()
            if ep%50==0: print(arm,ep,epoch,best)
    model.load_state_dict(torch.load(dest/'best.pth',weights_only=True))
    assert t.frozen_hash(model)==meta['frozen']
    np.testing.assert_array_equal(val(model,valid,arm),np.load(dest/'val.npz')['prob'])
    result=dict(epoch=epoch,val_f1=best,elapsed=time.perf_counter()-start,validation=t.report(yv,val(model,valid,arm)))
    t.save(dest/'result.json',result)
    print(arm,result)
if __name__=='__main__':
    cache=[]
    for arm in sys.argv[1:]:run(arm,cache)

