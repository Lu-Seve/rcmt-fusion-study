"""P2 checkpoint probes. No optimizer or test split."""
from pathlib import Path
import sys,json
import torch
from sklearn.metrics import f1_score
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'p2'))
import train_agent as t
torch.set_num_threads(2)
ns=t.load_cells()
ns['set_random_seed'](11)
model=t.build(ns,'agent','cpu')
path=t.P2/'frozen_agent11'/'best.pth'
model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
model.eval()
router=model.transformer
stats={'sha256':t.sha(path)}
for split in ['train','val']:
    x,y,labels=t.encode(model,t.cohort(split,ns,'cpu'))
    a,b=model.plasma_modal.fc4(x),model.img_modal.fc(y)
    za,zb,w,mask=router.evidence(a,b)
    skip=torch.cat([a,b],1)
    def weighted(g):
        return torch.cat([za*g[:,:1],zb*g[:,1:]],1)
    fusion=weighted(w)
    def pred(s,f):
        return model.mlp2(torch.cat([s,f],1)).softmax(1)
    base=pred(skip,fusion)
    if split=='train':
        average=w.mean(0,keepdim=True).detach()
        weights=len(labels)/(4*torch.bincount(labels))
    loss=torch.nn.functional.cross_entropy(base,labels,weight=weights)
    def norm(l,params):
        return torch.stack([v.norm() for v in torch.autograd.grad(l,params,retain_graph=True)]).norm().item()
    def metrics(p):
        return dict(f1=f1_score(labels,p.argmax(1),average='macro'),flips=int((p.argmax(1)!=base.argmax(1)).sum()),tv=float((p-base).detach().abs().sum(1).mean()/2))
    probes={'base':base,'mean':pred(skip,weighted(average)),'equal':pred(skip,weighted(torch.full_like(w,0.5))),
            'skip_only':pred(skip,fusion*0),'fusion_only':pred(skip*0,fusion),
            'reverse_gate':pred(skip,weighted(w.flip(0)))}
    row=dict(n=len(w),rna_mean=w[:,0].mean().item(),rna_std=w[:,0].std().item(),rna_quantiles=torch.quantile(w[:,0],torch.tensor([0.,.05,.5,.95,1.])).tolist(),
             extreme=int((w>.95).sum()),skip_fusion_norm_ratio=(skip.norm()/fusion.norm()).item(),
             skip_fusion_cos=torch.nn.functional.cosine_similarity(skip,fusion).mean().item(),
             probes={k:metrics(v) for k,v in probes.items()},
             grad={k:norm(loss,v) for k,v in [('skip',skip),('fusion',fusion),('router',list(router.router.parameters())),('adapters',list(router.adapters.parameters()))]})
    row['grad']['router_reg']=norm(0.01*router.balance_loss(w,mask),list(router.router.parameters()))
    stats[split]=row
print(json.dumps(stats,indent=2))
(HERE/'results.json').write_text(json.dumps(stats,indent=2))
