import sys,json
from pathlib import Path
import numpy as np
import torch
import train_agent as f
from multi_agent import MultiAgentFusion
root=f.P2
results=[]
for arm in ['orig','fixed','agent']:
 d=root/f'frozen_{arm}11'; ns=f.load_cells(); ns['set_random_seed'](11)
 m=f.build(ns,arm,ns['device']);m.load_state_dict(torch.load(d/'best.pth',weights_only=True));m.eval()
 batch=f.cohort('test',ns,ns['device']);x,y,l=f.encode(m,batch)
 for name,available in [('both',[True,True]),('no_mri',[True,False]),('no_rna',[False,True])]:
  out=[]
  with torch.no_grad():
   for a,b in zip(x.split(1),y.split(1)):
    p=m.plasma_modal.fc4(a);q=m.img_modal.fc(b)
    mask=torch.tensor([available],device=p.device)
    p=p if available[0] else torch.zeros_like(p);q=q if available[1] else torch.zeros_like(q)
    if arm=='agent': merged,_,_=m.transformer.head_input(p,q,mask)
    else:
     u,v=m.transformer(p,q,layer_num=1);merged=torch.cat((p,q,u,v),dim=1)
    out.append(m.mlp2(merged).softmax(1))
  probs=torch.cat(out).cpu().numpy()
  r=f.report(l.cpu().numpy(),probs)
  results.append(dict(arm=arm,mask=name,**r))
  np.savez(d/f'internal_{name}.npz',score=probs,label=l.cpu().numpy())
f.save(root/'missing.json',results)
print([(r['arm'],r['mask'],r['report']['macro avg']['f1-score'],r['macro_auc']) for r in results])
