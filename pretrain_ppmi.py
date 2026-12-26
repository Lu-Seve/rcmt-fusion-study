"""Paired-only pretraining using the upstream single-branch class cells."""
import argparse, hashlib, json, time
import numpy as np
import torch
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import TensorDataset, DataLoader
from run_ppmi import ROOT, load_cells

SPECS={
 'Transcriptomics':('transpot',6,'C26A436A73B828D74BFF077114970E4571726A5EB5162555F9E826138B74425E',30,1000,1e-4,146),
 'MRI':('2D_3slice',7,'FF45DC06966F3A944FF3F37415CD181FB52E0997868055DBCFC69DEEE117EDBC',32,100,1e-5,22),
}

def pretrain(modality,dest):
    start=time.perf_counter()
    name,index,digest,batch,epochs,lr,seed=SPECS[modality]
    path=ROOT/f'upstream/drawing/PPMI/evaluation_{name}.ipynb'
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest().upper()==digest
    ns=load_cells()
    exec(compile(''.join(json.loads(raw)['cells'][index]['source']),str(path),'exec'),ns)
    ns['set_random_seed'](seed)
    device=ns['device']
    torch.cuda.reset_peak_memory_stats()
    data=ROOT/'processed_data/PPMI/overlap'
    def dataset(split):
        labels=pd.read_csv(data/f'y_{split}.csv').label.values
        x=ns['make_img'](data/f'X_{split}_img.pkl') if modality=='MRI' else pd.read_csv(data/f'X_{split}_transpot.csv').values[:,1:].astype('float32')
        return TensorDataset(torch.tensor(x,dtype=torch.float32,device=device),torch.tensor(labels,dtype=torch.long,device=device))
    train=dataset('train')
    val=dataset('val')
    train_loader=DataLoader(train,batch_size=batch,shuffle=True)
    val_loader=DataLoader(val,batch_size=batch,shuffle=False)
    y=train.tensors[1].cpu().numpy()
    weights=compute_class_weight('balanced',classes=np.arange(4),y=y)
    loss_fn=torch.nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32,device=device))
    model=ns['new_AttentionMultiScaleCNN'](num_classes=4) if modality=='MRI' else ns['NeuralNetwork'](train.tensors[0].size(1),num_classes=4)
    model.to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    best=-1
    checkpoint=dest/f'{modality}.pth'
    for epoch in range(1,epochs+1):
        model.train()
        losses=[]
        for x,y in train_loader:
            optimizer.zero_grad()
            loss=loss_fn(model(x),y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        assert np.isfinite(losses).all()
        model.eval()
        with torch.no_grad():
            pred=torch.cat([model(x).argmax(1) for x,_ in val_loader]).cpu().numpy()
        score=f1_score(val.tensors[1].cpu().numpy(),pred,average='macro')
        if score>best:
            best,best_epoch=score,epoch
            torch.save(model.state_dict(),checkpoint)
        print(modality,epoch,np.mean(losses),score,best,time.perf_counter()-start,flush=True)
    info=dict(seed=seed,epochs=epochs,batch=batch,lr=lr,best_epoch=best_epoch,val_f1=best,
              seconds=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,
              sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    model.load_state_dict(torch.load(checkpoint,weights_only=True),strict=True)
    model.eval()
    with torch.no_grad():
        pred=torch.cat([model(x).argmax(1) for x,_ in val_loader]).cpu().numpy()
    assert np.isclose(f1_score(val.tensors[1].cpu().numpy(),pred,average='macro'),best)
    info['verified_after_reload']=True
    (dest/f'{modality}.json').write_text(json.dumps(info,indent=2))
    print(info)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run')
    args=parser.parse_args()
    assert args.run.isidentifier()
    dest=ROOT/'runs'/args.run
    dest.mkdir(exist_ok=False)
    data=ROOT/'processed_data/PPMI/overlap'
    inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in data.iterdir()
            if p.suffix in ('.csv','.pkl') and ('_train' in p.name or '_val' in p.name)}
    assert len(inputs)==6
    (dest/'inputs.json').write_text(json.dumps(inputs,indent=2))
    for modality in SPECS:
        pretrain(modality,dest)
