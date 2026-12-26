"""Run reviewed, unmodified PPMI cells with a separate output directory."""
import argparse, hashlib, json, os, platform, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NB = ROOT/'upstream/new_test/PPMI/evaluation_aligned_balanced_OGM_new_729.ipynb'
MODE = 'MM_Tansformer'
DIGEST = '28E4BC0C82F9DF07A7B4A8FAFBE6AF47B7E25053F5EDE9AE47B3ED0FA24D80E6'

def load_cells(pretrain=None):
    raw = NB.read_bytes()
    assert hashlib.sha256(raw).hexdigest().upper() == DIGEST
    ns = {}
    for i, cell in enumerate(json.loads(raw)['cells'][:18]):
        assert cell['cell_type'] == 'code'
        code=''.join(cell['source'])
        if pretrain and i==16:
            assert pretrain.isidentifier()
            for modality,name in [('Transcriptomics','best_146'),('MRI','best_22')]:
                source=f'../../models/PPMI/{modality}/{name}.pth'
                target=ROOT/'runs'/pretrain/f'{modality}.pth'
                assert source in code and target.exists()
                code=code.replace(source,target.as_posix())
        if pretrain and i==17:
            marker='                loss = criterion(outputs, labels) + beta * loss_transcriptomics + lam * loss_img'
            assert code.count(marker)==1
            code=code.replace(marker,marker+'\n                monitor(epoch,ratio_transpot,ratio_img,beta,lam,loss)')
        exec(compile(code, f'{NB}#{i}', 'exec'), ns)
    return ns

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run_id')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--epochs',type=int,default=250)
    parser.add_argument('--seed',type=int,default=11)
    parser.add_argument('--pretrain',help='Self-trained weights directory ID enables official OGM path')
    args=parser.parse_args()
    assert args.run_id.isidentifier()
    dest=ROOT/'runs'/args.run_id
    dest.mkdir(parents=True,exist_ok=False)
    os.chdir(dest)
    Path('testmodels').mkdir()
    os.environ['MPLBACKEND']='Agg'
    print(time.ctime(),sys.version,platform.platform(),args,DIGEST)
    ns=load_cells(args.pretrain)
    import torch, sklearn, pandas as pd, numpy as np, scipy, torchvision
    from sklearn.metrics import confusion_matrix, roc_auc_score
    print(torch.__version__, torchvision.__version__, torch.version.cuda, torch.cuda.get_device_name(),
          np.__version__,pd.__version__,sklearn.__version__,scipy.__version__)
    device=ns['device']
    ns['set_random_seed'](args.seed)
    ogm=bool(args.pretrain)
    modelclass=ns['multi_modal_model_OGM' if ogm else 'multi_modal_model']
    if args.smoke:
        print('SYNTHETIC input only')
        model=modelclass(MODE,1500).to(device)
        x=torch.randn(32,1500,device=device)
        y=torch.randn(32,3,72,72,device=device)
        opt=torch.optim.Adam(model.parameters(),lr=1e-5)
        p,q,out,r=model(x,y)
        loss=torch.nn.functional.cross_entropy(out,torch.arange(32,device=device)%4)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(model.transformer.multihead_attn.in_proj_weight.grad).all()
        opt.step()
        print('shapes',p.shape,q.shape,out.shape,r.shape,'loss',loss.item())
    else:
        data=ROOT/'processed_data/PPMI/overlap'
        files=sorted([p for p in data.iterdir() if p.suffix in ('.csv','.pkl')])
        manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        Path('inputs.json').write_text(json.dumps(manifest,indent=2))
        # Add wall times without modifying model operations or checkpoint selection.
        intervals=[]
        def log_epoch(*items,**kwargs):
            if items and str(items[0]).startswith('Epoch ') and 'train Loss' in str(items[0]):
                intervals.append(time.perf_counter()-start)
            print(*items, **kwargs)
        ns['print']=log_epoch
        diagnostics=[]
        def monitor(epoch,trans,img,beta,lam,loss):
            vals=[float(v) for v in (trans,img,beta,lam,loss)]
            diagnostics.append([epoch+1,*vals])
            if not np.isfinite(vals[2:]).all():
                print('Nonfinite coefficients or loss',epoch+1,vals)
                raise FloatingPointError(vals)
        ns['monitor']=monitor
        start=time.perf_counter()
        report,_,_,_,_,auc=ns['train'](MODE,ogm,32,args.epochs,1e-5,args.seed,0.2 if ogm else 0)
        elapsed=time.perf_counter()-start
        if diagnostics:
            np.savetxt('ogm_batches.csv',diagnostics,delimiter=',',header='epoch,ratio_trans,ratio_img,beta,lam,loss',comments='')
        Path('epoch_seconds_cumulative.json').write_text(json.dumps(intervals))
        peak=torch.cuda.max_memory_allocated()/2**20
        df=pd.read_csv(data/'X_test_transpot.csv').drop(columns=['PATNO Visit'])
        x=torch.tensor(df.values,dtype=torch.float32,device=device)
        y=torch.tensor(ns['make_img'](data/'X_test_img.pkl'),dtype=torch.float32,device=device)
        labels=pd.read_csv(data/'y_test.csv').drop(columns=['PATNO Visit']).values.astype(int).ravel()
        model=modelclass(MODE,x.size(1)).to(device)
        prefix=MODE+'_OGM_0.2' if ogm else MODE
        ckpt=Path('testmodels')/f'{prefix}_best_{args.seed}.pth'
        model.load_state_dict(torch.load(ckpt,weights_only=True))
        model.eval()
        with torch.no_grad():
            probs=model(x,y)[2].cpu().numpy()
        pred=probs.argmax(axis=1)
        np.savez('internal_predictions.npz',label=labels,probs=probs)
        assert np.isclose(roc_auc_score(labels,probs,multi_class='ovr'),auc)
        summary=dict(config=vars(args),report=report,macro_ovr_auc=auc,seconds=elapsed,peak_MiB=peak,
                     confusion=confusion_matrix(labels,pred).tolist(),sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest())
        Path('metrics.json').write_text(json.dumps(summary,indent=2))
        print(summary)
    model.eval()
    with torch.no_grad():
        full=model(x,y)[2]
        alone=model(x[:1],y[:1])[2]
        print('first sample max |delta p| full vs singleton', (full[:1]-alone).abs().max().item())
        print('parameters',sum(p.numel() for p in model.parameters()),'fusion',sum(p.numel() for p in model.transformer.parameters()))
    print(time.ctime(),'OK')
if __name__=='__main__':
    main()
