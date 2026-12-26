"""Verify the reported metrics are from the validation-selected checkpoint."""
from pathlib import Path
import json, re, csv, argparse, math
from statistics import median
from run_ppmi import ROOT

def audit(run,base=ROOT):
    output=base/'runs'/run
    text=(ROOT/'logs'/f'{run}.txt').read_text(encoding='utf-8')
    seconds=json.loads((output/'epoch_seconds_cumulative.json').read_text())
    result=json.loads((output/'metrics.json').read_text())
    diag=json.loads((output/'sensitivity.json').read_text())
    assert all(result['report'][str(i)]['support']>0 for i in range(4))
    assert all(result['report'][str(i)]['recall']==diag['whole']['report'][str(i)]['recall'] for i in range(4))
    assert all(result['confusion'][i]==diag['whole']['confusion'][i] for i in range(4))
    assert math.isclose(result['macro_ovr_auc'],diag['whole']['auc'],abs_tol=1e-6)
    pattern=r'Epoch (\d+), train Loss: ([^,]+),train acc:([^,]+),val acc:([^,]+),best acc:[^,]+,test acc:([^,]+),[^:]+:([^\r\n]+)'
    epochs=[(int(i),*map(float,values)) for i,*values in re.findall(pattern,text)]
    assert len(epochs)==len(seconds)==result['config']['epochs']
    assert all(math.isfinite(value) for row in epochs for value in row[:-1])
    assert [row[0] for row in epochs]==list(range(1,len(epochs)+1))
    best=max(epochs,key=lambda row:row[3])
    assert best[0]==int(re.findall(r'Epoch (\d+) get best modal',text)[-1])
    assert math.isclose(best[4],result['report']['macro avg']['f1-score'],abs_tol=1e-6)
    with (output/'epochs.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['epoch','loss','train_f1','val_f1','test_f1','diagnostic_ratio','cumulative_s'])
        for row,t in zip(epochs,seconds):
            writer.writerow([*row,t])
    summary=dict(best_epoch=best[0],best_val_macro_f1=best[3],
                 nonfinite_diagnostic_ratio_epochs=sum(not math.isfinite(r[-1]) for r in epochs),
                 first_epoch_including_load_s=seconds[0],median_subsequent_epoch_s=median([b-a for a,b in zip(seconds,seconds[1:])]),
                 post_epoch_s=result['seconds']-seconds[-1],training_function_wall_s=result['seconds'],
                 test_macro_f1=best[4],whole_auc=diag['whole']['auc'],single_auc=diag['single']['auc'],
                 single_macro_f1=diag['single']['report']['macro avg']['f1-score'],changed=diag['changed'])
    if result['config'].get('pretrain'):
        pre=base/'runs'/result['config']['pretrain']
        manifest=json.loads((output/'inputs.json').read_text())
        assert all(manifest[k]==v for k,v in json.loads((pre/'inputs.json').read_text()).items())
        with (output/'ogm_batches.csv').open() as stream:
            rows=list(csv.DictReader(stream))
        assert all(math.isfinite(float(r[k])) for r in rows for k in ('beta','lam','loss'))
        count=lambda key,fn:sum(fn(float(r[key])) for r in rows)
        summary['ogm']=dict(batches=len(rows),zero_over_zero=count('ratio_trans',math.isnan),
                            inf_trans=count('ratio_trans',math.isinf),inf_img=count('ratio_img',math.isinf),
                            nonfinite_coefficients_or_loss=0)
    (output/'audit.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--mock',action='store_true')
    args=p.parse_args()
    assert args.run.isidentifier()
    audit(args.run,ROOT/'smoke_fixture' if args.mock else ROOT)
