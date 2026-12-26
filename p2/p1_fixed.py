"""P1 protocol, original scripts, single attention-axis change and isolated output paths."""
import sys
from pathlib import Path
P2=Path(__file__).resolve().parent
sys.path.insert(0,str(P2.parent))
from run_ppmi import load_cells
from attention_fix import fix_attention

def fixed_cells(pretrain=None):
    assert pretrain is None
    ns=load_cells()
    upstream=ns['multi_modal_model']
    def create(*args,**kw):
        return fix_attention(upstream(*args,**kw))
    import types
    ns=ns.copy()
    ns['multi_modal_model']=create
    ns['train']=types.FunctionType(ns['train'].__code__,ns)
    return ns

if __name__=='__main__':
    key=sys.argv.pop(1)
    assert key in ('run','evaluate','audit')
    path=P2.parent/f'{key}_ppmi.py'
    src=path.read_text(encoding='utf-8').split("if __name__==")[0]
    src=src.replace("ROOT/'runs'","ROOT/'p2'").replace("ROOT/'logs'","ROOT/'p2/logs'").replace("base/'runs'","base/'p2'")
    ns={'__file__':str(path)}
    exec(compile(src,str(path),'exec'),ns)
    ns['load_cells']=fixed_cells
    if key=='run':
        ns['main']()
    else:
        assert sys.argv[1].isidentifier()
        ns[key](sys.argv[1])

