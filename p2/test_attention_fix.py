"""Run with P1 environment. Probes only validation features, never test data."""
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
import torch

from attention_fix import fix_attention

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['MPLBACKEND'] = 'Agg'
from run_ppmi import load_cells, MODE


def checked(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Unexpected hash for {path.name}')
    return path


def delta(x, y):
    return (x-y).abs().max().item()


class AttentionProbe(unittest.TestCase):
    def test_single_token(self):
        ns = load_cells()
        torch.manual_seed(11)
        model = ns['multi_modal_model'](MODE, 1500)
        old_ids = [id(p) for p in model.parameters()]
        rng = torch.get_rng_state()
        self.assertIs(fix_attention(model), model)
        self.assertEqual(old_ids, [id(p) for p in model.parameters()])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        att = model.transformer.multihead_attn
        q, k, v = torch.randn(3, 7, 1, 50)
        out, weights = att(q, k, v, average_attn_weights=False)
        self.assertEqual(weights.shape, (7, 2, 1, 1))
        self.assertTrue(torch.equal(weights, torch.ones_like(weights)))
        other, _ = att(q+1, k-2, v)
        torch.testing.assert_close(out, other, atol=1e-6, rtol=0)
        out.square().sum().backward()
        grads = [g.abs().max().item() for g in att.in_proj_weight.grad.chunk(3)]
        self.assertEqual(grads[:2], [0, 0])
        self.assertGreater(grads[2], 0)
        print('single_token max_abs_grad Q K V', grads)

    @torch.inference_mode()
    def probe(self, name):
        run = ROOT/'runs'/name
        info = json.loads((run/'metrics.json').read_text())
        pre = info['config'].get('pretrain')
        if pre:
            folder = ROOT/'runs'/pre
            for key in ('MRI', 'Transcriptomics'):
                checked(folder/f'{key}.pth', json.loads((folder/f'{key}.json').read_text())['sha256'])
        ns = load_cells(pre)
        model = ns['multi_modal_model_OGM' if pre else 'multi_modal_model'](MODE, 1500)
        checkpoint, = (run/'testmodels').glob('*.pth')
        state = torch.load(checked(checkpoint, info['sha256']), weights_only=True, map_location='cpu')
        model.load_state_dict(state, strict=True)
        device = ns['device']
        model.to(device).eval()
        folder = ROOT/'processed_data/PPMI/overlap'
        hashes = json.loads((run/'inputs.json').read_text())
        def read(filename):
            return checked(folder/filename, hashes[filename])
        trans = pd.read_csv(read('X_val_transpot.csv'))
        img = pd.read_pickle(read('X_val_img.pkl'))
        self.assertTrue(np.array_equal(trans['PATNO Visit'], img['PATNO Visit']))
        x = torch.tensor(trans.drop(columns=['PATNO Visit']).values, dtype=torch.float32, device=device)
        y = torch.tensor(np.stack(img.iloc[:, 0]), dtype=torch.float32, device=device)
        self.assertEqual(x.shape, (44, 1500))
        self.assertEqual(y.shape, (44, 3, 72, 72))

        # Isolate encoder rounding by comparing each encoder between batch shapes.
        cached = []
        for key, layer, data in [('RNA', model.plasma_modal, x), ('MRI', model.img_modal, y)]:
            full = layer(data)
            one = torch.cat([layer(t[None]) for t in data])
            cached.append(one)
            print(key, 'max feature delta', delta(full, one))
        if os.environ.get('PROBE_CACHED') == '1':
            # Replace encoders with their fixed singleton output.
            x, y = cached
            model.plasma_modal.forward = lambda a: a
            model.img_modal.forward = lambda b: b
            print('Testing cached singleton embeddings')
        elif os.environ.get('PROBE_FP32') != '1':
            model.double()
            x, y = x.double(), y.double()

        def forward(a, b):
            return model(a, b)[2]
        def chunks(n):
            return torch.cat([forward(a, b) for a, b in zip(x.split(n), y.split(n))])
        def peers():
            # Each target remains unchanged; all six companions advance seven positions.
            idx = (torch.arange(len(x))[:, None] + torch.arange(7)) % len(x)
            def target(ids):
                return torch.stack([forward(x[row], y[row])[0] for row in ids])
            swapped = idx.clone()
            swapped[:, 1:] = (idx[:, 1:]+7) % len(x)
            return target(idx), target(swapped)

        old = forward(x, y)
        reference = chunks(1)
        orig_peer = delta(*peers())
        self.assertGreater(orig_peer, 1e-5)
        fix_attention(model)
        model.load_state_dict(state, strict=True)
        self.assertTrue(model.transformer.multihead_attn.batch_first)
        batch = forward(x, y)
        perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(11))
        first, second = peers()
        trials = dict(original_single=reference, single=chunks(1), batch7=chunks(7),
                      batch32=chunks(32), permutation=forward(x[perm], y[perm])[perm.argsort()],
                      peer_a=first, peer_b=second)
        report = dict(run=name,dtype=str(x.dtype), sha256=info['sha256'], n=len(x), device=str(device),
                      original_batch_vs_single=delta(old, reference), original_peer=orig_peer,
                      corrected_peer=delta(first, second),
                      corrected_vs={k:delta(batch, t) for k,t in trials.items()})
        print(json.dumps(report))
        self.assertLessEqual(delta(first, second), 1e-5)
        for t in trials.values():
            torch.testing.assert_close(batch, t, atol=1e-5, rtol=0)
            self.assertTrue(torch.equal(batch.argmax(1), t.argmax(1)))

    def test_ppmi11(self):
        self.probe('ppmi11')

    def test_ogm11(self):
        self.probe('ogm11')


if __name__ == '__main__':
    print('initial settings',torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    print(torch.__version__, 'cuDNN TF32:',torch.backends.cudnn.allow_tf32)
    unittest.main(verbosity=2)





