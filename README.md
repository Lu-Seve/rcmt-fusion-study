# RCMT fusion study

Can a prediction change when other participants join the inference batch? We study four-class classification with paired MRI and blood RNA using [RCMT](https://github.com/ghl-cell/RCMT) and a single training seed (11).

![Research framework in Chinese](framework.png)

## Held-out results

We selected the earliest paired visit per subject, split 289 participants into 201 training, 44 validation and 44 test subjects, and selected genes on training data. With shared frozen encoders and individual inference:

| Fusion | Macro F1 | Macro OvR AUROC | Changed predictions when batched |
|---|---:|---:|---:|
| Original | .3780 | .5592 | 4/44 |
| Corrected batch axis | .3400 | .5334 | 0/44 |
| Two adapters and a router | .3306 | .5238 | 0/44 |

The axis fix restores batch independence. With a single key, attention has unit weight. The router restored independent inference but scored lower. Simulated missing modalities plus confidence, entropy and divergence features yielded a mean macro F1 of .2045 across two single-missing conditions on validation, versus .2496 for equal weights and .3023 for corrected attention with the same masks. Repeated validation reuse and small class counts limit generalization. The original split and pretrained weights were unavailable. We trained our own encoders.

## Setup and smoke tests

Run PowerShell in a fresh clone. Reference machine: Windows 11 build 22631, RTX 3070 Laptop GPU 8 GiB, driver 566.14, Python 3.10.18 and Torch 2.5.1 with CUDA 12.1. Review upstream notebook code before running it.
~~~powershell
py -3.10 -m venv .venv
$python = '.venv/Scripts/python.exe'
& $python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
& $python -m pip install -r requirements-ppmi.txt
& $python -m pip check
git clone https://github.com/ghl-cell/RCMT upstream
git -C upstream checkout 02ea3d89b6c9d4d69c6e1359ea2cdfb8c76d3f28
& $python -B p2/test_multi_agent.py
& $python -B p25/test_evidence_fusion.py
& $python -X utf8 -u smoke_pipeline.py mock_replay --epochs 2
~~~
## Authorized data

Obtain the [Zenodo archive](https://doi.org/10.5281/zenodo.24388267) under the applicable course terms. Keep participant data, checkpoints and predictions local. Only deserialize trusted files. Place SIMN-Data.zip and its metadata record.json in data/. Verify SHA-256 f7847f668287dd07954e1fdf670174cc27c35fd14700374bcb5c6884c60a1a23 before loading.

~~~powershell
New-Item -Force -ItemType Directory logs,p2/logs
& $python -X utf8 -u prepare_ppmi.py
~~~

## Training and evaluation

Keep run names as shown for downstream dependencies. The first stages evaluate accuracy, then run development ablations.
~~~powershell
& $python -X utf8 -u run_ppmi.py ppmi11 --epochs 250 --seed 11 *> logs/ppmi11.txt
& $python -X utf8 -u evaluate_ppmi.py ppmi11
& $python -X utf8 -u audit_ppmi.py ppmi11
& $python -X utf8 -u pretrain_ppmi.py paired_pre
& $python -X utf8 -u run_ppmi.py ogm11 --epochs 250 --seed 11 --pretrain paired_pre *> logs/ogm11.txt
& $python -X utf8 -u evaluate_ppmi.py ogm11
& $python -X utf8 -u audit_ppmi.py ogm11
& $python -B -X utf8 -u p2/p1_fixed.py run fixed11b *> p2/logs/fixed11b.txt
& $python -B -X utf8 -u p2/p1_fixed.py evaluate fixed11b
& $python -B -X utf8 -u p2/p1_fixed.py audit fixed11b
& $python -B p2/test_attention_fix.py
& $python -B -X utf8 -u p2/frozen.py frozen_orig11 --arm orig
& $python -B -X utf8 -u p2/frozen.py frozen_fixed11 --arm fixed
& $python -B -X utf8 -u p2/train_agent.py frozen_agent11 --arm agent
& $python -B p2/compare_frozen.py frozen_orig11 frozen_fixed11 frozen_agent11
& $python -B p2/evaluate_missing.py
& $python -B p2_diag/gate/probe.py
& $python -B -u p2_diag/train/diag.py agent nokl equal noskip agent_ce fixed_ce noskip_nokl noskip_equal
& $python -B p2_diag/train/summary.py
& $python -B p2_diag/check.py
& $python -B -u p25/train.py --tag seed11 agent fixed equal agent_drop evidence evidence_drop equal_drop fixed_drop
& $python -B p25/summarize.py --tag seed11
& $python -B p25/qa.py
& $python -B p25/qa_reload.py
~~~
## Inference benchmark
Run after training all three frozen models. Cached excludes the backbones. Raw includes both encoders and excludes disk I/O.
~~~powershell
& $python -B benchmark.py --scope cached
& $python -B benchmark.py --scope raw
~~~
