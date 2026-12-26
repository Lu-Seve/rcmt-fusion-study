"""Print decision contrasts after qa.py validates the same runs."""
from pathlib import Path
import pandas as pd

frame = pd.read_csv(Path(__file__).with_name("audit.csv"))
for rule, part in frame.groupby("rule"):
    print(rule)
    f1 = part.pivot(index="arm", columns="scenario", values="macro_f1")
    f1["missing_mean"] = f1[["no_mri", "no_rna"]].mean(axis=1)
    nearby = part.pivot(index="arm", columns="scenario", values="near_epoch_f1")
    nearby["missing_mean"] = nearby[["no_mri", "no_rna"]].mean(axis=1)
    print(f1)
    for a, b in [("evidence", "agent"), ("agent_drop", "agent"),
                 ("evidence_drop", "agent_drop"), ("evidence_drop", "evidence"),
                 ("evidence_drop", "equal_drop"), ("evidence_drop", "fixed_drop")]:
        print(a, b, (100*(f1.loc[a]-f1.loc[b])).round(3).to_dict(),
              "nearby", (100*(nearby.loc[a]-nearby.loc[b])).round(3).to_dict())
