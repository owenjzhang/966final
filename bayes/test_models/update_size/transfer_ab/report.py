"""Join held-out losses and estimates for the 30 people in one table."""
import json,csv
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
D=HERE/"individual"
r=json.loads((D/"results.json").read_text())
z=np.load(D/"heldout.npz")
with (D/"all.csv").open() as fp: rows=list(csv.DictReader(fp))
for i,row in enumerate(rows):
    p=r["people"][i]
    assert row["id"]==p["id"]==z["ids"][i]
    for key in ("free","equal","unity"):
        row["heldout_loss_"+key]=float(-z[key][i].mean())
    row["heldout_gain_AB_over_C"]=row["heldout_loss_equal"]-row["heldout_loss_free"]
    row["heldout_gain_AB_over_unity"]=row["heldout_loss_unity"]-row["heldout_loss_free"]
    for k,cue in (("a","over"),("b","under")):
        valid=[f["models"]["free"][k] for f in p["folds"] if f[cue]>0]
        row["median_fold_"+k.upper()]=float(np.median(valid)) if valid else ""
    row["median_fold_C"]=float(np.median([f["models"]["equal"]["a"] for f in p["folds"]]))
with (D/"participants.csv").open("w",newline="") as fp:
    writer=csv.DictWriter(fp,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
print(r["means"],r["descriptive"])
for k,v in r["contrasts"].items():print(k,v["mean"],v["ci95"],v["p"],v["improved"])
