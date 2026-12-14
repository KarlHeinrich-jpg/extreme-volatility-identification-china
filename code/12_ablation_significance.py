"""Paired block-bootstrap tests for ablation and one-day-ahead AUC differences."""
import sys
sys.path.insert(0, "code")
import importlib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
m = importlib.import_module("04_final_models")
G = m.feat_mod.FEATURE_GROUPS
RNG = np.random.default_rng(20261212)
BLOCK, REPS = 20, 2000

def block_idx(n):
    nb = int(np.ceil(n / BLOCK))
    starts = RNG.integers(0, n, nb)
    return np.concatenate([(s + np.arange(BLOCK)) % n for s in starts])[:n]

def f1d(y, P):
    pred = P.argmax(1)
    return f1_score(y == 2, pred == 2, zero_division=0)

def aucd(y, P):
    if 0 < (y == 2).sum() < len(y):
        return roc_auc_score((y == 2).astype(int), P[:, 2])
    return np.nan

configs = {
    "Full": m.MAIN_FEATURES,
    "minus_jump": [c for c in m.MAIN_FEATURES if c not in G["jump"]],
    "minus_rough": [c for c in m.MAIN_FEATURES if c not in G["rough"]],
    "definition_free": [c for c in m.MAIN_FEATURES if c not in
                        ["rv5", "jump_share_20", "jump_count_20", "jump25",
                         "jump40", "rvol5", "rv_ratio_5_20"]],
}
probs = {}
for name, cols in configs.items():
    pp = m.run("cls", cols=cols, models=["lgbm"], save=False)
    probs[name] = (pp["y"].astype(int).values,
                   pp[["plgbm_0", "plgbm_1", "plgbm_2"]].values)

y0, P0 = probs["Full"]
rows = []
for name in ["minus_jump", "minus_rough", "definition_free"]:
    y1, P1 = probs[name]
    for metric, fn in [("f1_diffusion", f1d), ("auc_diffusion", aucd)]:
        v = []
        for _ in range(REPS):
            bi = block_idx(len(y0))
            a, b = fn(y0[bi], P0[bi]), fn(y1[bi], P1[bi])
            if not (np.isnan(a) or np.isnan(b)):
                v.append(a - b)
        v = np.asarray(v)
        rows.append({"comparison": f"Full - {name}", "metric": metric,
                     "diff": v.mean(), "ci_low": np.percentile(v, 2.5),
                     "ci_high": np.percentile(v, 97.5),
                     "p_boot": 2 * min((v <= 0).mean(), (v >= 0).mean())})
out = pd.DataFrame(rows)
out.to_csv("output/significance_ablation_bootstrap.csv", index=False,
           encoding="utf-8-sig")
print(out.round(4).to_string(index=False))

# one-day-ahead AUC differences
p1 = pd.read_csv("output/mc_predictions_cls_next1.csv", parse_dates=["date"]).set_index("date")
def get(model):
    s = p1[p1.model == model].sort_index()
    return (s["y"].astype(int).values,
            s[[f"p{model}_0", f"p{model}_1", f"p{model}_2"]].values, s.index)
yl, Pl, il = get("lgbm")
yr, Pr, ir = get("rule")
common = il.intersection(ir)
yc = pd.Series(yl, index=il).loc[common].values
Plc = Pl[np.isin(il, common)]
Prc = Pr[np.isin(ir, common)]
rows = []
for k, name in [(1, "auc_jump"), (2, "auc_diffusion")]:
    v = []
    for _ in range(REPS):
        bi = block_idx(len(yc))
        yy = yc[bi]
        if 0 < (yy == k).sum() < len(yy):
            v.append(roc_auc_score((yy == k).astype(int), Plc[bi, k]) -
                     roc_auc_score((yy == k).astype(int), Prc[bi, k]))
    v = np.asarray(v)
    rows.append({"metric": name, "diff_lgbm_minus_persistence": v.mean(),
                 "ci_low": np.percentile(v, 2.5), "ci_high": np.percentile(v, 97.5),
                 "p_boot": 2 * min((v <= 0).mean(), (v >= 0).mean())})
print("\nOne-day-ahead AUC differences:")
print(pd.DataFrame(rows).round(4).to_string(index=False))
pd.DataFrame(rows).to_csv("output/significance_next1_auc.csv", index=False,
                          encoding="utf-8-sig")
