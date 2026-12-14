import sys
sys.path.insert(0, "code")
import importlib
import pandas as pd
m = importlib.import_module("04_final_models")
G = m.feat_mod.FEATURE_GROUPS
base = m.MAIN_FEATURES
sets = {
    "VJR (main)": base,
    "VJR + implied": base + [c for c in G["implied"] if c not in base],
    "VJR + liquidity": base + [c for c in G["liquidity"] if c not in base],
    "VJR + cross-market": base + [c for c in G["cross"] if c not in base],
    "VJR + macro": base + [c for c in G["macro"] if c not in base],
}
rows = []
for name, cols in sets.items():
    pred = m.run("cls", cols=cols, models=["lgbm"], save=False)
    mm = m.mc_metrics(pred.y.values, pred[["plgbm_0", "plgbm_1", "plgbm_2"]].values)
    mm["specification"] = name
    mm["n_features"] = len(cols)
    rows.append(mm)
    print(name, round(mm["macro_f1"], 3), round(mm["balanced_acc"], 3),
          round(mm["f1_2"], 3), round(mm["auc_2"], 3))
pd.DataFrame(rows).to_csv("output/feature_set_comparison.csv", index=False,
                          encoding="utf-8-sig")
