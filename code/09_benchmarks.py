import sys
sys.path.insert(0, "code")
import importlib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

m = importlib.import_module("04_final_models")

SETS = {
    "RV only": ["rv5", "rv20"],
    "RV + QVIX": ["rv5", "rv20", "qvix_pct"],
    "RV + QVIX + jump share": ["rv5", "rv20", "qvix_pct", "jump_share_20"],
    "RV + QVIX + jump + H": ["rv5", "rv20", "qvix_pct", "jump_share_20", "H"],
}

rows = []
for name, cols in SETS.items():
    df = m.load_states("cls")
    preds = []
    for year in m.TEST_YEARS:
        fit, val, test = m.split_year_mc(df, year, "cls")
        imp = SimpleImputer(strategy="median")
        sc = StandardScaler()
        Xf = sc.fit_transform(imp.fit_transform(fit[cols]))
        Xt = sc.transform(imp.transform(test[cols]))
        clf = LogisticRegression(C=0.10, class_weight="balanced", max_iter=4000)
        clf.fit(Xf, fit.cls.astype(int))
        P = clf.predict_proba(Xt)
        full = np.zeros((len(Xt), 3))
        for j, c in enumerate(clf.classes_):
            full[:, int(c)] = P[:, j]
        preds.append(pd.DataFrame({
            "y": test.cls.astype(int).values,
            "p0": full[:, 0], "p1": full[:, 1], "p2": full[:, 2],
        }))
    pr = pd.concat(preds)
    met = m.mc_metrics(pr.y.values, pr[["p0", "p1", "p2"]].values)
    met["model"] = name
    rows.append(met)
    print(name, {k: round(met[k], 3) for k in
                 ["macro_f1", "balanced_acc", "f1_1", "f1_2", "auc_1", "auc_2"]})
pd.DataFrame(rows).to_csv("output/benchmark_logit.csv", index=False,
                          encoding="utf-8-sig")

# Binary benchmarks on the OOS sample
pred = pd.read_csv("output/mc_predictions_cls.csv", parse_dates=["date"]).set_index("date")
pred = pred[pred.model == "lgbm"].sort_index()
y = (pred["y"].astype(int) > 0).astype(int).values
p_model = (pred["plgbm_1"] + pred["plgbm_2"]).values
feats = pd.read_csv("data/processed/features.csv", parse_dates=["date"]).set_index("date")
feats = feats.reindex(pred.index)
bench = []
for name, s in [("State model", p_model),
                ("QVIX percentile", feats["qvix_pct"].fillna(feats["qvix_pct"].median()).values),
                ("RV (5d)", feats["rv5"].fillna(feats["rv5"].median()).values),
                ("RV (20d)", feats["rv20"].fillna(feats["rv20"].median()).values),
                ("Jump share (20d)", feats["jump_share_20"].fillna(feats["jump_share_20"].median()).values)]:
    bench.append({"score": name, "auroc": roc_auc_score(y, s),
                  "aupr": average_precision_score(y, s)})
pd.DataFrame(bench).to_csv("output/benchmark_binary.csv", index=False,
                           encoding="utf-8-sig")
print(pd.DataFrame(bench).round(3).to_string(index=False))
