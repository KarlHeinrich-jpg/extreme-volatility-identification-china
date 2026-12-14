"""Bootstrap confidence intervals and Diebold-Mariano tests."""
import sys
sys.path.insert(0, "code")
import importlib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             f1_score, log_loss, recall_score, roc_auc_score)
m = importlib.import_module("04_final_models")

RNG = np.random.default_rng(20261211)
BLOCK = 20
REPS = 2000


def block_indices(n, block=BLOCK, rng=RNG):
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, n_blocks)
    idx = np.concatenate([(s + np.arange(block)) % n for s in starts])[:n]
    return idx


def macro_f1_fixed(y, pred):
    return f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)


def balanced_acc_fixed(y, pred):
    return recall_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)


def metrics_from_probs(y, P):
    pred = P.argmax(1)
    out = {
        "macro_f1": macro_f1_fixed(y, pred),
        "balanced_acc": balanced_acc_fixed(y, pred),
        "brier_binary": brier_score_loss((y > 0).astype(int), P[:, 1] + P[:, 2]),
    }
    for k, name in [(1, "auc_jump"), (2, "auc_diff")]:
        if 0 < (y == k).sum() < len(y):
            out[name] = roc_auc_score((y == k).astype(int), P[:, k])
        else:
            out[name] = np.nan
    return out


def dm_test(loss1, loss2, h=5):
    d = np.asarray(loss1) - np.asarray(loss2)
    n = len(d)
    mean_d = d.mean()
    gamma0 = np.var(d, ddof=1)
    s = gamma0
    for lag in range(1, h):
        gamma = np.cov(d[lag:], d[:-lag], ddof=1)[0, 1]
        s += 2 * (1 - lag / h) * gamma
    stat = mean_d / np.sqrt(max(s, 1e-12) / n)
    p = 2 * (1 - norm.cdf(abs(stat)))
    return mean_d, stat, p


def loss_mc(y, P):
    return -np.log(np.clip(P[np.arange(len(y)), y.astype(int)], 1e-12, 1))


def loss_bin(y, P):
    return ((y > 0).astype(float) - (P[:, 1] + P[:, 2])) ** 2


def load_model_probs(pred, model):
    cols = [f"p{model}_0", f"p{model}_1", f"p{model}_2"]
    sub = pred[pred.model == model].sort_index()
    return sub["y"].astype(int).values, sub[cols].values, sub.index


def main():
    pred = pd.read_csv("output/mc_predictions_cls.csv", parse_dates=["date"]).set_index("date")
    y, P, idx = load_model_probs(pred, "lgbm")

    # --- absolute metric CIs for LGBM ---
    boot = {k: [] for k in ["macro_f1", "balanced_acc", "auc_jump", "auc_diff",
                            "brier_binary"]}
    for _ in range(REPS):
        bi = block_indices(len(y))
        met = metrics_from_probs(y[bi], P[bi])
        for k in boot:
            if not np.isnan(met[k]):
                boot[k].append(met[k])
    ci = pd.DataFrame({
        "metric": list(boot),
        "estimate": [metrics_from_probs(y, P)[k] for k in boot],
        "ci_low": [np.percentile(v, 2.5) for v in boot.values()],
        "ci_high": [np.percentile(v, 97.5) for v in boot.values()],
    })
    ci.to_csv("output/significance_lgbm_ci.csv", index=False, encoding="utf-8-sig")
    print("=== LGBM metric CIs ===")
    print(ci.round(3).to_string(index=False))

    # --- DM tests: LGBM vs benchmarks ---
    rows = []
    for model in ["rf", "logit_small", "logit_full", "ensemble", "rule"]:
        try:
            y2, P2, idx2 = load_model_probs(pred, model)
        except KeyError:
            continue
        common = idx.intersection(idx2)
        yc = pd.Series(y2, index=idx2).loc[common].astype(int).values
        P1 = P[np.isin(idx, common)]
        P2c = P2[np.isin(idx2, common)]
        d_bin, s_bin, p_bin = dm_test(loss_bin(yc, P1), loss_bin(yc, P2c))
        d_mc, s_mc, p_mc = dm_test(loss_mc(yc, P1), loss_mc(yc, P2c))
        rows.append({"comparison": f"LGBM vs {model}",
                     "d_binary_brier": d_bin, "p_binary": p_bin,
                     "d_multiclass_logloss": d_mc, "p_multiclass": p_mc})
    dm = pd.DataFrame(rows)
    dm.to_csv("output/significance_dm_benchmarks.csv", index=False, encoding="utf-8-sig")
    print("\n=== DM: LGBM vs benchmarks (negative = LGBM better) ===")
    print(dm.round(4).to_string(index=False))

    # --- paired bootstrap differences for AUC ---
    rows = []
    for model in ["rf", "logit_small", "ensemble"]:
        y2, P2, idx2 = load_model_probs(pred, model)
        common = idx.intersection(idx2)
        yc = pd.Series(y2, index=idx2).loc[common].astype(int).values
        P1 = P[np.isin(idx, common)]
        P2c = P2[np.isin(idx2, common)]
        diffs = {k: [] for k in ["auc_jump", "auc_diff", "macro_f1"]}
        for _ in range(REPS):
            bi = block_indices(len(yc))
            m1 = metrics_from_probs(yc[bi], P1[bi])
            m2 = metrics_from_probs(yc[bi], P2c[bi])
            for k in diffs:
                if not (np.isnan(m1[k]) or np.isnan(m2[k])):
                    diffs[k].append(m1[k] - m2[k])
        for k, v in diffs.items():
            v = np.asarray(v)
            rows.append({"comparison": f"LGBM - {model}", "metric": k,
                         "diff": np.mean(v),
                         "ci_low": np.percentile(v, 2.5),
                         "ci_high": np.percentile(v, 97.5),
                         "p_boot": 2 * min((v <= 0).mean(), (v >= 0).mean())})
    bd = pd.DataFrame(rows)
    bd.to_csv("output/significance_bootstrap_diffs.csv", index=False,
              encoding="utf-8-sig")
    print("\n=== Paired bootstrap: LGBM minus benchmark ===")
    print(bd.round(4).to_string(index=False))

    # --- binary stress model vs QVIX ---
    feats = pd.read_csv("data/processed/features.csv", parse_dates=["date"]).set_index("date")
    feats = feats.reindex(idx)
    # y, P and idx already correspond to the LGBM model
    p_model = P[:, 1] + P[:, 2]
    p_qvix = feats["qvix_pct"].fillna(feats["qvix_pct"].median()).values
    rows = []
    for name, s in [("model", p_model), ("qvix", p_qvix)]:
        rows.append({"score": name, "auroc": roc_auc_score((y > 0).astype(int), s),
                     "aupr": average_precision_score((y > 0).astype(int), s)})
    # paired bootstrap AUC difference
    v = []
    for _ in range(REPS):
        bi = block_indices(len(y))
        yy = (y[bi] > 0).astype(int)
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        v.append(roc_auc_score(yy, p_model[bi]) - roc_auc_score(yy, p_qvix[bi]))
    v = np.asarray(v)
    rows.append({"score": "model - qvix", "auroc": np.mean(v),
                 "aupr": np.nan, "p_value": 2 * min((v <= 0).mean(), (v >= 0).mean())})
    print("\n=== Binary stress: model vs QVIX ===")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    # --- ablation comparisons ---
    G = m.feat_mod.FEATURE_GROUPS
    configs = {
        "Full": m.MAIN_FEATURES,
        "minus_jump": [c for c in m.MAIN_FEATURES if c not in G["jump"]],
        "minus_rough": [c for c in m.MAIN_FEATURES if c not in G["rough"]],
        "definition_free": [c for c in m.MAIN_FEATURES if c not in
                            ["rv5", "jump_share_20", "jump_count_20", "jump25",
                             "jump40", "rvol5", "rv_ratio_5_20"]],
    }
    probs_abl = {}
    for name, cols in configs.items():
        pp = m.run("cls", cols=cols, models=["lgbm"], save=False)
        probs_abl[name] = (pp["y"].astype(int).values,
                           pp[["plgbm_0", "plgbm_1", "plgbm_2"]].values)
    rows = []
    y0, P0 = probs_abl["Full"]
    for name in ["minus_jump", "minus_rough", "definition_free"]:
        y1, P1 = probs_abl[name]
        d_bin, s_bin, p_bin = dm_test(loss_bin(y0, P0), loss_bin(y1, P1))
        d_mc, s_mc, p_mc = dm_test(loss_mc(y0, P0), loss_mc(y1, P1))
        rows.append({"comparison": f"Full vs {name}",
                     "d_binary_brier": d_bin, "p_binary": p_bin,
                     "d_multiclass_logloss": d_mc, "p_multiclass": p_mc})
    ab = pd.DataFrame(rows)
    ab.to_csv("output/significance_dm_ablation.csv", index=False, encoding="utf-8-sig")
    print("\n=== DM: Full vs ablation (negative = Full better) ===")
    print(ab.round(4).to_string(index=False))

    # --- one-day-ahead vs persistence ---
    p1 = pd.read_csv("output/mc_predictions_cls_next1.csv", parse_dates=["date"]).set_index("date")
    yl, Pl, il = load_model_probs(p1, "lgbm")
    yr, Pr, ir = load_model_probs(p1, "rule")
    common = il.intersection(ir)
    yc = pd.Series(yl, index=il).loc[common].astype(int).values
    Plc = Pl[np.isin(il, common)]
    Prc = Pr[np.isin(ir, common)]
    d_bin, s_bin, p_bin = dm_test(loss_bin(yc, Plc), loss_bin(yc, Prc))
    d_mc, s_mc, p_mc = dm_test(loss_mc(yc, Plc), loss_mc(yc, Prc))
    print("\n=== DM: one-day-ahead LGBM vs persistence (negative = LGBM better) ===")
    print(pd.DataFrame([{"d_binary_brier": d_bin, "p_binary": p_bin,
                         "d_multiclass_logloss": d_mc, "p_multiclass": p_mc}]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
