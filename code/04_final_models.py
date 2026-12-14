"""Three-state real-time identification of extreme volatility states.

States
------
0  calm            : five-day realized variance at or below its trailing 80th pct
1  jump stress     : above the 80th pct and jump share above its trailing 60th pct
2  diffusion stress: above the 80th pct and jump share at or below the 60th pct

The model is evaluated in an expanding-window walk-forward design. Test years
run from 2019 to 2026; each test year is preceded by a validation block and a
five-day purge. A one-day-ahead version (state at t+1 predicted with data at t)
quantifies how far the real-time signal extends.
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, log_loss,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "output"
OUT.mkdir(parents=True, exist_ok=True)

import sys
sys.path.insert(0, str(ROOT / "code"))
from importlib import import_module
feat_mod = import_module("02_features")

FULL_FEATURES = feat_mod.main_features()
MAIN_GROUPS = ["volatility", "jump", "rough"]
MAIN_FEATURES = [c for g in MAIN_GROUPS for c in feat_mod.FEATURE_GROUPS[g]]
FEATURES = MAIN_FEATURES
START = "2015-06-01"
END = "2026-11-18"
TEST_YEARS = list(range(2020, 2027))
VAL_DAYS = 252
MAX_VAL_DAYS = 504
PURGE = 5
SEED = 42
STATE_NAMES = ["Calm", "Jump stress", "Diffusion stress"]
np.random.seed(SEED)


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------
def add_state_labels(df: pd.DataFrame, rv_q: float = 0.80,
                     jump_q: float = 0.60) -> pd.DataFrame:
    q_rv = df["rv5"].rolling(756, min_periods=120).quantile(rv_q).shift(1)
    q_j = df["jump_share_20"].rolling(756, min_periods=120).quantile(jump_q).shift(1)
    cls = np.where(df["rv5"] <= q_rv, 0,
                   np.where(df["jump_share_20"] > q_j, 1, 2))
    cls = pd.Series(cls, index=df.index).astype(float)
    cls = cls.where(df["rv5"].notna() & q_rv.notna() & q_j.notna())
    df = df.copy()
    df["cls"] = cls
    df["cls_next1"] = cls.shift(-1)
    df["q_rv"] = q_rv
    df["q_jump"] = q_j
    return df


def load_states(label: str = "cls") -> pd.DataFrame:
    df = pd.read_csv(PROC / "features.csv", parse_dates=["date"]).set_index("date")
    # Compute labels on the full history, then restrict the modelling sample.
    # Slicing first would restart the rolling quantile window in 2015 and hide
    # the 2015 crash from the state typology.
    df = add_state_labels(df)
    df = df.loc[START:END].copy()
    return df[df[label].notna()].copy()


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------
def split_year_mc(df: pd.DataFrame, year: int, label: str = "cls",
                  min_per_class: int = 5) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_pool = df[df.index < f"{year}-01-01"]
    val_len = VAL_DAYS
    val = train_pool.iloc[-val_len:].copy()
    while (min((val[label] == k).sum() for k in [0, 1, 2]) < min_per_class
           and val_len < MAX_VAL_DAYS
           and len(train_pool) - val_len > 400):
        val_len += 63
        val = train_pool.iloc[-val_len:].copy()
    fit = train_pool.iloc[:-(val_len + PURGE)].copy()
    val = val.iloc[:-PURGE].copy()
    test = df[(df.index >= f"{year}-01-01") & (df.index < f"{year + 1}-01-01")].copy()
    return fit, val, test


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def align_proba(clf, X: pd.DataFrame) -> np.ndarray:
    p = clf.predict_proba(X)
    out = np.zeros((len(X), 3))
    for j, c in enumerate(clf.classes_):
        out[:, int(c)] = p[:, j]
    return out


def fit_lgbm_mc(Xf: pd.DataFrame, yf: np.ndarray,
                Xv: pd.DataFrame, yv: np.ndarray):
    """Native LightGBM multiclass fit with a fixed three-class output.

    The sklearn wrapper refuses validation labels that never occur in the
    training block.  Threshold-robustness checks can produce exactly that
    situation (e.g. no diffusion-stress day before 2018), so the native API is
    used with num_class=3 and balanced sample weights.
    """
    counts = np.bincount(yf, minlength=3).astype(float)
    weights = np.where(counts > 0, len(yf) / (3.0 * np.maximum(counts, 1)), 0.0)
    wf = weights[yf]
    params = dict(
        objective="multiclass", num_class=3, metric="multi_logloss",
        learning_rate=0.03, num_leaves=7, max_depth=3,
        min_child_samples=50, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.6, reg_lambda=5.0, verbosity=-1,
        num_threads=4, seed=SEED,
    )
    dtrain = lgb.Dataset(Xf, label=yf, weight=wf)
    dval = lgb.Dataset(Xv, label=yv, reference=dtrain)
    model = lgb.train(params, dtrain, num_boost_round=300,
                      valid_sets=[dval],
                      callbacks=[lgb.early_stopping(60, verbose=False)])
    return model


def predict_lgbm_mc(model, X: pd.DataFrame) -> np.ndarray:
    p = model.predict(X)
    if p.ndim == 1:
        p = np.column_stack([1 - p, p, np.zeros_like(p)])
    return np.asarray(p)


def fit_mc_models(fit: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame,
                  cols: list[str], label: str = "cls",
                  rule_col: str = "cls") -> dict[str, tuple[np.ndarray, np.ndarray]]:
    Xf, Xv, Xt = fit[cols], val[cols], test[cols]
    yf = fit[label].astype(int).values
    yv = val[label].astype(int).values
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # persistence benchmark
    # Persistence benchmark: today's state predicts tomorrow's state. For the
    # contemporaneous label this is the definition itself; for the one-day-ahead
    # label it is a genuine no-change forecast.
    out["rule"] = (align_rule(val, rule_col), align_rule(test, rule_col))

    # small multinomial logit
    small = [c for c in ["rv5", "rv20", "qvix_pct", "jump_share_20", "H"] if c in cols]
    imp_s, sc_s = fit_scaler(Xf[small])
    Xf_s = transform_scaler(imp_s, sc_s, Xf[small])
    Xv_s = transform_scaler(imp_s, sc_s, Xv[small])
    Xt_s = transform_scaler(imp_s, sc_s, Xt[small])
    m = LogisticRegression(C=0.10, class_weight="balanced", max_iter=4000,
                           random_state=SEED)
    m.fit(Xf_s, yf)
    out["logit_small"] = (align_proba(m, Xv_s), align_proba(m, Xt_s))

    # full multinomial logit
    imp_l, sc_l = fit_scaler(Xf)
    Xf_l = transform_scaler(imp_l, sc_l, Xf)
    Xv_l = transform_scaler(imp_l, sc_l, Xv)
    Xt_l = transform_scaler(imp_l, sc_l, Xt)
    m = LogisticRegression(C=0.03, class_weight="balanced", max_iter=5000,
                           random_state=SEED)
    m.fit(Xf_l, yf)
    out["logit_full"] = (align_proba(m, Xv_l), align_proba(m, Xt_l))

    # random forest
    Xf_i, Xv_i = median_impute(Xf, Xv)
    _, Xt_i = median_impute(Xf, Xt)
    m = RandomForestClassifier(n_estimators=600, max_depth=7,
                               min_samples_leaf=10, max_features="sqrt",
                               class_weight="balanced_subsample",
                               random_state=SEED, n_jobs=4)
    m.fit(Xf_i, yf)
    out["rf"] = (align_proba(m, Xv_i), align_proba(m, Xt_i))

    # LightGBM (native multiclass API)
    m = fit_lgbm_mc(Xf, yf, Xv, yv)
    out["lgbm"] = (predict_lgbm_mc(m, Xv), predict_lgbm_mc(m, Xt))

    # equal-weight ensemble of the three data-driven models
    out["ensemble"] = (
        (out["logit_full"][0] + out["rf"][0] + out["lgbm"][0]) / 3.0,
        (out["logit_full"][1] + out["rf"][1] + out["lgbm"][1]) / 3.0,
    )
    return out


def align_rule(df: pd.DataFrame, label: str) -> np.ndarray:
    """Persistence rule: today's state is the forecast for tomorrow's state."""
    out = np.zeros((len(df), 3))
    cur = df[label].astype(int).values
    for i, c in enumerate(cur):
        out[i, c] = 1.0
    return out


def fit_scaler(X: pd.DataFrame):
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    sc.fit(imp.fit_transform(X))
    return imp, sc


def transform_scaler(imp, sc, X: pd.DataFrame) -> np.ndarray:
    return np.clip(sc.transform(imp.transform(X)), -6, 6)


def median_impute(X_fit: pd.DataFrame, X: pd.DataFrame):
    med = X_fit.median(numeric_only=True)
    return X_fit.fillna(med), X.fillna(med)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def mc_metrics(y: np.ndarray, P: np.ndarray) -> dict:
    pred = P.argmax(axis=1)
    out = {
        "n": int(len(y)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "balanced_acc": float(balanced_accuracy_score(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "logloss": float(log_loss(y, np.clip(P, 1e-8, 1), labels=[0, 1, 2])),
    }
    for k in range(3):
        out[f"f1_{k}"] = float(f1_score(y == k, pred == k))
        if 0 < (y == k).sum() < len(y):
            out[f"auc_{k}"] = float(roc_auc_score((y == k).astype(int), P[:, k]))
        else:
            out[f"auc_{k}"] = np.nan
        out[f"true_{k}"] = int((y == k).sum())
    return out


def run(label: str = "cls", cols: list[str] | None = None,
        models: list[str] | None = None, save: bool = True) -> pd.DataFrame:
    df = load_states(label)
    cols = cols or FEATURES
    rows = []
    for year in TEST_YEARS:
        fit, val, test = split_year_mc(df, year, label)
        if len(fit) < 300 or len(test) == 0:
            continue
        probs = fit_mc_models(fit, val, test, cols, label)
        keep = models or list(probs)
        for model in keep:
            P = probs[model][1]
            out = pd.DataFrame(P, index=test.index,
                               columns=[f"p{model}_0", f"p{model}_1", f"p{model}_2"])
            out["y"] = test[label].astype(int).values
            out["year"] = year
            out["model"] = model
            rows.append(out)
        print(f"{year}: fit={len(fit)} val={len(val)} test={len(test)} "
              f"classes={test[label].value_counts().sort_index().to_dict()}")
    pred = pd.concat(rows)
    if save:
        pred.to_csv(OUT / f"mc_predictions_{label}.csv", encoding="utf-8-sig")
    return pred


def summarize(pred: pd.DataFrame, label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for model, g in pred.groupby("model"):
        P = g[[f"p{model}_0", f"p{model}_1", f"p{model}_2"]].values
        m = mc_metrics(g["y"].values, P)
        m["model"] = model
        rows.append(m)
    overall = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    overall.to_csv(OUT / f"mc_metrics_{label}.csv", index=False, encoding="utf-8-sig")

    by_year = []
    for (year, model), g in pred.groupby(["year", "model"]):
        P = g[[f"p{model}_0", f"p{model}_1", f"p{model}_2"]].values
        m = mc_metrics(g["y"].values, P)
        m.update({"year": int(year), "model": model})
        by_year.append(m)
    by_year = pd.DataFrame(by_year)
    by_year.to_csv(OUT / f"mc_metrics_by_year_{label}.csv", index=False,
                   encoding="utf-8-sig")
    return overall, by_year


# ---------------------------------------------------------------------------
# Ablation and robustness
# ---------------------------------------------------------------------------
def ablation(label: str = "cls") -> pd.DataFrame:
    from importlib import import_module as im
    groups = feat_mod.FEATURE_GROUPS
    rows = []
    configs = {"Full": MAIN_FEATURES}
    for g, cols in groups.items():
        if g == "funding_ext":
            continue
        configs[f"minus_{g}"] = [c for c in MAIN_FEATURES if c not in cols]
    # definition-free: remove the variables that define the state
    direct = ["rv5", "jump_share_20", "jump_count_20", "jump25", "jump40",
              "rvol5", "rv_ratio_5_20"]
    configs["definition_free"] = [c for c in MAIN_FEATURES if c not in direct]

    for name, cols in configs.items():
        pred = run(label, cols=cols, models=["lgbm"], save=False)
        P = pred[["plgbm_0", "plgbm_1", "plgbm_2"]].values
        m = mc_metrics(pred["y"].values, P)
        m["config"] = name
        m["n_features"] = len(cols)
        rows.append(m)
        print(f"{name}: macroF1={m['macro_f1']:.3f} balacc={m['balanced_acc']:.3f}")
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"mc_ablation_{label}.csv", index=False, encoding="utf-8-sig")
    return out


def threshold_robustness() -> pd.DataFrame:
    rows = []
    for rv_q, jump_q in [(0.75, 0.50), (0.80, 0.50), (0.80, 0.60),
                         (0.85, 0.60), (0.90, 0.60)]:
        df = pd.read_csv(PROC / "features.csv", parse_dates=["date"]).set_index("date")
        df = add_state_labels(df, rv_q, jump_q)
        df = df.loc[START:END].copy()
        df = df[df["cls"].notna()]
        # temporary run with this label definition
        rows_year = []
        for year in TEST_YEARS:
            fit, val, test = split_year_mc(df, year, "cls")
            probs = fit_mc_models(fit, val, test, FEATURES, "cls")
            P = probs["lgbm"][1]
            rows_year.append(pd.DataFrame({
                "y": test["cls"].astype(int).values,
                "p0": P[:, 0], "p1": P[:, 1], "p2": P[:, 2],
            }))
        pr = pd.concat(rows_year)
        P = pr[["p0", "p1", "p2"]].values
        m = mc_metrics(pr["y"].values, P)
        m.update({"rv_q": rv_q, "jump_q": jump_q,
                  "calm_share": float((pr["y"] == 0).mean()),
                  "jump_share": float((pr["y"] == 1).mean()),
                  "diff_share": float((pr["y"] == 2).mean())})
        rows.append(m)
        print(f"rv_q={rv_q} jump_q={jump_q}: macroF1={m['macro_f1']:.3f}")
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "mc_threshold_robustness.csv", index=False, encoding="utf-8-sig")
    return out


if __name__ == "__main__":
    pred = run("cls")
    overall, by_year = summarize(pred, "cls")
    print("\nNowcast overall:")
    print(overall[["model", "macro_f1", "balanced_acc", "accuracy",
                   "f1_0", "f1_1", "f1_2", "auc_0", "auc_1", "auc_2"]]
          .round(3).to_string(index=False))

    pred1 = run("cls_next1")
    overall1, by_year1 = summarize(pred1, "cls_next1")
    print("\nOne-day-ahead overall:")
    print(overall1[["model", "macro_f1", "balanced_acc", "f1_1", "f1_2",
                    "auc_1", "auc_2"]].round(3).to_string(index=False))

    print("\nAblation:")
    ablation("cls")
    print("\nThreshold robustness:")
    threshold_robustness()
