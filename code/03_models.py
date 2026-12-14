"""Walk-forward identification models for extreme-volatility onsets.

The design is deliberately conservative:
- expanding-window walk-forward evaluation (test years 2019-2026);
- a one-year validation block immediately before each test year;
- a five-day purge between fit, validation and test blocks;
- thresholds and stacking weights are estimated on the validation year only;
- the test year is never used for fitting, tuning or model selection.
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (auc, average_precision_score, brier_score_loss,
                             log_loss, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings("ignore")
torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "output"
OUT.mkdir(parents=True, exist_ok=True)

import sys
sys.path.insert(0, str(ROOT / "code"))
from importlib import import_module
feat_mod = import_module("02_features")

FEATURES = feat_mod.main_features()
HAR_FEATURES = ["rv5", "rv20", "rv60", "jump_share_20", "qvix", "vrp"]
START = "2015-06-01"
END = "2026-11-18"
TEST_YEARS = list(range(2019, 2027))
VAL_DAYS = 252
PURGE = 5
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_data(label_col: str = "label", extra: list[str] | None = None) -> pd.DataFrame:
    df = pd.read_csv(PROC / "features.csv", parse_dates=["date"]).set_index("date")
    df = df.loc[START:END].copy()
    df = df[df[label_col].notna()]
    return df


def feature_list(extra: list[str] | None = None) -> list[str]:
    cols = list(FEATURES)
    if extra:
        cols += extra
    return cols


def split_year(df: pd.DataFrame, year: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_pool = df[df.index < f"{year}-01-01"]
    # Start with one year of validation data. If that year contains too few
    # positive onsets (e.g. 2023), extend the validation block backwards so
    # that early stopping, stacking and threshold selection are not driven by
    # two or three observations.
    val_len = VAL_DAYS
    val = train_pool.iloc[-val_len:].copy()
    while (val["label"].sum() < 10 and val_len < 504
           and len(train_pool) - val_len > 400):
        val_len += 63
        val = train_pool.iloc[-val_len:].copy()
    fit = train_pool.iloc[:-(val_len + PURGE)].copy()
    # purge the end of the validation block so its labels do not use test returns
    val = val.iloc[:-PURGE].copy()
    test = df[(df.index >= f"{year}-01-01") & (df.index < f"{year + 1}-01-01")].copy()
    return fit, val, test


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def fit_linear_preprocessor(X_fit: pd.DataFrame):
    imp = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    arr = scaler.fit_transform(imp.fit_transform(X_fit))
    return imp, scaler


def transform_linear(imp, scaler, X: pd.DataFrame) -> np.ndarray:
    arr = scaler.transform(imp.transform(X))
    return np.clip(arr, -6, 6)


def median_impute(X_fit: pd.DataFrame, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    med = X_fit.median(numeric_only=True)
    return X_fit.fillna(med), X.fillna(med)


# ---------------------------------------------------------------------------
# Deep model: dilated 1D CNN on 20-day sequences
# ---------------------------------------------------------------------------
class DilatedCNN(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.conv1 = nn.Conv1d(n_features, 64, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 64, 3, padding=2, dilation=2)
        self.bn2 = nn.BatchNorm1d(64)
        self.conv3 = nn.Conv1d(64, 32, 3, padding=4, dilation=4)
        self.bn3 = nn.BatchNorm1d(32)
        self.fc = nn.Linear(64, 1)
        self.drop = nn.Dropout(0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.drop(x)
        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.drop(x)
        x = torch.relu(self.bn3(self.conv3(x)))
        avg = x.mean(dim=2)
        mx = x.max(dim=2).values
        h = torch.cat([avg, mx], dim=1)
        return self.fc(h).squeeze(1)


def make_sequences(arr: np.ndarray, lookback: int = 20) -> np.ndarray:
    n, k = arr.shape
    out = np.zeros((n, lookback, k), dtype=np.float32)
    for i in range(n):
        lo = max(0, i - lookback + 1)
        seq = arr[lo:i + 1]
        if len(seq) < lookback:
            pad = np.repeat(seq[:1], lookback - len(seq), axis=0)
            seq = np.vstack([pad, seq])
        out[i] = seq
    return out


def train_cnn(X_fit: np.ndarray, y_fit: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray,
              epochs: int = 80, patience: int = 12) -> DilatedCNN:
    model = DilatedCNN(X_fit.shape[2])
    pos = max(y_fit.sum(), 1)
    neg = len(y_fit) - pos
    pos_weight = torch.tensor([neg / pos], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    Xf = torch.tensor(X_fit, dtype=torch.float32)
    yf = torch.tensor(y_fit, dtype=torch.float32)
    Xv = torch.tensor(X_val, dtype=torch.float32)
    yv_np = y_val.astype(int)
    best_aupr, best_state, wait = -1.0, None, 0
    n = len(Xf)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, 64):
            idx = perm[start:start + 64]
            optim.zero_grad()
            loss = criterion(model(Xf[idx]), yf[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optim.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(Xv)).numpy()
        if yv_np.sum() > 0:
            aupr = average_precision_score(yv_np, pv)
        else:
            aupr = 0.0
        if aupr > best_aupr + 1e-5:
            best_aupr = aupr
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def predict_cnn(model: DilatedCNN, arr: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        p = torch.sigmoid(model(torch.tensor(arr, dtype=torch.float32))).numpy()
    return p


# ---------------------------------------------------------------------------
# Base models
# ---------------------------------------------------------------------------
def fit_predict_models(fit: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame,
                       cols: list[str], seed: int = SEED) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    Xf, Xv, Xt = fit[cols], val[cols], test[cols]
    yf = fit["label"].astype(int).values
    yv = val["label"].astype(int).values
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # --- HAR logit -------------------------------------------------------
    har = [c for c in HAR_FEATURES if c in cols]
    imp_h, sc_h = fit_linear_preprocessor(Xf[har])
    Xf_h = transform_linear(imp_h, sc_h, Xf[har])
    Xv_h = transform_linear(imp_h, sc_h, Xv[har])
    Xt_h = transform_linear(imp_h, sc_h, Xt[har])
    m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000,
                           random_state=seed)
    m.fit(Xf_h, yf)
    out["logit_har"] = (m.predict_proba(Xv_h)[:, 1], m.predict_proba(Xt_h)[:, 1])

    # --- full logit ------------------------------------------------------
    imp_l, sc_l = fit_linear_preprocessor(Xf)
    Xf_l = transform_linear(imp_l, sc_l, Xf)
    Xv_l = transform_linear(imp_l, sc_l, Xv)
    Xt_l = transform_linear(imp_l, sc_l, Xt)
    m = LogisticRegression(C=0.05, class_weight="balanced", max_iter=3000,
                           random_state=seed)
    m.fit(Xf_l, yf)
    out["logit_full"] = (m.predict_proba(Xv_l)[:, 1], m.predict_proba(Xt_l)[:, 1])

    # --- random forest ---------------------------------------------------
    Xf_i, Xv_i = median_impute(Xf, Xv)
    _, Xt_i = median_impute(Xf, Xt)
    m = RandomForestClassifier(n_estimators=600, max_depth=7,
                               min_samples_leaf=10, max_features="sqrt",
                               class_weight="balanced_subsample",
                               random_state=seed, n_jobs=4)
    m.fit(Xf_i, yf)
    out["rf"] = (m.predict_proba(Xv_i)[:, 1], m.predict_proba(Xt_i)[:, 1])

    # --- XGBoost ---------------------------------------------------------
    pos = max(yf.sum(), 1)
    neg = len(yf) - pos
    m = xgb.XGBClassifier(
        n_estimators=800, max_depth=3, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
        reg_lambda=2.0, scale_pos_weight=neg / pos,
        eval_metric="aucpr", tree_method="hist",
        early_stopping_rounds=50, random_state=seed, n_jobs=4,
    )
    m.fit(Xf, yf, eval_set=[(Xv, yv)], verbose=False)
    out["xgb"] = (m.predict_proba(Xv)[:, 1], m.predict_proba(Xt)[:, 1])

    # --- LightGBM --------------------------------------------------------
    m = lgb.LGBMClassifier(
        n_estimators=800, num_leaves=15, learning_rate=0.03,
        min_child_samples=30, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.7, reg_lambda=2.0, class_weight="balanced",
        random_state=seed, n_jobs=4, verbosity=-1,
    )
    m.fit(Xf, yf, eval_set=[(Xv, yv)], eval_metric="average_precision",
          callbacks=[lgb.early_stopping(50, verbose=False)])
    out["lgbm"] = (m.predict_proba(Xv)[:, 1], m.predict_proba(Xt)[:, 1])

    # --- dilated CNN -----------------------------------------------------
    imp_c, sc_c = fit_linear_preprocessor(Xf)
    # build sequences on the concatenated block so that validation and test
    # sequences can use the preceding observations as context
    X_all = pd.concat([Xf, Xv, Xt], axis=0)
    arr_all = transform_linear(imp_c, sc_c, X_all)
    seq_all = make_sequences(arr_all)
    seq_f = seq_all[:len(Xf)]
    seq_v = seq_all[len(Xf):len(Xf) + len(Xv)]
    seq_t = seq_all[len(Xf) + len(Xv):]
    cnn = train_cnn(seq_f, yf, seq_v, yv)
    out["cnn"] = (predict_cnn(cnn, seq_v), predict_cnn(cnn, seq_t))

    return out


# ---------------------------------------------------------------------------
# Stacking and metrics
# ---------------------------------------------------------------------------
def logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def stack_predictions(val_probs: dict[str, np.ndarray],
                      test_probs: dict[str, np.ndarray],
                      y_val: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    names = list(val_probs)
    Zv = np.column_stack([logit(val_probs[n]) for n in names])
    Zt = np.column_stack([logit(test_probs[n]) for n in names])
    meta = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000,
                              random_state=SEED)
    meta.fit(Zv, y_val)
    pv = meta.predict_proba(Zv)[:, 1]
    pt = meta.predict_proba(Zt)[:, 1]
    weights = dict(zip(names, meta.coef_[0].round(4)))
    return pv, pt, weights


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    if y.sum() == 0:
        return 0.5
    cand = np.unique(np.quantile(p, np.linspace(0.50, 0.995, 200)))
    best_t, best_f1 = 0.5, -1.0
    for t in cand:
        pred = (p >= t).astype(int)
        _, _, f1, _ = precision_recall_fscore_support(
            y, pred, average="binary", zero_division=0
        )
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def topk_metrics(y: np.ndarray, p: np.ndarray, frac: float) -> tuple[float, float]:
    k = max(1, int(math.ceil(len(p) * frac)))
    idx = np.argsort(-p)[:k]
    hits = y[idx].sum()
    return hits / k, hits / max(y.sum(), 1)


def eval_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = (p >= threshold).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0
    )
    p5, r5 = topk_metrics(y, p, 0.05)
    p10, r10 = topk_metrics(y, p, 0.10)
    return {
        "n": int(len(y)),
        "pos": int(y.sum()),
        "base_rate": float(y.mean()),
        "auroc": float(roc_auc_score(y, p)) if y.sum() and y.sum() < len(y) else np.nan,
        "aupr": float(average_precision_score(y, p)) if y.sum() else np.nan,
        "brier": float(brier_score_loss(y, p)),
        "logloss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
        "threshold": float(threshold),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "precision_top5": float(p5),
        "recall_top5": float(r5),
        "precision_top10": float(p10),
        "recall_top10": float(r10),
    }


def dm_test(y: np.ndarray, p1: np.ndarray, p2: np.ndarray, horizon: int = 5) -> dict:
    e1 = (y - p1) ** 2
    e2 = (y - p2) ** 2
    d = e1 - e2
    n = len(d)
    mean_d = d.mean()
    gamma0 = np.var(d, ddof=1)
    s = gamma0
    for lag in range(1, horizon):
        gamma = np.cov(d[lag:], d[:-lag], ddof=1)[0, 1]
        s += 2 * (1 - lag / horizon) * gamma
    stat = mean_d / math.sqrt(max(s, 1e-12) / n)
    from scipy.stats import norm
    pval = 2 * (1 - norm.cdf(abs(stat)))
    return {"dm_stat": float(stat), "p_value": float(pval),
            "mean_loss_diff": float(mean_diff := mean_d)}


def bootstrap_ci(y: np.ndarray, p: np.ndarray, n_boot: int = 500) -> dict:
    rng = np.random.default_rng(SEED)
    n = len(y)
    aurocs, auprs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yy, pp = y[idx], p[idx]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        aurocs.append(roc_auc_score(yy, pp))
        auprs.append(average_precision_score(yy, pp))
    return {
        "auroc_ci_low": float(np.percentile(aurocs, 2.5)),
        "auroc_ci_high": float(np.percentile(aurocs, 97.5)),
        "aupr_ci_low": float(np.percentile(auprs, 2.5)),
        "aupr_ci_high": float(np.percentile(auprs, 97.5)),
    }


# ---------------------------------------------------------------------------
# Main walk-forward
# ---------------------------------------------------------------------------
def run_walk_forward(label_col: str = "label", extra: list[str] | None = None,
                     models_to_run: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    df = load_data(label_col)
    cols = feature_list(extra)
    rows = []
    meta_weights = {}
    for year in TEST_YEARS:
        fit, val, test = split_year(df, year)
        if len(fit) < 300 or len(test) == 0:
            continue
        probs = fit_predict_models(fit, val, test, cols)
        val_probs = {k: v[0] for k, v in probs.items()}
        test_probs = {k: v[1] for k, v in probs.items()}
        yv = val["label"].astype(int).values
        yt = test["label"].astype(int).values

        pv_stack, pt_stack, weights = stack_predictions(val_probs, test_probs, yv)
        meta_weights[year] = weights

        # validation-selected single best model
        val_scores = {k: average_precision_score(yv, p) if yv.sum() else 0
                      for k, p in val_probs.items()}
        best_name = max(val_scores, key=val_scores.get)

        # validation-selected threshold for the stack
        thr = best_f1_threshold(yv, pv_stack)

        out = test[["label"]].copy()
        out["year"] = year
        for k, p in test_probs.items():
            out[f"p_{k}"] = p
        out["p_stack"] = pt_stack
        out["p_vote"] = np.mean([test_probs[k] for k in test_probs], axis=0)
        out["p_best"] = test_probs[best_name]
        out["best_model"] = best_name
        out["threshold"] = thr
        rows.append(out)
        print(f"{year}: fit={len(fit)} val={len(val)} test={len(test)} "
              f"pos_test={yt.sum()} best={best_name} thr={thr:.3f}")

    pred = pd.concat(rows).sort_index()
    pred = pred.rename(columns={"label": "y"})
    pred.to_csv(OUT / "predictions.csv", encoding="utf-8-sig")
    (OUT / "meta_weights.json").write_text(json.dumps(meta_weights, indent=2),
                                           encoding="utf-8")
    return pred, meta_weights


def summarize(pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_cols = [c for c in pred.columns if c.startswith("p_")]
    overall = []
    for c in model_cols:
        # threshold-free metrics on pooled predictions
        y = pred["y"].astype(int).values
        p = pred[c].values
        thr = pred["threshold"].values
        m = eval_metrics(y, p, 0.5)
        # thresholded metrics using year-specific thresholds
        preds = (p >= thr).astype(int)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y, preds, average="binary", zero_division=0
        )
        m.update({"model": c.replace("p_", ""), "precision_yr": float(prec),
                  "recall_yr": float(rec), "f1_yr": float(f1)})
        overall.append(m)
    overall = pd.DataFrame(overall).sort_values("aupr", ascending=False)
    overall.to_csv(OUT / "metrics_overall.csv", index=False, encoding="utf-8-sig")

    by_year = []
    for year, g in pred.groupby("year"):
        y = g["y"].astype(int).values
        for c in model_cols:
            p = g[c].values
            if y.sum() == 0 or y.sum() == len(y):
                continue
            by_year.append({
                "year": int(year), "model": c.replace("p_", ""),
                "n": len(g), "pos": int(y.sum()),
                "auroc": roc_auc_score(y, p),
                "aupr": average_precision_score(y, p),
                "brier": brier_score_loss(y, p),
            })
    by_year = pd.DataFrame(by_year)
    by_year.to_csv(OUT / "metrics_by_year.csv", index=False, encoding="utf-8-sig")
    return overall, by_year


if __name__ == "__main__":
    pred, weights = run_walk_forward()
    overall, by_year = summarize(pred)
    print("\nOverall metrics:")
    print(overall[["model", "auroc", "aupr", "brier", "precision_yr",
                   "recall_yr", "f1_yr", "recall_top5", "recall_top10"]]
          .round(3).to_string(index=False))
    print("\nBy-year AUPR (stack):")
    print(by_year[by_year.model == "stack"][["year", "n", "pos", "auroc", "aupr", "brier"]]
          .round(3).to_string(index=False))
