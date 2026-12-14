"""SHAP attribution, episode analysis and paper figures for the state model."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, roc_auc_score)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, "/Users/yilewang/.zcode/skills/yile-paper-style/scripts")
from importlib import import_module
m = import_module("04_final_models")
from paper_style import apply_style, save_figure, style_axes, panel_label
from shap_plots import summary_grid, dependence_grid

STATE_COLORS = {"calm": "#BDBDBD", "jump": "#D7191C", "diff": "#2C7BB6"}
NICE = {
    "r": "Daily return", "rv_gk": "Range variance", "rv5": "RV (5d)",
    "rv20": "RV (20d)", "rv60": "RV (60d)", "rvol5": "Realized vol (5d)",
    "rvol20": "Realized vol (20d)", "rvol60": "Realized vol (60d)",
    "rv_ratio_5_20": "RV ratio 5/20", "rv_ratio_20_60": "RV ratio 20/60",
    "realized_skew_20": "Realized skewness", "realized_kurt_20": "Realized kurtosis",
    "semi_ratio_20": "Downside/upside variance", "vol_of_vol_20": "Vol-of-vol",
    "jump25": "Jump indicator 2.5σ", "jump40": "Jump indicator 4σ",
    "jump_share_20": "Jump share (20d)", "jump_count_20": "Jump count (20d)",
    "jump_count_60": "Jump count (60d)", "jump40_count_60": "Tail-jump count (60d)",
    "max_abs_r_20": "Max |return| (20d)", "signed_jump_20": "Signed jump share",
    "H": "Roughness H", "H_q1": "H (q = 1)", "H_q2": "H (q = 2)",
    "H_std": "H dispersion", "hawkes_branching": "Hawkes branching ratio",
    "hawkes_mu": "Hawkes baseline intensity", "hawkes_half_life": "Hawkes half-life",
}
NICE_NAMES = [NICE.get(c, c) for c in m.FEATURES]
EPISODES = [
    ("2020 COVID-19 shock", "2020-01-23", "2020-02-21"),
    ("2020 global sell-off", "2020-03-09", "2020-03-31"),
    ("2022 Shanghai lockdown", "2022-03-07", "2022-04-29"),
    ("2022 October sell-off", "2022-10-10", "2022-11-11"),
    ("2024 small-cap crisis", "2024-01-22", "2024-02-23"),
    ("2024 policy rally", "2024-09-24", "2024-10-31"),
    ("2025 tariff shock", "2025-04-07", "2025-05-09"),
    ("2026 Q1 stress", "2026-03-23", "2026-04-17"),
    ("2026 Q3 stress", "2026-07-17", "2026-08-14"),
    ("2026 Q4 stress", "2026-10-08", "2026-11-06"),
]


# ---------------------------------------------------------------------------
# Final model and SHAP
# ---------------------------------------------------------------------------
def fit_final_and_shap():
    df = m.load_states("cls")
    fit, val, test = m.split_year_mc(df, 2026, "cls")
    model = m.fit_lgbm_mc(fit[m.FEATURES], fit.cls.astype(int),
                          val[m.FEATURES], val.cls.astype(int))
    X = pd.concat([val[m.FEATURES], test[m.FEATURES]])
    dates = X.index
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    sv = np.asarray(sv)
    if sv.shape[0] == len(X):          # (n, p, 3)
        sv = np.transpose(sv, (2, 0, 1))
    np.savez_compressed(
        OUT / "shap_values.npz",
        values=sv, features=np.array(m.FEATURES),
        X=X.values, dates=dates.values.astype("datetime64[D]"),
    )
    rows = []
    for k, name in enumerate(m.STATE_NAMES):
        imp = np.abs(sv[k]).mean(axis=0)
        for feat, val in zip(m.FEATURES, imp):
            rows.append({"state": name, "feature": feat, "mean_abs_shap": val})
    imp_df = pd.DataFrame(rows)
    imp_df.to_csv(OUT / "shap_importance_by_class.csv", index=False,
                  encoding="utf-8-sig")
    for name in m.STATE_NAMES:
        print(f"\nTop features — {name}")
        print(imp_df[imp_df.state == name].nlargest(12, "mean_abs_shap")
              [["feature", "mean_abs_shap"]].round(4).to_string(index=False))
    return model, sv, X, dates, imp_df


def shap_figures(sv: np.ndarray, X: pd.DataFrame, imp_df: pd.DataFrame):
    panels = []
    for k, name in enumerate(m.STATE_NAMES):
        panels.append({
            "shap_values": sv[k],
            "feature_values": X.values,
            "feature_names": NICE_NAMES,
            "title": name,
            "max_display": 12,
        })
    summary_grid(panels, out_path=FIG / "fig_shap_by_class.pdf",
                 ncols=3, figsize=(16.2, 5.6), base_font=10)
    summary_grid(panels, out_path=FIG / "fig_shap_by_class.png",
                 ncols=3, figsize=(16.2, 5.6), base_font=10)

    jump_dep = ["jump_share_20", "rv_ratio_20_60", "jump_count_20",
                "rv5", "rvol5", "H_std"]
    diff_dep = ["jump_share_20", "rv5", "rvol5", "jump_count_20",
                "max_abs_r_20", "realized_skew_20"]
    jump_dep_nice = [NICE.get(f, f) for f in jump_dep]
    diff_dep_nice = [NICE.get(f, f) for f in diff_dep]
    dependence_grid(sv[1], X.values, NICE_NAMES,
                    out_path=FIG / "fig_shap_dependence_jump.pdf",
                    features=jump_dep_nice, ncols=3, figsize=(15.5, 8.0))
    dependence_grid(sv[1], X.values, NICE_NAMES,
                    out_path=FIG / "fig_shap_dependence_jump.png",
                    features=jump_dep_nice, ncols=3, figsize=(15.5, 8.0))
    dependence_grid(sv[2], X.values, NICE_NAMES,
                    out_path=FIG / "fig_shap_dependence_diff.pdf",
                    features=diff_dep_nice, ncols=3, figsize=(15.5, 8.0))
    dependence_grid(sv[2], X.values, NICE_NAMES,
                    out_path=FIG / "fig_shap_dependence_diff.png",
                    features=diff_dep_nice, ncols=3, figsize=(15.5, 8.0))

    # feature-group contribution
    groups = m.feat_mod.FEATURE_GROUPS
    group_of = {c: g for g, cols in groups.items() for c in cols}
    rows = []
    for k, name in enumerate(m.STATE_NAMES):
        imp = np.abs(sv[k]).mean(axis=0)
        for feat, val in zip(m.FEATURES, imp):
            rows.append({"state": name, "group": group_of.get(feat, "other"),
                         "value": val})
    gdf = pd.DataFrame(rows).groupby(["state", "group"])["value"].sum().unstack()
    gdf = gdf.div(gdf.sum(axis=1), axis=0) * 100
    gdf.to_csv(OUT / "shap_group_share.csv", encoding="utf-8-sig")
    order = [c for c in ["volatility", "jump", "rough", "macro"]
             if c in gdf.columns]
    gdf = gdf[order]
    apply_style(base=11)
    fig, ax = plt.subplots(figsize=(7.6, 3.4), dpi=300)
    left = np.zeros(len(gdf))
    colors = ["#4C72B0", "#D7191C", "#FDAE61", "#2C7BB6"][:len(order)]
    for col, color in zip(order, colors):
        ax.barh(gdf.index, gdf[col], left=left, color=color, edgecolor="black",
                linewidth=0.6, height=0.55, label=col.capitalize())
        for i, (v, l) in enumerate(zip(gdf[col], left)):
            if v > 7:
                ax.text(l + v / 2, i, f"{v:.0f}", ha="center", va="center",
                        fontsize=8, fontweight="bold", color="white")
        left += gdf[col].values
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of mean |SHAP| (%)")
    ax.legend(ncol=len(order), loc="upper center", bbox_to_anchor=(0.5, 1.18),
              frameon=False, fontsize=9)
    style_axes(ax, grid=False)
    save_figure(fig, FIG / "fig_shap_groups.pdf")
    save_figure(fig, FIG / "fig_shap_groups.png")


# ---------------------------------------------------------------------------
# Timeline and mechanism figures
# ---------------------------------------------------------------------------
def shade_states(ax, dates: pd.DatetimeIndex, cls: pd.Series, alpha=0.13):
    cls = cls.reindex(dates).fillna(-1).astype(int).values
    start = None
    cur = -1
    for i, c in enumerate(cls):
        if c != cur:
            if cur in (1, 2) and start is not None:
                ax.axvspan(dates[start], dates[i - 1], color=STATE_COLORS["jump" if cur == 1 else "diff"],
                           alpha=alpha, lw=0)
            start = i
            cur = c
    if cur in (1, 2) and start is not None:
        ax.axvspan(dates[start], dates[-1], color=STATE_COLORS["jump" if cur == 1 else "diff"],
                   alpha=alpha, lw=0)


def timeline_figure():
    feats = pd.read_csv(ROOT / "data" / "processed" / "features.csv",
                        parse_dates=["date"]).set_index("date")
    feats = m.add_state_labels(feats)
    px = pd.read_csv(ROOT / "data" / "raw" / "csi300.csv",
                     parse_dates=["date"]).set_index("date")
    pred = pd.read_csv(OUT / "mc_predictions_cls.csv", parse_dates=["date"]).set_index("date")
    pred = pred[pred.model == "lgbm"].sort_index()

    apply_style(base=11)
    fig, axes = plt.subplots(2, 1, figsize=(11.2, 7.4), dpi=300,
                             sharex=False, gridspec_kw={"height_ratios": [1.0, 1.1]})
    ax = axes[0]
    ax.plot(px.index, np.log(px["close"]), color="black", lw=1.0)
    shade_states(ax, px.index, feats["cls"])
    ax.set_ylabel("Log CSI 300 index")
    ax.set_xlim(px.index.min(), px.index.max())
    handles = [Patch(facecolor=STATE_COLORS["jump"], alpha=0.25, label="Jump stress"),
               Patch(facecolor=STATE_COLORS["diff"], alpha=0.25, label="Diffusion stress")]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=8.5)
    style_axes(ax, grid=True)
    panel_label(ax, "(a)", x=0.01, y=1.02)

    ax = axes[1]
    smooth = pred[["plgbm_0", "plgbm_1", "plgbm_2"]].rolling(3, min_periods=1).mean()
    ax.stackplot(pred.index, smooth["plgbm_0"], smooth["plgbm_1"], smooth["plgbm_2"],
                 colors=[STATE_COLORS["calm"], STATE_COLORS["jump"], STATE_COLORS["diff"]],
                 alpha=0.75,
                 labels=["Calm", "Jump stress", "Diffusion stress"])
    ax.plot(pred.index, smooth["plgbm_1"] + smooth["plgbm_2"], color="black",
            lw=1.1, ls="--", label="P(any stress), 3d MA")
    ax.axhline(0.8, color="black", lw=0.8, ls=":")
    for _, a, _ in EPISODES:
        ax.axvline(pd.Timestamp(a), color="grey", lw=0.6, ls=":", alpha=0.7, zorder=5)
    ax.set_ylabel("State probability (3-day MA)")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(pred.index.min(), pred.index.max())
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), frameon=False,
              ncol=4, fontsize=8.2)
    style_axes(ax, grid=True)
    panel_label(ax, "(b)", x=0.01, y=1.02)
    fig.subplots_adjust(top=0.90, bottom=0.08, hspace=0.42)
    save_figure(fig, FIG / "fig_timeline.pdf")
    save_figure(fig, FIG / "fig_timeline.png")


def mechanism_figure():
    feats = pd.read_csv(ROOT / "data" / "processed" / "features.csv",
                        parse_dates=["date"]).set_index("date")
    feats = m.add_state_labels(feats).loc["2015-06-01":"2026-11-18"]
    apply_style(base=11)
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.2), dpi=300, sharex=True)
    specs = [("H", "Roughness exponent H", "#4C72B0"),
             ("jump_share_20", "Jump share of realized variance (20d)", "#D7191C"),
             ("qvix", "50ETF QVIX (annualized, %)", "#2C7BB6")]
    for ax, (col, label, color) in zip(axes, specs):
        if col == "jump_share_20":
            ax.plot(feats.index, feats[col], color=color, lw=0.7, alpha=0.35)
            ax.plot(feats.index, feats[col].rolling(10, min_periods=1).mean(),
                    color=color, lw=1.1, label="10-day MA")
            ax.legend(loc="upper right", frameon=False, fontsize=8)
        else:
            ax.plot(feats.index, feats[col], color=color, lw=0.9)
        shade_states(ax, feats.index, feats["cls"])
        ax.set_ylabel(label, fontsize=9)
        style_axes(ax, grid=True)
    for ax, lab in zip(axes, ["(a)", "(b)", "(c)"]):
        panel_label(ax, lab, x=0.01, y=1.02)
    fig.tight_layout()
    save_figure(fig, FIG / "fig_mechanism.pdf")
    save_figure(fig, FIG / "fig_mechanism.png")


# ---------------------------------------------------------------------------
# Confusion matrix and calibration
# ---------------------------------------------------------------------------
def confusion_and_calibration():
    pred = pd.read_csv(OUT / "mc_predictions_cls.csv", parse_dates=["date"]).set_index("date")
    pred = pred[pred.model == "lgbm"].sort_index()
    y = pred["y"].astype(int).values
    P = pred[["plgbm_0", "plgbm_1", "plgbm_2"]].values
    pred_cls = P.argmax(axis=1)
    cm = confusion_matrix(y, pred_cls, labels=[0, 1, 2])
    cm_df = pd.DataFrame(cm, index=m.STATE_NAMES, columns=m.STATE_NAMES)
    cm_df.to_csv(OUT / "confusion_matrix.csv", encoding="utf-8-sig")
    cm_row = cm / cm.sum(axis=1, keepdims=True)

    apply_style(base=10)
    fig, ax = plt.subplots(figsize=(5.4, 4.5), dpi=300)
    im = ax.imshow(cm_row, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n({cm_row[i, j]:.1%})",
                    ha="center", va="center", fontsize=9,
                    color="white" if cm_row[i, j] > 0.55 else "black")
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(m.STATE_NAMES, rotation=20, ha="right")
    ax.set_yticklabels(m.STATE_NAMES)
    ax.set_xlabel("Predicted state"); ax.set_ylabel("Realized state")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row share")
    save_figure(fig, FIG / "fig_confusion.pdf")
    save_figure(fig, FIG / "fig_confusion.png")

    # binary stress calibration
    p_stress = P[:, 1] + P[:, 2]
    y_stress = (y > 0).astype(int)
    bins = np.quantile(p_stress, np.linspace(0, 1, 11))
    bins = np.unique(bins)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (p_stress >= lo) & (p_stress <= hi)
        if mask.sum() == 0:
            continue
        rows.append({"bin_low": lo, "bin_high": hi, "n": int(mask.sum()),
                     "pred": float(p_stress[mask].mean()),
                     "obs": float(y_stress[mask].mean())})
    cal = pd.DataFrame(rows)
    cal.to_csv(OUT / "calibration_bins.csv", index=False, encoding="utf-8-sig")
    brier = brier_score_loss(y_stress, p_stress)
    auc = roc_auc_score(y_stress, p_stress)
    aupr = average_precision_score(y_stress, p_stress)
    pd.DataFrame([{"brier": brier, "auroc": auc, "aupr": aupr,
                   "base_rate": float(y_stress.mean())}]).to_csv(
        OUT / "binary_stress_metrics.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(4.6, 4.3), dpi=300)
    ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=0.9)
    ax.plot(cal["pred"], cal["obs"], color="#D7191C", marker="o", lw=1.2,
            ms=4.5, label="State model")
    ax.set_xlabel("Predicted stress probability")
    ax.set_ylabel("Observed stress frequency")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.03, 0.92, f"Brier = {brier:.3f}\nAUROC = {auc:.3f}\nAUPR = {aupr:.3f}",
            fontsize=8.5, va="top")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    style_axes(ax, grid=True)
    save_figure(fig, FIG / "fig_calibration.pdf")
    save_figure(fig, FIG / "fig_calibration.png")
    return cm_df, cal


# ---------------------------------------------------------------------------
# Episode table
# ---------------------------------------------------------------------------
def episode_table():
    feats = pd.read_csv(ROOT / "data" / "processed" / "features.csv",
                        parse_dates=["date"]).set_index("date")
    feats = m.add_state_labels(feats)
    pred = pd.read_csv(OUT / "mc_predictions_cls.csv", parse_dates=["date"]).set_index("date")
    pred = pred[pred.model == "lgbm"].sort_index()
    rows = []
    for name, start, end in EPISODES:
        start_ts = pd.Timestamp(start)
        pos = feats.index.searchsorted(start_ts)
        lo = feats.index[max(0, pos - 5)]
        hi = pd.Timestamp(end)
        real = feats.loc[lo:hi, "cls"]
        pp = pred.loc[lo:hi]
        if len(pp) == 0:
            continue
        p_stress = pp["plgbm_1"] + pp["plgbm_2"]
        peak_date = p_stress.idxmax()
        alerts = p_stress[p_stress >= 0.80]
        if len(alerts):
            first_alert = alerts.index[0]
            try:
                first_offset = feats.index.get_loc(first_alert) - pos
            except KeyError:
                first_offset = np.nan
            first_alert_str = first_alert.date().isoformat()
        else:
            first_offset = np.nan
            first_alert_str = ""
        peak = pp.loc[peak_date]
        pred_vec = [peak["plgbm_0"], peak["plgbm_1"], peak["plgbm_2"]]
        pred_type = m.STATE_NAMES[int(np.argmax(pred_vec))]
        real_type = m.STATE_NAMES[int(feats.loc[peak_date, "cls"])]
        # trading-day distance from the event start
        try:
            offset = feats.index.get_loc(peak_date) - pos
        except KeyError:
            offset = np.nan
        shares = real.value_counts(normalize=True)
        rows.append({
            "episode": name, "start": start, "end": end,
            "n_days": len(pp),
            "max_p_stress": float(p_stress.max()),
            "first_alert_date": first_alert_str,
            "first_alert_offset": first_offset,
            "peak_date": peak_date.date().isoformat(),
            "trading_days_from_start": int(offset),
            "pred_type_at_peak": pred_type,
            "realized_type_at_peak": real_type,
            "type_match_at_peak": int(pred_type == real_type),
            "mean_p_stress": float(p_stress.mean()),
            "realized_calm": float(shares.get(0.0, 0)),
            "realized_jump": float(shares.get(1.0, 0)),
            "realized_diff": float(shares.get(2.0, 0)),
            "detected": int(p_stress.max() >= 0.80),
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "episode_table.csv", index=False, encoding="utf-8-sig")
    print(out.round(3).to_string(index=False))
    return out


if __name__ == "__main__":
    model, sv, X, dates, imp_df = fit_final_and_shap()
    shap_figures(sv, X, imp_df)
    timeline_figure()
    mechanism_figure()
    confusion_and_calibration()
    episode_table()
    print("figures and tables written")
