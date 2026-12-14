"""Export LaTeX tables from the saved CSV outputs."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
TAB = ROOT / "manuscript" / "tables"
TAB.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "code"))
from importlib import import_module
m = import_module("04_final_models")


def esc(s: str) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def write_table(name: str, header: list[str], rows: list[list[str]],
                align: str, caption: str, label: str,
                note: str | None = None, size: str = r"\small",
                wide: bool = False):
    lines = [r"\begin{table}[H]", r"\centering", size,
             rf"\caption{{{caption}}}", rf"\label{{{label}}}"]
    if wide:
        lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(rf"\begin{{tabular}}{{{align}}}")
    lines.append(r"\toprule")
    lines.append(" & ".join(header) + r" \\")
    lines.append(r"\midrule")
    for row in rows:
        lines.append(" & ".join(row) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    if wide:
        lines.append("}")
    if note:
        lines.append(rf"\par\vspace{{2pt}}{{\footnotesize {note}}}")
    lines.append(r"\end{table}")
    (TAB / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", name)


def fmt(x, nd=3):
    if pd.isna(x):
        return "--"
    return f"{x:.{nd}f}"


def main():
    # ------------------------------------------------------------------
    # State characteristics
    # ------------------------------------------------------------------
    df = m.load_states("cls")
    df = df.assign(
        rv5_pct=np.sqrt(df["rv5"] * 252 / 5) * 100,
        rv20_pct=np.sqrt(df["rv20"] * 252 / 20) * 100,
        rv60_pct=np.sqrt(df["rv60"] * 252 / 60) * 100,
        maxret_pct=df["max_abs_r_20"] * 100,
        qvix_pct=df["qvix"],
    )
    spec = [
        ("rv5_pct", "RV (5d, \\%)", 2),
        ("rv20_pct", "RV (20d, \\%)", 2),
        ("rv60_pct", "RV (60d, \\%)", 2),
        ("rv_ratio_5_20", "RV ratio 5/20", 3),
        ("rv_ratio_20_60", "RV ratio 20/60", 3),
        ("jump_share_20", "Jump share (20d)", 3),
        ("jump_count_20", "Jump count (20d)", 2),
        ("maxret_pct", "Max $|r|$ (20d, \\%)", 2),
        ("H", "Roughness $H$", 3),
        ("H_std", "H dispersion", 4),
        ("hawkes_branching", "Hawkes branching ratio", 3),
        ("realized_skew_20", "Realized skewness", 3),
        ("semi_ratio_20", "Downside/upside variance", 3),
        ("qvix_pct", "QVIX (\\%)", 2),
    ]
    grp = df.groupby("cls")
    rows = []
    for col, name, nd in spec:
        vals = [grp[col].mean().reindex([0.0, 1.0, 2.0]).get(float(k), np.nan)
                for k in [0, 1, 2]]
        rows.append([name] + [fmt(v, nd) for v in vals] + [fmt(df[col].mean(), nd)])
    write_table(
        "tab_states",
        ["Variable", "Calm", "Jump stress", "Diffusion stress", "All"],
        rows, "lcccc",
        "State characteristics. Entries are sample means. The three states are "
        "defined from the trailing 80th percentile of five-day realized variance and "
        "the trailing 60th percentile of the jump share; see Section 3.2.",
        "tab:states",
        note="RV is annualized realized variance. Jump share is the fraction of "
             "realized variance attributable to daily moves beyond 2.5 rolling "
             "standard deviations. QVIX is the 50ETF option-implied volatility index.",
    )

    # ------------------------------------------------------------------
    # Out-of-sample performance
    # ------------------------------------------------------------------
    perf = pd.read_csv(OUT / "mc_metrics_cls.csv")
    keep = ["lgbm", "rf", "logit_small", "ensemble"]
    label_map = {"lgbm": "LightGBM", "rf": "Random forest",
                 "logit_small": "Multinomial logit", "ensemble": "Equal-weight ensemble"}
    rows = []
    for model in keep:
        r = perf[perf.model == model].iloc[0]
        rows.append([label_map[model], fmt(r.macro_f1), fmt(r.balanced_acc),
                     fmt(r.accuracy), fmt(r.f1_1), fmt(r.f1_2),
                     fmt(r.auc_1), fmt(r.auc_2)])
    write_table(
        "tab_performance",
        ["Model", "Macro-F1", "Bal. acc.", "Acc.",
         "F1-J", "F1-D", "AUC-J", "AUC-D"],
        rows, "lccccccc",
        "Out-of-sample performance of the three-state classifier, 2020--2026. "
        "All models are trained on expanding windows with a one-year validation "
        "block and a five-day purge. Metrics pool the seven test years.",
        "tab:performance",
        note="Macro-F1 averages the three class-specific F1 scores. Balanced "
             "accuracy averages the three class-specific recalls. AUC is one-vs-rest.",
    )

    # ------------------------------------------------------------------
    # By-year performance
    # ------------------------------------------------------------------
    by = pd.read_csv(OUT / "mc_metrics_by_year_cls.csv")
    by = by[by.model == "lgbm"].sort_values("year")
    rows = []
    for _, r in by.iterrows():
        stress_days = int(r["true_1"] + r["true_2"])
        rows.append([str(int(r["year"])), str(int(r["n"])), str(stress_days),
                     fmt(r["macro_f1"]), fmt(r["balanced_acc"]), fmt(r["f1_1"]),
                     fmt(r["f1_2"]), fmt(r["auc_1"]), fmt(r["auc_2"])])
    write_table(
        "tab_by_year",
        ["Year", "N", "Stress", "Macro-F1", "Bal. acc.",
         "F1-J", "F1-D", "AUC-J", "AUC-D"],
        rows, "ccccccccc",
        "Per-year out-of-sample performance of the LightGBM classifier.",
        "tab:by_year",
        note="Stress days are the number of jump-stress and diffusion-stress days "
             "in the test year. A missing diffusion class in a year makes the "
             "corresponding F1 and AUC undefined; this occurs in 2023.",
    )

    # ------------------------------------------------------------------
    # Ablation
    # ------------------------------------------------------------------
    ab = pd.read_csv(OUT / "mc_ablation_cls.csv")
    ab = ab[~ab.config.isin(["minus_implied", "minus_liquidity", "minus_cross",
                             "minus_macro", "minus_technical"])]
    name_map = {"Full": "Full jump--rough model",
                "minus_volatility": "Without volatility block",
                "minus_jump": "Without jump block",
                "minus_rough": "Without roughness block",
                "definition_free": "Without direct state variables"}
    rows = []
    for _, r in ab.iterrows():
        rows.append([name_map.get(r.config, r.config), str(int(r.n_features)),
                     fmt(r.macro_f1), fmt(r.balanced_acc), fmt(r.f1_1),
                     fmt(r.f1_2), fmt(r.auc_1), fmt(r.auc_2)])
    write_table(
        "tab_ablation",
        ["Specification", "N", "Macro-F1", "Bal. acc.",
         "F1-J", "F1-D", "AUC-J", "AUC-D"],
        rows, "lccccccc",
        "Feature-block ablation. Each row removes one block from the full "
        "jump--rough model and re-estimates the walk-forward classifier.",
        "tab:ablation",
        note="The definition-free specification removes the five-day realized "
             "variance, the jump share, jump counts, jump indicators, and the "
             "five-day realized-volatility ratio.",
    )

    # ------------------------------------------------------------------
    # Event validation
    # ------------------------------------------------------------------
    ev = pd.read_csv(OUT / "episode_table.csv")
    rows = []
    for _, r in ev.iterrows():
        off = r.first_alert_offset
        if pd.isna(off):
            off_s = "--"
        else:
            off_s = f"{int(off):+d}" if off != 0 else "0"
        rows.append([r.episode, r.start, fmt(r.max_p_stress),
                     off_s, r.pred_type_at_peak, r.realized_type_at_peak,
                     "Yes" if int(r.detected) else "No"])
    write_table(
        "tab_events",
        ["Episode", "Start", "Max $P$", "Alert", "Pred. type", "Real. type", "Detected"],
        rows, "llcccccc",
        "Event-level validation. The window starts five trading days before the "
        "episode and ends at the episode end. ``First alert'' is the first day "
        "with $P(\\mathrm{stress})\\geq 0.8$; negative values indicate a lead.",
        "tab:events",
        size=r"\footnotesize",
        wide=True,
        note="Detected is defined as a maximum stress probability of at least 0.8 "
             "within the episode window. The predicted and realized types are "
             "recorded on the day of the maximum stress probability.",
    )

    # ------------------------------------------------------------------
    # Threshold robustness
    # ------------------------------------------------------------------
    rb = pd.read_csv(OUT / "mc_threshold_robustness.csv")
    rows = []
    for _, r in rb.iterrows():
        rows.append([f"{r.rv_q:.2f}", f"{r.jump_q:.2f}", fmt(r.macro_f1),
                     fmt(r.balanced_acc), fmt(r.f1_1), fmt(r.f1_2),
                     fmt(r.auc_1), fmt(r.auc_2)])
    write_table(
        "tab_robust",
        ["RV q", "Jump q", "Macro-F1", "Bal. acc.",
         "F1-J", "F1-D", "AUC-J", "AUC-D"],
        rows, "cccccccc",
        "Robustness to the state-definition thresholds.",
        "tab:robust",
        note="The baseline used in the paper is the 0.80 RV quantile and the 0.60 "
             "jump-share quantile. The 0.90/0.60 definition leaves too few "
             "diffusion-stress days for stable estimation.",
    )

    # ------------------------------------------------------------------
    # One-day-ahead
    # ------------------------------------------------------------------
    nx = pd.read_csv(OUT / "mc_metrics_cls_next1.csv")
    keep = ["rule", "lgbm", "rf", "logit_small", "ensemble"]
    label_map = {"rule": "Persistence", "lgbm": "LightGBM", "rf": "Random forest",
                 "logit_small": "Multinomial logit", "ensemble": "Equal-weight ensemble"}
    rows = []
    for model in keep:
        sub = nx[nx.model == model]
        if len(sub) == 0:
            continue
        r = sub.iloc[0]
        rows.append([label_map[model], fmt(r.macro_f1), fmt(r.balanced_acc),
                     fmt(r.f1_1), fmt(r.f1_2), fmt(r.auc_1), fmt(r.auc_2)])
    write_table(
        "tab_next1",
        ["Model", "Macro-F1", "Bal. acc.", "F1-J", "F1-D",
         "AUC-J", "AUC-D"],
        rows, "lcccccc",
        "One-day-ahead state prediction. Features at day $t$ predict the state at "
        "$t+1$. The persistence row uses today's state as the forecast.",
        "tab:next1",
    )

    # ------------------------------------------------------------------
    # Transition matrix
    # ------------------------------------------------------------------
    tm = pd.read_csv(OUT / "transition_matrix.csv", index_col=0)
    rows = []
    for i, name in enumerate(m.STATE_NAMES):
        vals = [fmt(tm.iloc[i, j], 3) for j in range(3)]
        rows.append([name] + vals)
    write_table(
        "tab_transition",
        ["From / to", "Calm", "Jump stress", "Diffusion stress"],
        rows, "lccc",
        "Daily state transition probabilities.",
        "tab:transition",
        note="Rows sum to one. The matrix is computed on the full 2015--2026 sample.",
    )

    # ------------------------------------------------------------------
    # Summary statistics (appendix)
    # ------------------------------------------------------------------
    ss = pd.read_csv(OUT / "table_summary_stats.csv")
    nice = {
        "r": "Daily return", "rv_gk": "Range variance", "rv5": "RV (5d)",
        "rv20": "RV (20d)", "rv60": "RV (60d)", "rvol5": "Realized vol (5d)",
        "rvol20": "Realized vol (20d)", "rvol60": "Realized vol (60d)",
        "rv_ratio_5_20": "RV ratio 5/20", "rv_ratio_20_60": "RV ratio 20/60",
        "realized_skew_20": "Realized skewness", "realized_kurt_20": "Realized kurtosis",
        "semi_ratio_20": "Downside/upside variance", "vol_of_vol_20": "Vol-of-vol",
        "jump25": "Jump indicator 2.5 sigma", "jump40": "Jump indicator 4 sigma",
        "jump_share_20": "Jump share (20d)", "jump_count_20": "Jump count (20d)",
        "jump_count_60": "Jump count (60d)", "jump40_count_60": "Tail-jump count (60d)",
        "max_abs_r_20": "Max absolute return (20d)", "signed_jump_20": "Signed jump share",
        "H": "Roughness H", "H_q1": "H (q = 1)", "H_q2": "H (q = 2)",
        "H_std": "H dispersion", "hawkes_branching": "Hawkes branching ratio",
        "hawkes_mu": "Hawkes baseline intensity", "hawkes_half_life": "Hawkes half-life",
    }
    rows = []
    for _, r in ss.iterrows():
        rows.append([nice.get(r["feature"], esc(r["feature"])), fmt(r["mean"], 4),
                     fmt(r["sd"], 4), fmt(r["p5"], 4), fmt(r["median"], 4),
                     fmt(r["p95"], 4)])
    write_table(
        "tab_summary",
        ["Feature", "Mean", "SD", "P5", "Median", "P95"],
        rows, "lccccc",
        "Summary statistics of the jump--rough features, 2015--2026.",
        "tab:summary",
        size=r"\footnotesize",
        note="The table reports the raw feature values; realized variances are "
             "not annualized here.",
    )

    print("all tables written to", TAB)


if __name__ == "__main__":
    main()
