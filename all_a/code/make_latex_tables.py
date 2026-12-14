from pathlib import Path
import pandas as pd

MAIN = Path("/Users/yilewang/workspace/10-projects/27-volatility-identification")
TAB = MAIN / "manuscript" / "tables"
TAB.mkdir(parents=True, exist_ok=True)

comp = pd.read_csv(MAIN / "all_a" / "output" / "comparison_csi300_vs_alla.csv")
csi_bin = pd.read_csv(MAIN / "output" / "binary_stress_metrics.csv").iloc[0]
all_bin = pd.read_csv(MAIN / "all_a" / "output" / "binary_metrics.csv").iloc[0]

def row(name, r, aupr, brier):
    return (f"{name} & {r.macro_f1:.3f} & {r.balanced_acc:.3f} & {r.accuracy:.3f} & "
            f"{r.f1_jump:.3f} & {r.f1_diffusion:.3f} & {r.auc_jump:.3f} & "
            f"{r.auc_diffusion:.3f} & {aupr:.3f} & {brier:.3f} \\\\")

lines = [
r"\begin{table}[H]",
r"\centering",
r"\small",
r"\caption{Broad-market comparison of the three-state classifier (LightGBM, pooled 2020--2026). The all-A-share market is the Guozheng A index (sz399317). The binary columns report the stress probability $P(\mathrm{jump})+P(\mathrm{diffusion})$.}",
r"\label{tab:alla_performance}",
r"\resizebox{\textwidth}{!}{%",
r"\begin{tabular}{lccccccccc}",
r"\toprule",
r"Market & Macro-F1 & Bal. acc. & Acc. & F1-J & F1-D & AUC-J & AUC-D & AUPR & Brier \\",
r"\midrule",
row("CSI 300", comp.iloc[0], csi_bin.aupr, csi_bin.brier),
row("All A-share", comp.iloc[1], all_bin.aupr, all_bin.brier),
r"\bottomrule",
r"\end{tabular}",
r"}",
r"\par\vspace{2pt}{\footnotesize F1-J and F1-D are the F1 scores for jump and diffusion stress; AUC is one-vs-rest. AUPR and Brier refer to the binary stress probability.}",
r"\end{table}",
]
(TAB / "tab_alla_performance.tex").write_text("\n".join(lines), encoding="utf-8")

def ev_stats(path):
    ev = pd.read_csv(path)
    det = int(ev.detected.sum())
    atb = int(((ev.first_alert_offset <= 0) & ev.first_alert_offset.notna()).sum())
    mcol = "type_match" if "type_match" in ev.columns else "type_match_at_peak"
    match = int(ev[mcol].sum())
    small = ev[ev.episode.str.contains("small-cap")].iloc[0]
    q4 = ev[ev.episode.str.contains("Q4")].iloc[0]
    return det, atb, match, small.first_alert_offset, q4.max_p_stress

csi = ev_stats(MAIN / "output" / "episode_table.csv")
all_a = ev_stats(MAIN / "all_a" / "output" / "episode_table.csv")

def fmt_off(x):
    if pd.isna(x):
        return "--"
    return f"{int(x):+d}" if x != 0 else "0"

lines = [
r"\begin{table}[H]",
r"\centering",
r"\small",
r"\caption{Event-level comparison. ``Detected'' counts episodes with a maximum stress probability of at least 0.8; ``at/before'' counts first alerts at or before the event start. The last two columns report the first-alert offset for the 2024 small-cap crisis and the maximum stress probability for the 2026 Q4 episode.}",
r"\label{tab:alla_events}",
r"\begin{tabular}{lcccccc}",
r"\toprule",
r"Market & Detected & At/before & Type match & 2024 small-cap & 2026 Q4 max $P$ \\",
r"\midrule",
f"CSI 300 & {csi[0]}/10 & {csi[1]}/10 & {csi[2]}/10 & {fmt_off(csi[3])} & {csi[4]:.3f} \\\\",
f"All A-share & {all_a[0]}/10 & {all_a[1]}/10 & {all_a[2]}/10 & {fmt_off(all_a[3])} & {all_a[4]:.3f} \\\\",
r"\bottomrule",
r"\end{tabular}",
r"\par\vspace{2pt}{\footnotesize Offsets are trading days from the event start; negative values indicate a lead. Type match compares the predicted and realized state on the day of maximum stress probability.}",
r"\end{table}",
]
(TAB / "tab_alla_events.tex").write_text("\n".join(lines), encoding="utf-8")
print("tables written")
