import sys, importlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

MAIN = Path("/Users/yilewang/workspace/10-projects/27-volatility-identification")
sys.path.insert(0, str(MAIN / "code"))
m = importlib.import_module("04_final_models")
ALL = MAIN / "all_a"
m.PROC = ALL / "data" / "processed"
m.OUT = ALL / "output"
m.OUT.mkdir(parents=True, exist_ok=True)

pred = m.run("cls")
overall, by = m.summarize(pred, "cls")
print("\nAll-A overall:")
print(overall[["model", "macro_f1", "balanced_acc", "accuracy",
               "f1_1", "f1_2", "auc_1", "auc_2"]].round(3).to_string(index=False))

# --- binary stress metrics for LGBM ---
sub = pred[pred.model == "lgbm"].sort_index()
y = sub["y"].astype(int).values
P = sub[["plgbm_0", "plgbm_1", "plgbm_2"]].values
p_stress = P[:, 1] + P[:, 2]
y_stress = (y > 0).astype(int)
bin_met = {
    "n": len(y),
    "stress_share": float(y_stress.mean()),
    "auroc": float(roc_auc_score(y_stress, p_stress)),
    "aupr": float(average_precision_score(y_stress, p_stress)),
    "brier": float(brier_score_loss(y_stress, p_stress)),
}
pd.DataFrame([bin_met]).to_csv(ALL / "output" / "binary_metrics.csv", index=False,
                               encoding="utf-8-sig")
print("\nBinary:", {k: round(v, 3) if isinstance(v, float) else v for k, v in bin_met.items()})

# --- class shares in the modelling sample ---
states = m.load_states("cls")
shares = states.cls.value_counts(normalize=True).sort_index()
print("\nState shares:", {int(k): round(float(v), 3) for k, v in shares.items()})

# --- comparison with CSI 300 ---
csi = pd.read_csv(MAIN / "output" / "mc_metrics_cls.csv")
csi_l = csi[csi.model == "lgbm"].iloc[0]
all_l = overall[overall.model == "lgbm"].iloc[0]
rows = []
for label, r in [("CSI 300", csi_l), ("All A-share", all_l)]:
    rows.append({
        "market": label, "macro_f1": r.macro_f1, "balanced_acc": r.balanced_acc,
        "accuracy": r.accuracy, "f1_jump": r.f1_1, "f1_diffusion": r.f1_2,
        "auc_jump": r.auc_1, "auc_diffusion": r.auc_2,
    })
comp = pd.DataFrame(rows)
comp.to_csv(ALL / "output" / "comparison_csi300_vs_alla.csv", index=False,
            encoding="utf-8-sig")
print("\nComparison:\n", comp.round(3).to_string(index=False))

# --- event table ---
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
rows = []
for name, start, end in EPISODES:
    pos = states.index.searchsorted(pd.Timestamp(start))
    lo = states.index[max(0, pos - 5)]
    real = states.loc[lo:pd.Timestamp(end), "cls"]
    pp = sub.loc[lo:pd.Timestamp(end)]
    if len(pp) == 0:
        continue
    ps = pp["plgbm_1"] + pp["plgbm_2"]
    peak_date = ps.idxmax()
    peak = pp.loc[peak_date]
    pred_type = m.STATE_NAMES[int(np.argmax([peak["plgbm_0"], peak["plgbm_1"], peak["plgbm_2"]]))]
    real_type = m.STATE_NAMES[int(states.loc[peak_date, "cls"])]
    alerts = ps[ps >= 0.80]
    if len(alerts):
        first = alerts.index[0]
        offset = states.index.get_loc(first) - pos
        first_date = first.date().isoformat()
    else:
        offset = np.nan
        first_date = ""
    shares = real.value_counts(normalize=True)
    rows.append({
        "episode": name, "start": start, "end": end,
        "max_p_stress": float(ps.max()), "first_alert_date": first_date,
        "first_alert_offset": offset, "peak_date": peak_date.date().isoformat(),
        "pred_type_at_peak": pred_type, "realized_type_at_peak": real_type,
        "type_match": int(pred_type == real_type),
        "realized_calm": float(shares.get(0.0, 0)),
        "realized_jump": float(shares.get(1.0, 0)),
        "realized_diff": float(shares.get(2.0, 0)),
        "detected": int(ps.max() >= 0.80),
    })
ev = pd.DataFrame(rows)
ev.to_csv(ALL / "output" / "episode_table.csv", index=False, encoding="utf-8-sig")
print("\nEvents:\n", ev.round(3).to_string(index=False))
