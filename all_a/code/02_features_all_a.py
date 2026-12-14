"""Build jump-rough volatility features and extreme-volatility onset labels.

The paper works at the daily frequency because public intraday index histories
for China are not available over 2015-2026. Realized variance is proxied by
daily squared returns and by range-based estimators (Garman-Klass), jumps by
EWMA-standardized large moves, and roughness by the log-moment scaling
estimator applied to daily log realized variance. Option-implied information
comes from the 50ETF QVIX index.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
MAIN_RAW = Path("/Users/yilewang/workspace/10-projects/27-volatility-identification/data/raw")
PROC.mkdir(parents=True, exist_ok=True)

TRADING_DAYS = 252


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_px(name: str) -> pd.DataFrame:
    path = RAW / f"{name}.csv"
    if not path.exists():
        path = MAIN_RAW / f"{name}.csv"
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.drop_duplicates("date").sort_values("date").set_index("date")
    return df


def align_to_master(df: pd.DataFrame, master: pd.DatetimeIndex,
                    max_ffill: int | None = None) -> pd.DataFrame:
    out = df.reindex(master)
    if max_ffill is not None:
        out = out.ffill(limit=max_ffill)
    return out


# ---------------------------------------------------------------------------
# Rough volatility: log-moment scaling estimator
# ---------------------------------------------------------------------------
def rolling_roughness(x: np.ndarray, window: int = 252, min_periods: int = 60,
                      lags: tuple[int, ...] = (1, 2, 3, 5, 8, 13, 21),
                      qs: tuple[int, ...] = (1, 2)) -> tuple[np.ndarray, dict]:
    n = len(x)
    logh = np.log(np.asarray(lags, dtype=float))
    hq: dict[int, np.ndarray] = {}
    for q in qs:
        log_m = np.full((n, len(lags)), np.nan)
        for j, h in enumerate(lags):
            d = np.full(n, np.nan)
            d[h:] = np.abs(x[h:] - x[:-h]) ** q
            log_m[:, j] = np.log(
                pd.Series(d).rolling(window, min_periods=min_periods).mean().values
                + 1e-14
            )
        slopes = np.full(n, np.nan)
        for i in range(n):
            y = log_m[i]
            mask = np.isfinite(y)
            if mask.sum() >= 4:
                slopes[i] = np.polyfit(logh[mask], y[mask], 1)[0]
        hq[q] = slopes / q
    h_avg = np.nanmean(np.vstack([hq[q] for q in qs]), axis=0)
    return h_avg, hq


# ---------------------------------------------------------------------------
# Hawkes branching ratio (exponential kernel), rolling MLE
# ---------------------------------------------------------------------------
def hawkes_mle(day_idx: np.ndarray, horizon: int) -> tuple[float, float, float]:
    """Fit lambda(t)=mu+sum alpha exp(-beta (t-t_i)) on [0, horizon]."""
    times = np.sort(np.asarray(day_idx, dtype=float))
    n = len(times)
    if n < 3:
        return 0.0, n / max(horizon, 1), np.nan

    def negll(theta: np.ndarray) -> float:
        mu, alpha, beta = np.exp(theta)
        if alpha >= beta or mu <= 0 or beta <= 0:
            return 1e10
        a = 0.0
        prev = 0.0
        ll = 0.0
        for t in times:
            a *= np.exp(-beta * (t - prev))
            lam = mu + alpha * a
            if lam <= 0:
                return 1e10
            ll += np.log(lam)
            a += 1.0
            prev = t
        integral = mu * horizon + (alpha / beta) * np.sum(
            1.0 - np.exp(-beta * (horizon - times))
        )
        return -(ll - integral)

    x0 = np.log([max(n / horizon * 0.4, 1e-3), 0.3, 1.2])
    try:
        res = minimize(negll, x0=x0, method="L-BFGS-B",
                       bounds=[(-9, 2), (-9, 2), (-9, 3)],
                       options={"maxiter": 200})
        mu, alpha, beta = np.exp(res.x)
        if not np.isfinite(res.fun) or alpha >= beta:
            return 0.0, n / max(horizon, 1), np.nan
        return float(alpha / beta), float(mu), float(beta)
    except Exception:  # noqa: BLE001
        return 0.0, n / max(horizon, 1), np.nan


def rolling_hawkes(events: pd.Series, window: int = 252, min_periods: int = 60,
                   step: int = 5) -> pd.DataFrame:
    n = len(events)
    out = np.full((n, 3), np.nan)
    arr = events.values.astype(bool)
    for end in range(min_periods - 1, n, step):
        start = max(0, end - window + 1)
        idx = np.where(arr[start:end + 1])[0]
        horizon = end - start
        br, mu, beta = hawkes_mle(idx, horizon)
        out[end] = [br, mu, beta]
    df = pd.DataFrame(out, index=events.index,
                      columns=["hawkes_branching", "hawkes_mu", "hawkes_beta"])
    df = df.ffill(limit=step)
    df["hawkes_half_life"] = np.log(2) / df["hawkes_beta"]
    return df


# ---------------------------------------------------------------------------
# Feature construction
# ---------------------------------------------------------------------------
def build_features() -> pd.DataFrame:
    px = load_px("all_a")
    master = px.index

    close = px["close"]
    open_ = px["open"]
    high = px["high"]
    low = px["low"]
    amount = px["amount"]
    volume = px["volume"]

    r = np.log(close / close.shift(1))

    # --- range-based daily variance -------------------------------------
    hl = np.log(high / low)
    co = np.log(close / open_)
    rv_gk = 0.5 * hl ** 2 - (2 * np.log(2) - 1) * co ** 2
    rv_gk = rv_gk.clip(lower=1e-10)
    rv_park = hl ** 2 / (4 * np.log(2))
    rv_rs = (np.log(high / close) * np.log(high / open_)
             + np.log(low / close) * np.log(low / open_))
    rv_rs = rv_rs.clip(lower=1e-10)

    rv = r ** 2
    rv5 = rv.rolling(5).sum()
    rv20 = rv.rolling(20).sum()
    rv60 = rv.rolling(60).sum()
    rv22_ann = rv.rolling(22).sum() * TRADING_DAYS / 22
    rv5_ann = rv5 * TRADING_DAYS / 5
    rv20_ann = rv20 * TRADING_DAYS / 20
    rv60_ann = rv60 * TRADING_DAYS / 60

    # --- jumps: rolling-volatility-standardized large moves -------------
    # A 60-day rolling standard deviation is used instead of an EWMA so that
    # the threshold does not collapse immediately after a volatility spike.
    sigma = r.rolling(60).std().shift(1)
    jump25 = (r.abs() > 2.5 * sigma).astype(float)
    jump40 = (r.abs() > 4.0 * sigma).astype(float)
    jump25 = jump25.where(sigma.notna(), 0.0)
    jump40 = jump40.where(sigma.notna(), 0.0)
    jump_var = rv * jump25
    jump_share_20 = jump_var.rolling(20).sum() / rv20
    jump_count_20 = jump25.rolling(20).sum()
    jump_count_60 = jump25.rolling(60).sum()
    jump40_count_60 = jump40.rolling(60).sum()
    max_abs_r_20 = r.abs().rolling(20).max()
    signed_jump_20 = (rv * np.sign(r) * jump25).rolling(20).sum() / rv20

    # --- realized moments ------------------------------------------------
    m2 = rv.rolling(20).sum()
    m3 = (r ** 3).rolling(20).sum()
    m4 = (r ** 4).rolling(20).sum()
    realized_skew_20 = np.sqrt(20) * m3 / (m2 ** 1.5 + 1e-12)
    realized_kurt_20 = 20 * m4 / (m2 ** 2 + 1e-12)
    downside_var_20 = (rv * (r < 0)).rolling(20).sum()
    upside_var_20 = (rv * (r > 0)).rolling(20).sum()
    semi_ratio_20 = downside_var_20 / (upside_var_20 + 1e-12)

    vol_of_vol_20 = rv5.rolling(20).std() / (rv5.rolling(20).mean() + 1e-12)

    # --- rough volatility ------------------------------------------------
    x = np.log(rv_gk.values + 1e-12)
    h_avg, hq = rolling_roughness(x)
    rough = pd.DataFrame({"H": h_avg, "H_q1": hq[1], "H_q2": hq[2]},
                         index=master)
    rough["H_std"] = rough[["H_q1", "H_q2"]].std(axis=1)

    # --- Hawkes ----------------------------------------------------------
    hawkes = rolling_hawkes(pd.Series(jump25.values, index=master))

    # --- QVIX ------------------------------------------------------------
    qvix = load_px("qvix50")
    qvix = qvix[~qvix.index.duplicated(keep="last")].reindex(master).ffill(limit=3)
    q = qvix["close"].astype(float)
    qvix_chg1 = q.diff()
    qvix_chg5 = q.diff(5)
    qvix_ret5 = q / q.shift(5) - 1
    qvix_pct = q.rolling(252, min_periods=60).rank(pct=True)
    vrp = (q / 100.0) ** 2 - rv22_ann
    implied_realized_ratio = (q / 100.0) / np.sqrt(rv22_ann + 1e-12)
    cov_qr = (qvix_chg1 * r).rolling(60).mean() - \
        qvix_chg1.rolling(60).mean() * r.rolling(60).mean()
    var_r = r.rolling(60).var()
    qvix_beta_down = cov_qr / (var_r + 1e-12)

    # --- liquidity -------------------------------------------------------
    amihud = (r.abs() / (amount + 1.0)).rolling(20).mean() * 1e10
    amount_ratio = amount / amount.rolling(20).mean()
    volume_ratio = volume / volume.rolling(20).mean()

    etf = load_px("etf300")
    etf = etf.reindex(master).ffill(limit=3)
    etf_amount_ratio = etf["amount"] / etf["amount"].rolling(20).mean()
    etf_volume_growth = etf["volume"] / etf["volume"].shift(5) - 1

    # --- cross-market ----------------------------------------------------
    csi1000 = load_px("csi1000").reindex(master).ffill(limit=3)
    chinext = load_px("chinext").reindex(master).ffill(limit=3)
    hsi = load_px("hsi").reindex(master).ffill(limit=3)

    r1000 = np.log(csi1000["close"] / csi1000["close"].shift(1))
    rchinext = np.log(chinext["close"] / chinext["close"].shift(1))
    rhsi = np.log(hsi["close"] / hsi["close"].shift(1))
    rv1000_20 = (r1000 ** 2).rolling(20).sum()
    rvchinext_20 = (rchinext ** 2).rolling(20).sum()
    rvhsi_20 = (rhsi ** 2).rolling(20).sum()
    dispersion_1000 = np.log((rv1000_20 + 1e-12) / (rv20 + 1e-12))
    dispersion_chinext = np.log((rvchinext_20 + 1e-12) / (rv20 + 1e-12))
    corr_hsi_60 = r.rolling(60).corr(rhsi)
    cov_hsi = (r * rhsi).rolling(60).mean() - r.rolling(60).mean() * rhsi.rolling(60).mean()
    beta_hsi_60 = cov_hsi / (rhsi.rolling(60).var() + 1e-12)
    mom_hsi_5 = np.log(hsi["close"] / hsi["close"].shift(5))
    mom_hsi_20 = np.log(hsi["close"] / hsi["close"].shift(20))

    # --- macro -----------------------------------------------------------
    shibor = load_px("shibor")[["shibor_on", "shibor_1w", "shibor_3m"]]
    shibor = shibor.reindex(master).ffill(limit=10).bfill(limit=5)
    cgb = load_px("cgb")[["cgb2y", "cgb10y", "term_spread"]]
    cgb = cgb.reindex(master).ffill(limit=10).bfill(limit=5)
    d_shibor_on_5 = shibor["shibor_on"].diff(5)
    d_cgb10y_5 = cgb["cgb10y"].diff(5)

    # --- technical -------------------------------------------------------
    mom5 = np.log(close / close.shift(5))
    mom20 = np.log(close / close.shift(20))
    mom60 = np.log(close / close.shift(60))
    dd20 = close / close.rolling(20).max() - 1
    dd60 = close / close.rolling(60).max() - 1
    dist_ma20 = close / close.rolling(20).mean() - 1
    dist_ma60 = close / close.rolling(60).mean() - 1
    above_ma200 = (close > close.rolling(200).mean()).astype(float)

    # --- extended features (not in main model) ---------------------------
    margin = load_px("margin_sse").reindex(master).ffill(limit=5)
    margin_growth_20 = np.log(margin["margin_balance"] / margin["margin_balance"].shift(20))
    nb = load_px("northbound").reindex(master).ffill(limit=5)
    nb20 = nb["northbound_net"].rolling(20).sum()

    feats = pd.DataFrame({
        "r": r, "rv_gk": rv_gk, "rv_park": rv_park, "rv_rs": rv_rs,
        "rv5": rv5, "rv20": rv20, "rv60": rv60,
        "rvol5": np.sqrt(rv5_ann), "rvol20": np.sqrt(rv20_ann),
        "rvol60": np.sqrt(rv60_ann),
        "rv_ratio_5_20": rv5 / (rv20 + 1e-12),
        "rv_ratio_20_60": rv20 / (rv60 + 1e-12),
        "realized_skew_20": realized_skew_20,
        "realized_kurt_20": realized_kurt_20,
        "semi_ratio_20": semi_ratio_20,
        "vol_of_vol_20": vol_of_vol_20,
        "jump25": jump25, "jump40": jump40,
        "jump_share_20": jump_share_20,
        "jump_count_20": jump_count_20,
        "jump_count_60": jump_count_60,
        "jump40_count_60": jump40_count_60,
        "max_abs_r_20": max_abs_r_20,
        "signed_jump_20": signed_jump_20,
        "qvix": q, "qvix_chg1": qvix_chg1, "qvix_chg5": qvix_chg5,
        "qvix_ret5": qvix_ret5, "qvix_pct": qvix_pct,
        "vrp": vrp, "implied_realized_ratio": implied_realized_ratio,
        "qvix_beta_down": qvix_beta_down,
        "amihud": amihud, "amount_ratio": amount_ratio,
        "volume_ratio": volume_ratio,
        "etf_amount_ratio": etf_amount_ratio,
        "etf_volume_growth": etf_volume_growth,
        "rv1000_20": rv1000_20, "rvchinext_20": rvchinext_20,
        "rvhsi_20": rvhsi_20,
        "dispersion_1000": dispersion_1000,
        "dispersion_chinext": dispersion_chinext,
        "corr_hsi_60": corr_hsi_60, "beta_hsi_60": beta_hsi_60,
        "mom_hsi_5": mom_hsi_5, "mom_hsi_20": mom_hsi_20,
        "shibor_on": shibor["shibor_on"],
        "shibor_1w": shibor["shibor_1w"],
        "shibor_3m": shibor["shibor_3m"],
        "d_shibor_on_5": d_shibor_on_5,
        "cgb2y": cgb["cgb2y"], "cgb10y": cgb["cgb10y"],
        "term_spread": cgb["term_spread"],
        "d_cgb10y_5": d_cgb10y_5,
        "mom5": mom5, "mom20": mom20, "mom60": mom60,
        "dd20": dd20, "dd60": dd60,
        "dist_ma20": dist_ma20, "dist_ma60": dist_ma60,
        "above_ma200": above_ma200,
        "margin_growth_20": margin_growth_20,
        "northbound_net_20": nb20,
    }, index=master)

    feats = feats.join(rough).join(hawkes)

    # --- labels ----------------------------------------------------------
    # Trailing extreme threshold, shifted to avoid using current information.
    thr90 = rv5.rolling(756, min_periods=120).quantile(0.90).shift(1)
    thr85 = rv5.rolling(756, min_periods=120).quantile(0.85).shift(1)
    future_rv5 = rv5.shift(-5)
    state = (rv5 > thr90).astype(float)
    future_state = (future_rv5 > thr90).astype(float)
    # onset: not extreme today, extreme within the next five trading days
    onset = ((future_state == 1) & (state == 0)).astype(float)
    onset = onset.where(future_rv5.notna(), np.nan)
    # alternative labels
    thr90_1d = r.abs().rolling(756, min_periods=120).quantile(0.90).shift(1)
    label_1d = (r.abs().shift(-1) > thr90_1d).astype(float)
    label_1d = label_1d.where(r.abs().shift(-1).notna(), np.nan)
    future_rv20 = rv20.shift(-20)
    thr90_20 = rv20.rolling(756, min_periods=120).quantile(0.90).shift(1)
    label_20d = (future_rv20 > thr90_20).astype(float)
    label_20d = label_20d.where(future_rv20.notna(), np.nan)
    fwd_dd5 = close.shift(-5) / close - 1
    label_dd = (fwd_dd5 < -0.05).astype(float)
    label_dd = label_dd.where(fwd_dd5.notna(), np.nan)

    # forward 20-day maximum drawdown
    fwd_min20 = close.shift(-20).rolling(20).min()
    fwd_dd20 = fwd_min20 / close - 1
    label_dd10 = (fwd_dd20 < -0.10).astype(float)
    label_dd10 = label_dd10.where(fwd_dd20.notna(), np.nan)
    label_dd15 = (fwd_dd20 < -0.15).astype(float)
    label_dd15 = label_dd15.where(fwd_dd20.notna(), np.nan)

    # composite stress states: high forward volatility and/or a large decline
    stress_or = ((future_rv5 > thr90) | (fwd_dd5 < -0.05)).astype(float)
    stress_or = stress_or.where(future_rv5.notna() & fwd_dd5.notna(), np.nan)
    stress_and = ((future_rv5 > thr90) & (fwd_dd5 < -0.03)).astype(float)
    stress_and = stress_and.where(future_rv5.notna() & fwd_dd5.notna(), np.nan)

    feats["thr90"] = thr90
    feats["thr85"] = thr85
    feats["future_rv5"] = future_rv5
    feats["state"] = state
    feats["future_state"] = future_state
    feats["label"] = onset
    feats["label_1d"] = label_1d
    feats["label_20d"] = label_20d
    feats["label_dd"] = label_dd
    feats["label_dd10"] = label_dd10
    feats["label_dd15"] = label_dd15
    feats["label_stress_or"] = stress_or
    feats["label_stress_and"] = stress_and
    feats["fwd_ret5"] = fwd_dd5
    feats["fwd_dd20"] = fwd_dd20

    return feats


FEATURE_GROUPS = {
    "volatility": [
        "r", "rv_gk", "rv5", "rv20", "rv60", "rvol5", "rvol20", "rvol60",
        "rv_ratio_5_20", "rv_ratio_20_60", "realized_skew_20",
        "realized_kurt_20", "semi_ratio_20", "vol_of_vol_20",
    ],
    "jump": [
        "jump25", "jump40", "jump_share_20", "jump_count_20",
        "jump_count_60", "jump40_count_60", "max_abs_r_20",
        "signed_jump_20",
    ],
    "rough": ["H", "H_q1", "H_q2", "H_std",
              "hawkes_branching", "hawkes_mu", "hawkes_half_life"],
    "implied": ["qvix", "qvix_chg1", "qvix_chg5", "qvix_ret5", "qvix_pct",
                "vrp", "implied_realized_ratio", "qvix_beta_down"],
    "liquidity": ["amihud", "amount_ratio", "volume_ratio",
                  "etf_amount_ratio", "etf_volume_growth"],
    "cross": ["rv1000_20", "rvchinext_20", "rvhsi_20", "dispersion_1000",
              "dispersion_chinext", "corr_hsi_60", "beta_hsi_60",
              "mom_hsi_5", "mom_hsi_20"],
    "macro": ["cgb2y", "cgb10y", "term_spread", "d_cgb10y_5"],
    "funding_ext": ["shibor_on", "shibor_1w", "shibor_3m", "d_shibor_on_5"],
    "technical": ["mom5", "mom20", "mom60", "dd20", "dd60",
                  "dist_ma20", "dist_ma60", "above_ma200"],
}
EXTENDED = ["margin_growth_20", "northbound_net_20"]

MAIN_GROUPS = ["volatility", "jump", "rough", "implied", "liquidity",
               "cross", "macro", "technical"]


def main_features() -> list[str]:
    return [c for g in MAIN_GROUPS for c in FEATURE_GROUPS[g]]


def main() -> None:
    feats = build_features()
    feats.to_csv(PROC / "features.csv", encoding="utf-8-sig")
    cols = list(FEATURE_GROUPS)
    print("rows", len(feats), "range", feats.index.min().date(), feats.index.max().date())
    print("label base rates:")
    for c in ["label", "label_1d", "label_20d", "label_dd", "state"]:
        s = feats[c].dropna()
        print(f"  {c}: n={len(s)}, rate={s.mean():.3f}")
    print("feature missingness (top 15):")
    print(feats[[c for g in FEATURE_GROUPS.values() for c in g]]
          .isna().mean().sort_values(ascending=False).head(15))
    print("H quantiles:", feats["H"].quantile([0.05, 0.5, 0.95]).round(3).to_dict())
    print("hawkes branching quantiles:",
          feats["hawkes_branching"].quantile([0.05, 0.5, 0.95]).round(3).to_dict())


if __name__ == "__main__":
    main()
