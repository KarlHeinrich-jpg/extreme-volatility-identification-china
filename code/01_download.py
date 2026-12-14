"""Download daily market data for the extreme-volatility identification paper.

Sources
-------
- Eastmoney push2his kline API: index/ETF daily OHLCV, 2014-12 to present.
- AkShare: QVIX option-implied volatility indices, SHIBOR, CGB yields,
  northbound flows, margin balances.
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import pandas as pd
import requests

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

START = "20141201"
END = "20261210"
BASE = "https://push2his.eastmoney.com/api/qt/stock/kline/get"

INDICES = {
    "csi300": ("1.000300", "CSI 300"),
    "sse50": ("1.000016", "SSE 50"),
    "csi500": ("1.000905", "CSI 500"),
    "csi1000": ("1.000852", "CSI 1000"),
    "chinext": ("0.399006", "ChiNext"),
    "sse": ("1.000001", "SSE Composite"),
    "star50": ("1.000688", "STAR 50"),
    "hsi": ("100.HSI", "Hang Seng"),
}
ETFS = {"etf50": ("1.510050", "SSE 50 ETF"), "etf300": ("1.510300", "CSI 300 ETF")}


def fetch_eastmoney(secid: str, start: str = START, end: str = END) -> pd.DataFrame:
    params = {
        "secid": secid,
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "klt": "101",
        "fqt": "1",
        "beg": start,
        "end": end,
    }
    last_err = None
    for attempt in range(5):
        try:
            resp = requests.get(BASE, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json().get("data")
            if not data or not data.get("klines"):
                raise ValueError(f"no data for {secid}")
            rows = [line.split(",") for line in data["klines"]]
            cols = [
                "date", "open", "close", "high", "low", "volume", "amount",
                "amplitude", "pct_chg", "change", "turnover",
            ]
            df = pd.DataFrame(rows, columns=cols)
            df["date"] = pd.to_datetime(df["date"])
            for c in cols[1:]:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            return df.sort_values("date").reset_index(drop=True)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"failed {secid}: {last_err}")


def save(df: pd.DataFrame, name: str) -> None:
    path = RAW / f"{name}.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"saved {path.name}: {df.shape}, {df['date'].min().date()} -> {df['date'].max().date()}")


def main() -> None:
    for key, (secid, label) in {**INDICES, **ETFS}.items():
        df = fetch_eastmoney(secid)
        df["label"] = label
        save(df, key)

    import akshare as ak

    qvix_map = {
        "qvix50": ak.index_option_50etf_qvix,
        "qvix300": ak.index_option_300etf_qvix,
        "qvix500": ak.index_option_500etf_qvix,
    }
    for key, func in qvix_map.items():
        try:
            df = func()
            df["date"] = pd.to_datetime(df["date"])
            df = df.dropna(subset=["close"]).sort_values("date").reset_index(drop=True)
            save(df[["date", "open", "high", "low", "close"]], key)
        except Exception as exc:  # noqa: BLE001
            print(f"{key} failed: {exc}")

    # SHIBOR: overnight and 1-week
    try:
        shibor = ak.macro_china_shibor_all()
        shibor["date"] = pd.to_datetime(shibor["日期"])
        shibor = shibor.sort_values("date").reset_index(drop=True)
        out = shibor[["date", "O/N-定价", "1W-定价", "3M-定价"]].copy()
        out.columns = ["date", "shibor_on", "shibor_1w", "shibor_3m"]
        save(out, "shibor")
    except Exception as exc:  # noqa: BLE001
        print(f"shibor failed: {exc}")

    # China government bond yields
    try:
        bond = ak.bond_zh_us_rate(start_date="20150101", end_date=END)
        bond["date"] = pd.to_datetime(bond["日期"])
        out = bond[["date", "中国国债收益率2年", "中国国债收益率10年",
                    "中国国债收益率10年-2年"]].copy()
        out.columns = ["date", "cgb2y", "cgb10y", "term_spread"]
        save(out.dropna(subset=["cgb10y"]), "cgb")
    except Exception as exc:  # noqa: BLE001
        print(f"cgb failed: {exc}")

    # Northbound flows (daily disclosure ceased in Aug 2024; values NaN afterwards)
    try:
        nb = ak.stock_hsgt_hist_em(symbol="北向资金")
        nb["date"] = pd.to_datetime(nb["日期"])
        out = nb[["date", "当日成交净买额"]].copy()
        out.columns = ["date", "northbound_net"]
        save(out, "northbound")
    except Exception as exc:  # noqa: BLE001
        print(f"northbound failed: {exc}")

    # Margin financing (SSE); keep whatever history is available
    try:
        mg = ak.stock_margin_sse(start_date="20150101", end_date=END)
        mg["date"] = pd.to_datetime(mg["信用交易日期"], format="%Y%m%d")
        out = mg[["date", "融资余额", "融资买入额", "融资融券余额"]].copy()
        out.columns = ["date", "margin_balance", "margin_buy", "margin_total"]
        save(out.sort_values("date"), "margin_sse")
    except Exception as exc:  # noqa: BLE001
        print(f"margin failed: {exc}")

    meta = {"indices": INDICES, "etfs": ETFS, "start": START, "end": END}
    (RAW / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                   encoding="utf-8")


if __name__ == "__main__":
    main()
