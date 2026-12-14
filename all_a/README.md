# All-A-share robustness run (separate from the CSI 300 paper)

This folder runs the same three-state identification framework on a broad
all-A-share index, keeping the data years and the model specification
unchanged. The existing paper under `manuscript/` is not modified.

## Data

- **Market series:** Guozheng A index (`sz399317`), a broad capitalization-
  weighted index of A-shares listed on the Shanghai and Shenzhen exchanges.
  Daily OHLC and volume from Sina Finance via AkShare, 2005-02-03 to
  2026-12-11. The estimation sample is restricted to 2015-06-01 to 2026-11-18,
  matching the paper.
- **Amount proxy:** `amount = volume × close`. The main jump–rough feature set
  does not use amount; the proxy only feeds the unused liquidity block. A
  Baostock cross-check (`sz.399317`, 2015–2026, actual amount) matches the Sina
  close series to within 0.001 index points and the volume series to within
  6e-8 in relative terms, so the proxy is immaterial for the reported results.
- **Auxiliary series:** QVIX, CSI 1000, ChiNext, HSI, SHIBOR, CGB yields, margin
  and northbound data are loaded from the paper's raw folder; none of them enter
  the main volatility + jump + roughness model.

## Method

The same 29 features, the same state definitions (trailing RV 80% quantile and
jump-share 60% quantile), the same LightGBM specification, and the same
expanding-window walk-forward design (2020–2026, one-year validation, five-day
purge) are used.

## Results

### Three-state performance (LightGBM, pooled 2020–2026)

| Market | Macro-F1 | Balanced acc. | Accuracy | F1 jump | F1 diffusion | AUC jump | AUC diffusion |
|---|---:|---:|---:|---:|---:|---:|---:|
| CSI 300 | 0.803 | 0.778 | 0.927 | 0.827 | 0.618 | 0.966 | 0.913 |
| All A-share | **0.848** | **0.799** | **0.932** | **0.865** | **0.718** | **0.979** | 0.910 |

### Binary stress probability

| Market | Stress share | AUROC | AUPR | Brier |
|---|---:|---:|---:|---:|
| CSI 300 | 18.6% | 0.944 | 0.874 | 0.050 |
| All A-share | 21.9% | 0.944 | **0.924** | **0.048** |

### Event detection

| Market | Detected at P≥0.8 | At or before start | Type match at peak |
|---|---:|---:|---:|
| CSI 300 | 9/10 | 6/10 | 10/10 |
| All A-share | **10/10** | **7/10** | 10/10 |

### State composition (out-of-sample, 2020–2026)

| Market | Calm | Jump stress | Diffusion stress |
|---|---:|---:|---:|
| CSI 300 | 81.4% | 11.6% | 7.0% |
| All A-share | 78.1% | 14.0% | 7.9% |

## Key findings

1. **The broader market is easier to classify.** Macro-F1 rises from 0.803 to
   0.848, balanced accuracy from 0.778 to 0.799, and diffusion F1 from 0.618 to
   0.718. The diffusion AUC is essentially unchanged (0.910 vs 0.913).
2. **Event coverage improves.** The all-A model detects all ten episodes at
   P≥0.8, versus nine for CSI 300. It alerts on the 2024 small-cap crisis on the
   start date (CSI 300: +11 days), detects the 2026 Q4 diffusion episode at
   0.988 (CSI 300: 0.602, below threshold), and flags the 2026 Q3 episode four
   days before the narrative start.
3. **The type classification changes for the 2020 global sell-off.** The all-A
   index is predominantly jump stress in that window (86.4% jump), while CSI 300
   is predominantly diffusion stress (86.4% diffusion). The model follows the
   realized type in each market.
4. **Model ranking is market-dependent.** On all-A, the random forest is the
   strongest single model (macro-F1 0.881, diffusion F1 0.793, AUC-D 0.949);
   LightGBM remains strong (0.848/0.718/0.910). The LGBM hyperparameters were
   fixed for the CSI 300 paper and were not re-tuned for all-A.
5. **The 2023 rare-class anomaly persists.** With one jump-stress day and two
   diffusion-stress days, the 2023 macro-F1 is 0.331. The 2020 diffusion F1 is
   also low (0.235) despite a high diffusion AUC (0.940), reflecting the
   threshold/rare-class instability documented in the paper.

## Caveats

- Guozheng A is a broad cap-weighted index, not a literal equal-weighted
  portfolio of every listed stock. It is the closest public daily series to
  "all A-shares" with full 2015–2026 coverage.
- The amount proxy is not used in the main model. No results depend on it.
- Event windows and the 0.8 alert threshold are the same as in the paper.
- The existing manuscript and its figures/tables are untouched.

## Files

```
all_a/
  code/02_features_all_a.py   all-A feature matrix
  code/run_all_a.py           walk-forward model, binary metrics, event table
  code/plot_all_a.py          timeline figure
  data/raw/all_a.csv          Guozheng A daily OHLCV
  data/processed/features.csv
  output/mc_metrics_cls.csv
  output/mc_metrics_by_year_cls.csv
  output/mc_predictions_cls.csv
  output/binary_metrics.csv
  output/episode_table.csv
  output/comparison_csi300_vs_alla.csv
  figures/all_a_timeline.pdf/.png
```
