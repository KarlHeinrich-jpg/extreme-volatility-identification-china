# Real-Time Identification of Extreme Volatility States in China's Capital Market

**Manuscript:** *Real-Time Identification of Extreme Volatility States in China's
Capital Market: A Jump–Rough Volatility Machine-Learning Approach*

**Authors:** Qize Li and Yile Wang, School of Economics, Beijing Technology and
Business University, Beijing 100048, China.

**Corresponding author:** Yile Wang, 2401050128@st.btbu.edu.cn

**Repository:** https://github.com/KarlHeinrich-jpg/extreme-volatility-identification-china

**Target journal:** *Risks* (MDPI)

**Status:** Complete empirical draft, compiled with the MDPI `risks` LaTeX
template (30 pages including references and appendix).

---

## Key results

The main analysis uses the CSI 300; a broad all-A-share robustness check uses
the Guozheng A index (sz399317). Both cover 2015–2026, with out-of-sample
evaluation from 2020 to 2026.

| Metric | CSI 300 (main) | All A-share (robustness) |
|---|---:|---:|
| Macro-F1 | 0.803 | 0.848 |
| Balanced accuracy | 0.778 | 0.799 |
| Accuracy | 0.927 | 0.932 |
| F1 jump | 0.827 | 0.865 |
| F1 diffusion | 0.618 | 0.718 |
| AUC jump | 0.966 | 0.979 |
| AUC diffusion | 0.913 | 0.910 |
| Binary AUROC | 0.944 | 0.944 |
| Binary AUPR | 0.874 | 0.924 |
| Binary Brier | 0.050 | 0.048 |
| Episodes detected at P ≥ 0.8 | 9/10 | 10/10 |
| Alerts at or before event start | 6/10 | 7/10 |
| Type match at peak probability | 10/10 | 10/10 |

The model classifies each trading day into **calm**, **jump-driven stress**, and
**diffusion-driven stress**. The state definition uses the trailing 80th
percentile of five-day realized variance and the trailing 60th percentile of the
jump share. The feature set contains 29 volatility, jump, and roughness
features; the classifier is a class-balanced LightGBM model trained in an
expanding-window walk-forward design with a one-year validation block and a
five-day purge.

---

## Data

- **CSI 300 daily OHLCV:** Eastmoney historical market database, 1 December
  2014 to 10 December 2026. The estimation sample is 29 June 2015 to
  18 November 2026 (2,768 trading days).
- **Guozheng A index (sz399317):** broad all-A-share daily OHLCV, Sina Finance
  via AkShare, 2005–2026; the robustness sample is 2015–2026.
- **50ETF QVIX:** option-implied volatility index, 9 February 2015 to
  18 November 2026 (used for description and benchmarking, not in the main
  classifier).
- **Auxiliary series:** China government bond yields (2Y and 10Y), CSI 1000,
  ChiNext, HSI, SHIBOR, margin and northbound data, used for context and
  robustness.
- **Intraday data:** public index histories do not cover the full sample. The
  paper uses daily realized variance and range-based estimators; this is stated
  as a scope condition.

Raw files are in `data/raw/` and `all_a/data/raw/`; the processed feature
matrices are `data/processed/features.csv` and
`all_a/data/processed/features.csv`.

---

## Reproduce

The analysis was run with Python 3.9 and the packages listed in
`requirements.txt`. From the project root:

```bash
# Main CSI 300 pipeline
python code/01_download.py
python code/02_features.py
python code/04_final_models.py
python code/05_shap_events.py
python code/08_latex_tables.py
python code/09_benchmarks.py
python code/10_feature_sets.py

# Significance checks (bootstrap and Diebold-Mariano)
python code/11_significance.py
python code/12_ablation_significance.py

# Broad all-A-share robustness
python all_a/code/02_features_all_a.py
python all_a/code/run_all_a.py
python all_a/code/plot_all_a.py
python all_a/code/make_latex_tables.py
```

`code/03_models.py` contains exploratory binary-onset models that are not used
in the final paper. The final specification is the compact 29-feature
volatility + jump + roughness model in `code/04_final_models.py`.

Compile the manuscript with:

```bash
cd manuscript
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The final PDF is `manuscript/main.pdf` (and a descriptive copy at
`Real-Time_Identification_of_Extreme_Volatility_States_Risks.pdf`).

---

## Broad-market robustness

Section 5.8 of the paper repeats the full pipeline on the Guozheng A index.
The broader market improves macro-F1 from 0.803 to 0.848 and diffusion F1 from
0.618 to 0.718, detects all ten stress episodes, and identifies the 2024
small-cap crisis on the event start date (CSI 300: +11 days). The diffusion AUC
is essentially unchanged (0.910 vs 0.913), and the 2023 rare-class problem
persists. The random forest is the strongest single model on the all-A market
(macro-F1 0.881); LightGBM remains strong. See `all_a/README.md` for details.

---

## Caveats

1. **Daily frequency.** Public intraday index histories for China do not cover
   2015–2026. The paper uses daily realized variance and range-based
   estimators; a 5-minute implementation is left for future work.
2. **Algorithmic labels.** The three states are defined from realized variance
   and jump share. The paper reports a definition-free specification
   (macro-F1 0.599, diffusion AUC 0.827) and a one-day-ahead specification
   (AUC 0.921/0.874) to show that the state type is recoverable from a broader
   jump–rough information set. The labels are a measurement convention, not an
   exogenous ground truth.
3. **Identification, not forecasting.** The one-day-ahead classifier does not
   beat a naive persistence rule in point classification; its value is in
   ranking, attribution, and real-time state probabilities.
4. **Market coverage and policy effects.** The main analysis is CSI 300;
   Section 5.8 adds an all-A-share robustness check. The paper does not
   estimate the causal effect of policy interventions.
5. **Rare-class instability.** In 2021 and 2023 the test years contain very few
   stress days; threshold-based F1 is unstable even though AUC remains high.

---

## Citation

If you use this code or data, please cite the manuscript:

```bibtex
@article{li2026extremevo,
  title   = {Real-Time Identification of Extreme Volatility States in China's
             Capital Market: A Jump--Rough Volatility Machine-Learning Approach},
  author  = {Li, Qize and Wang, Yile},
  journal = {Risks},
  year    = {2026},
  note    = {Manuscript submitted for publication}
}
```

A `CITATION.cff` file is included for GitHub's citation widget.

---

## License

- **Code:** MIT License (see `LICENSE`).
- **Manuscript text and figures:** CC BY 4.0.
- **Data:** derived from public sources (Eastmoney, Sina Finance via AkShare,
  Cboe/CQIIA QVIX). The raw series remain subject to the original providers'
  terms; they are included here for reproducibility.

---

## Submission files

- `manuscript/main.pdf` — compiled 30-page manuscript.
- `manuscript/cover_letter.pdf` — one-page cover letter.
- The LaTeX source is self-contained in `manuscript/`; compile with
  `pdflatex main.tex`, `bibtex main`, and two further `pdflatex` passes.

## File map

```
code/                         main CSI 300 pipeline and analyses
all_a/                        broad all-A-share robustness run
data/raw/                     downloaded CSI 300 and auxiliary CSVs
data/processed/features.csv   model-ready CSI 300 feature matrix
output/                       metrics, predictions, SHAP values, event tables
figures/                      paper and exploratory figures (PDF/PNG)
manuscript/
  main.tex, sections/, tables/, figures/, ref.bib, Definitions/
  main.pdf                    compiled 30-page manuscript
  cover_letter.md             submission cover letter
```
