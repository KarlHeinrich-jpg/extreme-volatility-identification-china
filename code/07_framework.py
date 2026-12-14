import sys
sys.path.insert(0, "/Users/yilewang/.zcode/skills/yile-paper-style/scripts")
from framework_diagram import pipeline_diagram

stages = [
    {"title": "1. Data inputs",
     "items": ["CSI 300 daily OHLC, 2015–2026",
               "50ETF QVIX option-implied volatility",
               "Trading calendar and Chinese holidays"],
     "color": "#D9EAD3", "arrow": "Feature engineering"},
    {"title": "2. Jump–rough feature set",
     "items": ["Volatility: RV, semivariance, skewness, kurtosis",
               "Jumps: jump share, jump counts, signed jumps",
               "Clustering: Hawkes branching ratio and half-life",
               "Roughness: log-moment H, H dispersion"],
     "color": "#CFE2F3", "arrow": "Walk-forward training"},
    {"title": "3. Three-state classifier",
     "items": ["State labels from trailing RV and jump-share quantiles",
               "LightGBM multiclass (calm / jump / diffusion)",
               "Expanding window, one-year validation, 5-day purge",
               "Class-balanced sample weights"],
     "color": "#FCE5CD", "arrow": "Daily probabilities"},
    {"title": "4. Real-time identification",
     "items": ["P(calm), P(jump stress), P(diffusion stress)",
               "Stress probability = P(jump) + P(diffusion)",
               "SHAP attribution by state"],
     "color": "#EAD1DC", "arrow": "Policy mapping"},
    {"title": "5. Policy layer",
     "items": ["State-contingent tool activation",
               "Monitoring and expectation guidance",
               "Exit and taper triggers"],
     "color": "#D9D2E9"},
]
pipeline_diagram(stages, "figures/fig_framework.pdf", orientation="vertical",
                 box_width=7.2, box_height=1.55, gap=0.52,
                 figsize=(8.4, 9.4), base_font=9)
pipeline_diagram(stages, "figures/fig_framework.png", orientation="vertical",
                 box_width=7.2, box_height=1.55, gap=0.52,
                 figsize=(8.4, 9.4), base_font=9)
print("done")
