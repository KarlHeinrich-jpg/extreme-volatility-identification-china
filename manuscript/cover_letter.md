Dear Editor,

Please consider the enclosed manuscript, "Real-Time Identification of Extreme
Volatility States in China's Capital Market: A Jump–Rough Volatility
Machine-Learning Approach," for publication in *Risks*.

The paper addresses a practical problem in financial stability: extreme
volatility is not a single state, and stabilization policy must distinguish
jump-driven from diffusion-driven stress before choosing a tool. We propose a
reproducible three-state typology and a compact jump–rough feature set, and we
evaluate a walk-forward LightGBM classifier on daily CSI 300 data from 2015 to
2026. Out of sample, the classifier attains a macro-F1 of 0.803, balanced
accuracy of 0.778, and one-vs-rest AUCs of 0.966 and 0.913 for jump and
diffusion stress. The binary stress probability has an AUROC of 0.944 and a
Brier score of 0.050. Nine of ten major stress episodes are detected at a
probability of at least 0.8, six alerts occur at or before the event start, and
the predicted stress type matches the realized type on the day of maximum
probability in all ten episodes. SHAP attribution shows that jump features
account for about 38% of the explanatory weight in both stress states, whereas
roughness features contribute 3–10%.

The manuscript fits the scope of *Risks* because it develops and validates a
risk-identification framework that combines risk measurement, machine learning,
and interpretability, and it draws out the implications for state-contingent
stabilization policy and exit design. The
paper is original, is not under consideration elsewhere, and has no conflicts
of interest. The data are from public sources, and the code is available from
the author on request.

I would be grateful for your consideration.

Sincerely,

Qize Li and Yile Wang
School of Economics
Beijing Technology and Business University
Beijing 100048, China
liqize@btbu.edu.cn; 2401050128@st.btbu.edu.cn
