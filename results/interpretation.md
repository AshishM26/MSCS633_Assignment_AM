# Interpretation

Test set: 300 records. Age <25 is unprivileged; age >=25 is privileged. Raw good-credit labels are historical, not validated truth.

Training label SPD changed from -0.1289 to 0.0000 after weighting. This measures weighted training labels, not test predictions.

For test predictions, differences are unprivileged minus privileged; DI is unprivileged divided by privileged.
- SPD: -0.0767 to 0.0103, closer to its parity ideal of 0.
- DI: 0.9018 to 1.0131, closer to its parity ideal of 1.
- EOD: -0.0452 to -0.0067, closer to its parity ideal of 0.
- AOD: -0.0226 to 0.0730, farther from its parity ideal of 0.

Accuracy: 0.7700 to 0.7600; see metrics_comparison.csv for all predictive metrics.

Small subgroup counts can make rates unstable. Proxy features remain, and omitting age and personal status does not ensure fairness. Metric ideals can conflict. The age cutoff is a design choice; one historical dataset and one split cannot establish ethical or legal fairness. This is educational research, not a production lending system.
