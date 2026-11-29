# Evidence-ready paper outline (not a final paper)

1. Introduction: AI's benefits and ethical consequences in business and society; articulate a thesis after reviewing the actual experiment.
2. Define individual fairness and group fairness. Discuss cultural, social, legal (jurisdiction-specific), and ethical tradeoffs and disagreements over group boundaries.
3. Threats: privacy, cyberattacks, poisoning, adversarial attacks, disinformation and automated discrimination; connect threats to affected stakeholders.
4. Lending example: explain real consequences, historical labels, alternative explanations, human review and appeal.
5. Methods: describe UCI dataset, <25 versus >=25 threshold, labels, train/test split, train-only preprocessing and AIF360 Reweighing. Explain why protected attributes can be measured without using them as decision features. Cite the dataset and toolkit.
6. Results: insert reviewed values from `../results/metrics_comparison.csv`, group counts and group metrics; include authentic screenshots and cite chart files. Explain metric directions and any conflicting results. Contrast weighted training labels with held-out predictions.
7. Governance: inclusive participation, representativeness, auditing of labels and proxies, documentation, independent review, monitoring, recourse and accountability. Bias cannot be assumed eliminated.
8. Limitations and conclusion: small subgroups, age cutoff, measurement quality, competing fairness definitions, one dataset/split, legal context and non-production status. Integrate the student's own viewpoint before writing the final paper.

Potential scholarly sources (verify details before final citation): Bellamy et al. (2019), https://doi.org/10.1147/JRD.2019.2942287; Kamiran & Calders (2012), https://doi.org/10.1007/s10115-011-0463-8; Mehrabi et al. (2021), https://doi.org/10.1145/3457607; Hardt et al. (2016), https://papers.nips.cc/paper/6374-equality-of-opportunity-in-supervised-learning. See the textbook Russell & Norvig, Artificial Intelligence: A Modern Approach, 4th ed., chapters 27–28. Confirm publication metadata and peer-review status before use.
