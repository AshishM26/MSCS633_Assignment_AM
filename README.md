# German Credit fairness experiment

This educational experiment compares two logistic regression models on the UCI German Credit dataset using IBM AI Fairness 360 (AIF360) Reweighing. It is not a lending system. It was run on Apple Silicon macOS with Python 3.11. The original dataset and historical labels are not reliable ground truth about people.

## Reproduce on macOS

```sh
cd '/Users/ashishmahajan/WorkSpace/MS_UC/Advance Artificial Intelligence/MSCS633_Assignment_AM'
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_german_credit.py
PYTHONPATH=src python -m fairness_lab.run 2>&1 | tee results/experiment_console.txt
PYTHONPATH=src python -m pytest -q
```

To refresh the manifest after using `tee` (which writes asynchronously):

```sh
PYTHONPATH=src python -c 'from fairness_lab.run import manifest; manifest("results")'
```

For an independent run, use `PYTHONPATH=src python -m fairness_lab.run --seed 42 --test-size 0.30 --output-dir /tmp/german-credit-repeat`. AIF360 may warn that optional TensorFlow and fairlearn algorithms are unavailable; they are not needed for Reweighing. See `data/README.md` for offline data and provenance. The main output is `results/metrics.json`, CSV tables, charts, interpretation, console output, and manifest. Screenshot steps are in `evidence/SCREENSHOTS.md`.

## Design and meaning

We explicitly use age <25 as unprivileged and >=25 as privileged; the AIF360 GermanDataset default uses >25. The raw 1 (good credit) maps to favorable 1; raw 2 (bad credit) maps to 0. Age and personal status are excluded from both classifiers but age group is retained separately for measurement and reweighing. Other proxy features can remain. We split records by age group and label before fitting any encoder, scaler, model, or mitigation. Both models use the same train and untouched test rows and a 0.5 threshold. Reweighing learns group/label weights on training data only and supplies these as classifier sample weights; it does not change labels or test weights.

SPD is the difference in predicted favorable rates (under 25 minus 25+); DI is their ratio (under 25 divided by 25+). EOD is the true-positive-rate difference; AOD is the average of true-positive-rate and false-positive-rate differences, all under 25 minus 25+. Their parity ideals are 0, 1, 0, and 0 respectively. Smaller distance from an ideal is one measurement of group parity, not proof of ethical or legal fairness. Accuracy and fairness address different properties, and fairness metrics can conflict. Training label disparity before/after reweighing is separate from prediction disparity on the held-out test set. Small subgroups, historic labels, proxies, the chosen cutoff, and a single dataset/split limit conclusions.

See `paper/paper_outline.md`; the paper remains pending review of results and the student's views. Sources: [UCI dataset](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data), [AIF360](https://github.com/Trusted-AI/AIF360), [Reweighing implementation](https://github.com/Trusted-AI/AIF360/blob/main/aif360/algorithms/preprocessing/reweighing.py).
