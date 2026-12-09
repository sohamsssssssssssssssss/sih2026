# CHANGE-V2 reproduction (checkpoint-saving rerun)

**Rule** (stated in commit `729b2ad` before the rerun): the retrained model is the gated model only if it passes all four CHANGE-V2 conditions and its pooled test F1 is within 0.03 of the gated run's 0.559. Otherwise it is not shipped.

**Outcome: reproduced.** Kaggle T4, code commit `729b2ad`. Gate PASS, pooled test F1 0.5586 against 0.5586 (difference 0.0000), per-city counts identical to `results/change-v2/`. `.venv/bin/python -m change.repro_check results/change-v2/results.json results/change-v2-repro/results.json` exits 0.

**Checkpoint** `change-v2.pt` (private, never committed): SHA-256 `83753d3eb922f87740c50a563b91ec0c91667f9da277facb758295528320917d`. Selected epoch 31, probability threshold 0.08.

`REPORT.md`, `results.json` and `selection.json` are the unedited Kaggle outputs. `results/change-v2/` is unchanged.
