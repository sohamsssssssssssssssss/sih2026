# India gate v2: scoring runbook

Run everything from the `feat/india-gate-score` worktree with the code committed. The real paths are fixed
in the code: sheets and chips in `~/sih2026-india-gate`, attempt record `~/.satquery/india-gate-v2.attempt.json`,
aggregate result `results/india-gate-v2/` in this worktree. No command takes a data path.

## Before anyone finishes

- Aalef's sheet must hold exactly the 71 IDs in `aalef-subset-v2.json` (no Leh rows). Every excluded row needs a
  note. A chip with no image is `cloud_or_nodata=1`. `dominant_class` is blank or a class marked 1, never `?`.

## 1. Lock the originals

1. Sam: press Finish in the labelling page. It writes `v1/sam.csv` and `v1/sam.csv.sha256`.
2. Sam, after that: put Aalef's submitted file at `~/sih2026-india-gate/labels/india-gate/v1/aalef.csv`.

```sh
cd ~/sih2026-india-score
PY=.venv/bin/python
$PY -m tools.india_gate.adjudicate check aalef ~/sih2026-india-gate/labels/india-gate/v1/aalef.csv
$PY -m tools.india_gate.adjudicate lock        # writes aalef.csv.sha256, prints both hashes: keep a copy
$PY -m tools.india_gate.adjudicate agreement
```

A `check` or `lock` refusal is fixed by the rater who made the file, before it is locked.

`agreement` shows, per class: `sufficient`, `adjudicate` or `insufficient_support`.
If any class is `insufficient_support`, go to step 3 (the verdict is INCONCLUSIVE; the model is not run).

## 2. Adjudication (only if a class says `adjudicate`)

```sh
$PY -m tools.india_gate.adjudicate sheet       # v2/adjudication.csv and v2/clarifications.csv
```

Sam and Aalef together fill `final_label` (1 or 0) using only the images and the guide, and one
`clarification` per class. Then:

```sh
$PY -m tools.india_gate.adjudicate apply       # v2/sam.csv and v2/aalef.csv = v1 plus the agreed calls
```

Sam edits `v2/sam.csv`: only the `<class>_present` columns of the triggered classes, across all his usable
chips. Save as CSV. If a changed class was the dominant and is no longer 1, blank `dominant_class`. Notes,
flags and other columns stay. When done, he writes `yes` in `applied_to_all_usable_chips` for each class.

```sh
$PY -m tools.india_gate.adjudicate lock-final  # writes v2/FINAL.sha256
```

## 3. Score, once

```sh
$PY -m tools.india_gate.score                  # all checks; loads the model on a made-up chip; consumes nothing
$PY -m tools.india_gate.score --go             # the single attempt
```

The first command needs the network (ESA WorldCover windows) and the pinned checkpoint. Run it until it
says the checks passed, then run `--go` without changing anything.

**If it prints NOT READY TO SCORE with INCONCLUSIVE reasons, stop.** `--go` would record that verdict and use
the single attempt. Settle item 2 of GATE-AMBIGUITIES.md first.

`--go` writes the attempt record before the first prediction. A crash after that still uses the attempt:
the report says INVALID RUN, and a new attempt needs a new sealed gate and cohort. Never delete the record.

## 4. Afterwards

- Private (ignored): `~/sih2026-india-gate/labels/india-gate/score/` holds raw predictions, WorldCover counts
  and a report copy.
- Commit `results/india-gate-v2/` (aggregates and hashes only, no individual label).
