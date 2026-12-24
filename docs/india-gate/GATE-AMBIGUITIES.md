# India gate v2: places the text does not settle

Nothing here is resolved. The code has to do something, so each entry says what it does now. Sam decides.
A change must be made before he or Aalef sees any agreement or score output that depends on it.

| # | Question | What the code does now |
|---|---|---|
| 1 | Missing adjudication is called INCONCLUSIVE "before scoring". Is that a verdict, or work still to do? | Refuses to score and records nothing. |
| 2 | Is a pre-scoring INCONCLUSIVE (coverage, reliability, class support) final, or can labels or cohort be revisited? | `score --go` records it and uses the single attempt. |
| 3 | "Report a scoring failure": does a failure before the first prediction use up the attempt? | Failures in the checks do not. Anything after the attempt record does, even with zero predictions. |
| 4 | May an agreed adjudication label be `?` | No: 1 or 0 only. |
| 5 | The guide says leave dominance blank; `sheet.validate` also accepts `?` | Lock refuses `?`. |
| 6 | Is a missing exclusion note fatal? | Lock refuses it. |
| 7 | "Applies each clarification across all his usable chips": cannot be verified by code. | Requires Sam's `yes` per class. He may change triggered-class cells on any chip he did not flag, including ones Aalef flagged. |
| 8 | May notes change in v2? May Aalef change unreviewed cells? | No to both. |
| 9 | Adjudication makes a class 1: may a blank dominant be filled? | No. Dominant is only kept or cleared. |
| 10 | Stop-reason order | Coverage and reliability are read from v1 first. Adjudication is required only if both pass; class support is read from the final sheet. |
| 11 | Bootstrap details: region order, draw call, percentile method | Regions in lexical order; one `rng.integers(0, 7, 7)` per draw; NumPy linear percentiles; mAP interval from the same defined draws. |
| 12 | "Strictly above zero" against float rounding | Each draw's delta is rounded to 12 decimals, so noise around zero cannot turn FAIL into PASS. |
| 13 | "Full map coverage" and "Sam-known rows" for WorldCover | Included chips with a known final call and all 14,400 map pixels nonzero. |
| 14 | The build saved no CRS or transform with each chip | The 10 m window is rebuilt from the item ID's UTM zone and the centre. Tested against a made-up raster with the live indexing steps, not against the real assets. |
| 15 | "Eligible/unknown/positive counts": pooled or per region? | Pooled per class. |
| 16 | The gate pins three code files | The scorer also requires `ben/transfer.py` (class grouping) and `configs/landcover.json` unchanged since 610b103. |
| 17 | LABELLER-GUIDE, AALEF-START-HERE and OPEN-QUESTIONS say 8 regions and 80 IDs; gate v2 says 7 and 71 | Follows the gate. An 80-row Aalef sheet is refused. |
| 18 | The gate forbids AI interpretation before locking but gives no consequence (see PROTOCOL-DEVIATIONS.md). Of the three chips, 0004 and 0016 are in Aalef's subset; 0002 is not. | Treats all three as ordinary chips. |
| 19 | "Sam submits his own before opening Aalef's" | Not provable by code. Lock only requires Sam's hash to exist first. |
