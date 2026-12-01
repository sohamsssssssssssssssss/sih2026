# COUNTING-V1 CLARIFICATION: train split shortfall

Registered before any model run. Amends [COUNTING-V1.md](COUNTING-V1.md) for the train split only.

**Rule:** Train only: a class/label cell short of quota takes all images still available after the registered selection order; no refill, no reordering, no relaxation. Observed: train 4,967 of 5,000 (trainstation/present 92 of 125). Select and eval remain strict: any shortfall there stops the freeze. The train set's present/absent counts are recorded exactly in the manifest. Written before any model run; no result has been seen.

This changes train size only (4,967 pairs instead of 5,000). It does not change the seed (17), the select (500) or eval (1,000) quotas, the 1:1 present/absent rule, the image-disjointness rule, the selection order, or the PASS bar.
