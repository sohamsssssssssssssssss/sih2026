# Judge Q&A: 38 hard questions

Prefixes: `integ` = ~/sih2026-integ, `ben` = ~/sih2026-ben, `count` = ~/sih2026-count, `gate` = ~/sih2026-gate. The first 5 are the most dangerous.

## The 5 most dangerous

**1. Does your VQA actually look at the image?**
On the preregistered RSVQA-LR test sample of 400 questions, 8-bit MLX B13 scored 73.25% macro on real images and 61.50% with a constant grey image. The paired gain was 11.75 percentage points (95% CI 7.50–16.00). Base scored 54.50% and train-majority 57.25%. The grey-image condition still gets many answers right, so question cues also contribute. Ask serves B13 on the Mac with `SATQUERY_VQA_MLX=1`. Live VQA at the finale is base Qwen, labelled unverified; 73.25% is the B13 gate result, not loaded live to fit 16 GB.
[Fresh-test gate](../gates/VQA-MAC-FRESH-TEST.md) · [Fresh-test results](../../results/vqa-mac-fresh-test/REPORT.md) · [Mac integration](https://github.com/sohamsssssssssssssssss/sih2026/commit/1273a83ef58c8a4b6857ba1e24c560d3ede4f638)

**2. Why didn't the Mac parity gate pass?**
The CUDA comparison required the Mac base model to produce no extra malformed outputs. In the 8-bit attempt, quantisation flipped a near-tied base answer. The bf16 attempt still produced extra malformed base answers and left only 1.81 GiB available with the app open against a 3 GiB requirement. Both attempts remain failed. The fresh test asks whether the shipped 8-bit B13 model beats the base, train-majority and grey-image controls on held-out RSVQA-LR, and whether it fits the demo. G6 run 2 reached 3.227 GiB minimum available memory, and the test recorded 0 malformed answers and 0.393 s median tool latency.
[8-bit gate](../gates/VQA-MAC-PARITY.md) · [8-bit parity report](../../results/vqa-mac-parity/REPORT.md) · [bf16 gate and near-tie diagnosis](../gates/VQA-MAC-PARITY-ATTEMPT2.md) · [bf16 parity report](../../results/vqa-mac-parity/attempt2/REPORT.md) · [Fresh-test results](../../results/vqa-mac-fresh-test/REPORT.md)

**3. What happens at 10 m?**
On the preregistered LoveDA v3 run at simulated 10 m, pooled presence accuracy was 50.29% for base and 50.43% for B13. Both were degenerate under the registered rule, and neither showed a pooled advantage from real imagery over grey. Building presence was also degenerate for both models. This measures synthetic coarsening on LoveDA. Counting and real ISRO sensor performance remain untested by this experiment.
[Ladder v3 report](../../results/ladder-v3/REPORT.md) · [Ladder v3 preregistration](../gates/LADDER-V3.md)

**4. Why isn’t the India-adapted model shipped?**
We ran three attempts with preregistered gates and fixed thresholds. Attempt 3 cleared both held-out composite accuracy floors (S1 0.8834, S2 0.8828 mAP) and both scene sanity checks. Calibration lowered error in only 2 of 10 comparisons, against a requirement of 10 of 10. On paired single-date imagery, India minus Europe was −0.0406 mAP for S1 (95% CI [−0.0678, −0.0170]) and +0.1471 for S2 (95% CI [+0.1262, +0.1680]). Both modes needed a positive gain with the entire interval above zero. Ask still uses the Europe BigEarthNet checkpoints.
[Attempt 3 score report](https://github.com/sohamsssssssssssssssss/sih2026/blob/2ed45bdfadd9c5767ecd6f78a9b6fbca3ad980c4/results/landcover-india-promotion/attempt3/REPORT.md#attempt-3-scored-results-24-nov-2026) · [Promotion decision](https://github.com/sohamsssssssssssssssss/sih2026/blob/2ed45bdfadd9c5767ecd6f78a9b6fbca3ad980c4/results/landcover-india-promotion/DECISION.md#attempt-3-decision-24-nov-2026) · [Registered G1–G4 protocol](https://github.com/sohamsssssssssssssssss/sih2026/blob/2ed45bdfadd9c5767ecd6f78a9b6fbca3ad980c4/docs/gates/LANDCOVER-INDIA-PROMOTION-ATTEMPT3.md)

**5. Change detection is in the problem statement. Why is it switched off?**
We tested it and it did not work. On CDVQA, the question text alone predicts the "did it change?" answer 82.8% of the time, and our pixel-differencing baseline (56.0%) did not beat the train-majority answer (56.2%). Our adapter also kept much of its accuracy when both images were identical, so it was not using the images. We refuse change questions instead of guessing. Separately, a learned change-map model (a Siamese U-Net) passed its pre-registered gate on held-out OSCD cities, where it clearly beat the best classical baseline, with caveats: urban change only, a small number of test cities, one training seed, and no Indian test city. That model is wired into the API behind `SATQUERY_CHANGE`, which is off for the finale: it misreads brightness offsets as change, and the Ask UI cannot pick a second scene. With the finale flags the app refuses change questions.
Source: integ:docs/plan/DECISIONS.md:57-66; integ:docs/plan/RESULTS.md:126-130; integ:results/change-v2/ANALYSIS.md; integ:docs/change-v2-guard.md

## Data and resolution

**6. Where does the imagery come from, and is it live?**
Sentinel-2 L2A comes from Earth Search and Sentinel-1 RTC from Microsoft Planetary Computer. Each band read uses a 120 × 120 window. Built areas ranked first in live Ludhiana (0.955) and Delhi (0.949). Cropland ranked first on the Punjab fixture (0.378). Ask identifies cached imagery separately.
Source: integ:backend/fresh_scenes.py; integ:docs/plan/INTEGRATION_LOG.md, 2026-11-20, BOA offset entry.

**7. What happens if the provider or internet is down?**
Ask labels fallback imagery as cached and shows where it came from. Backups have item IDs and SHA-256 checksums. Offline, an unknown place name receives “Place lookup is unavailable”. A deadline fallback requires a matching backup.
Source: integ:data/fresh-backups/manifest.json; integ:backend/fresh_scenes.py; integ:`5a778ba`.

**8. ISRO sensors are sub-metre; you work on 10 m Sentinel. How do you handle the resolution gap?**
Ladder v2 degraded 200 LoveDA tiles from 0.3 m to 10 m and exposed a strong yes bias on the coarse building-presence rungs. The ladder is a proxy for resolution loss on those tiles.
[Ladder v2 analysis](../../results/ladder-v2/ANALYSIS.md)

**9. Have you tested on Cartosat, RISAT or any ISRO/SAC product?**
No. No ISRO/SAC dataset evaluation is recorded. We would need authorised representative data and locked splits first.
Source: integ:docs/research/ps-requirement-gap-matrix.md:22

**10. What are your labels? Is WorldCover ground truth?**
No. Land-cover labels are ESA WorldCover map fractions, a map product with its own errors. Our mAP numbers measure agreement with that map, not with field truth.
Source: integ:docs/plan/RESULTS.md:104; ben:docs/gates/LANDCOVER-INDIA-PROMOTION.md:3

## India vs Europe

**11. Why did SatQuery misclassify urban Ludhiana, and what proves the fix?**
Our fetch applied the Sentinel-2 BOA offset twice, darkening reflectance by 0.1. Removing the duplicate correction put built areas first at 0.955 on a live fetch of the same item. Delhi and Punjab provide two additional scene checks.
Source: integ:`84d7f57`, `404039f`; integ:docs/plan/INTEGRATION_LOG.md, 2026-11-20, BOA offset entry.

**12. How big is the India vs Europe gap, exactly?**
For S2, India mAP is 0.576 and Europe is 0.915 on the same five classes, a geography drop of −0.339 (CI95 −0.356 to −0.319). For S1 it is 0.516 vs 0.688.
Source: integ:docs/plan/RESULTS.md:33-34, :59-60, :75

**13. Did adaptation help every Indian region?**
No. Full fine-tuning got worse in some regions: s2 Kerala (−0.012), and s1s2 Rajasthan (−0.035) and Punjab (−0.045). These are reported but are not part of the gate.
Source: integ:results/t13b/REPORT.md:97-104

**14. Is the improvement real, or just batch-norm statistics?**
Partly batch-norm. The BN-only arm alone reaches s1 0.677 and s2 0.597, and the analysis attributes part of the gain to BN re-estimation by rule (e). Full fine-tuning still beats the label-shuffle control in all three modes.
Source: integ:results/t13b/REPORT.md:3, :19, :26, :60

## Leakage and evaluation

**15. How do you know there is no train/test leakage in the India adaptation?**
Test regions are held out by region: fold A adapts on Punjab, Kerala and Assam and tests on Delhi, Sundarbans and Rajasthan, and fold B swaps them. Index sets are pairwise disjoint, and a SHA-256 hash of every patch's pixels found no duplicates between test and train/val. 18/18 audits passed.
Source: integ:results/t13b/REPORT.md:153, :177-179

**16. Six regions and three seeds: are your confidence intervals honest?**
Only partly. The intervals are patch-level bootstrap and leave out seed and region variance; folds are fixed, so split variability is not captured. We state this in the report.
Source: integ:results/t13b/REPORT.md:169, :283

**17. Were thresholds or gates changed after you saw results?**
No. The three India promotion attempts were preregistered. Attempt 3 added the single-date requirement before any attempt-3 data were built. The thresholds stayed fixed and the failed attempts are on record. The Flood Otsu clamp was also fixed before the run, and the threshold stayed fixed after it failed.
[Promotion decision](https://github.com/sohamsssssssssssssssss/sih2026/blob/2ed45bdfadd9c5767ecd6f78a9b6fbca3ad980c4/results/landcover-india-promotion/DECISION.md#attempt-3-decision-24-nov-2026) · [Registered G1–G4 protocol](https://github.com/sohamsssssssssssssssss/sih2026/blob/2ed45bdfadd9c5767ecd6f78a9b6fbca3ad980c4/docs/gates/LANDCOVER-INDIA-PROMOTION-ATTEMPT3.md) · [Flood decision](../plan/DECISIONS.md) · [Flood report](../../outputs/T07c-flood.md)

**18. Can you count objects?**
On 1,000 fresh DIOR test pairs, the counting adapter gets 73.5% exact against 31.8% for Grounding DINO and 50% for always-0, and passes the preregistered gate. Its main strength is recognising when a class is absent; on present objects it counts no better than base Qwen. Overall MAE is 1.823. On absent rows it correctly answers zero on 95.4%. On present rows exact accuracy is 51.6% versus 51.8% for base Qwen. Presence accuracy is 77.4%, and 10% of present-row replies are malformed. V1 failed the MAE check. Live counting is available with the matching offline Apple MPS profile. Mac config, validated on DIOR test (V2-Mac), passed all four checks at 75.2% exact on the reused 1,000-row sample. The Mac-to-Kaggle parity decision remains FAIL. [V2-Mac report](../../results/counting/v2-mac/REPORT.md) · [V2 report](https://github.com/sohamsssssssssssssssss/sih2026/blob/13c4989ea350774558a3082385a5bbe8e83b269a/results/counting/v2/REPORT.md) · [V1 FAIL](https://github.com/sohamsssssssssssssssss/sih2026/blob/13c4989ea350774558a3082385a5bbe8e83b269a/results/counting/v1/REPORT.md)

## Failure modes and trust

**19. Your flood tool fails its own gate. Why show it at all?**
It is labelled experimental and the answer says "water alone does not establish flooding". T07c failed at 0.6313 India-test IoU against 0.65. It pooled unlabeled imagery by event across splits before scoring 14 test chips from one flood on 12 Aug 2016. Performance on an independent flood event remains unmeasured. Live Ask thresholds the supplied scene/window and uses an event stack for chips from the flood pack. The learned U-Net is parked after missing its gates.
[T07c protocol and results at `7ffe130`](../../outputs/T07c-flood.md) · [Live flood-pack window](../../backend/ask_scenes.py#L338-L345) · [Parked U-Net](../plan/DECISIONS.md#L54)

**20. What confidence does the product report, and how should a judge read the scores?**
The API returns `confidence: null`. The land-cover model shows relative evidence of class presence and labels each output “uncalibrated score”. The value has no probability or area-fraction interpretation.
Source: integ:core/tools/landcover.py; integ:docs/plan/E2E_ACCEPTANCE.md; [India promotion decision on `feature/ben-landcover` at `90ccde3`](https://github.com/sohamsssssssssssssssss/sih2026/blob/90ccde3aa4c4d6eb0ee6e7d2d8591e4b792d905a/results/landcover-india-promotion/DECISION.md)

**21. What does the system refuse, and why?**
Ask refuses georeferenced scenes outside the India box [68, 6, 98, 38] or above 50% nodata. Reported cloud above 50% blocks optical-only requests. For paired S1+S2 land cover over that threshold, Ask can reroute to S1 in monsoon mode or use fusion when `SATQUERY_FUSION=1` and the fusion tool is available. The finale refuses change questions (`SATQUERY_CHANGE=0)) and withholds low-confidence counts under the CONFIDENCE-COUNT-V1 fallback rule. These thresholds are provisional.
[Routing checks](../../core/gate.py#L151) · [HTTP acceptance](../plan/E2E_ACCEPTANCE.md#L11) · [Counting abstention analysis](../../results/confidence-count-v1/ANALYSIS.md)

**22. Your cloud check: does it measure cloud in the chip?**
No. It uses the scene-level `eo:cloud_cover` from the STAC catalogue for the whole Sentinel-2 tile, not the 120×120 chip. When a patch has no cloud metadata, the answer says "Cloud cover not checked".
Source: integ:docs/plan/E2E_ACCEPTANCE.md:17, :20; integ:README.md:95

**23. Why should a scientist trust any single answer?**
The SHA-256 hash-chained trace records the gate decisions and identifies the tool, version and checkpoint when they ran. Live and cached results are labelled separately. Counting and grounding passed their task gates in their tested domains. Base Qwen VQA serves as unverified and flood Otsu serves experimentally. [HTTP acceptance](../plan/E2E_ACCEPTANCE.md#L163) · [Gate outcomes](../STATUS.md)

**24. What happens without a GPU?**
Without a supported accelerator, the PyTorch Qwen VQA and Grounding DINO providers report `CUDA_UNAVAILABLE`. On Apple Silicon, the separate MLX worker can serve the pinned B13 adapter in Ask. The finale profile does not load it (`SATQUERY_VQA_MLX=0`), so live VQA there is base Qwen, labelled outside tested domain, unverified. Land cover, flood and optical-SAR run on CPU.
[PyTorch provider behavior](../plan/E2E_ACCEPTANCE.md) · [Mac runbook](../RUNBOOK.md)

**25. How well does the base VLM do on remote-sensing questions?**
The frozen Qwen2.5-VL-3B baseline on the full RSVQA-LR test split (10,004 questions) recorded open accuracy 0.165 and binary accuracy 0.667. The Mac adaptation has a separate held-out test sample and uses macro accuracy across its question types.
[Frozen Qwen test](../../results/RESCORE_NOTE.md) · [Mac fresh-test results](../../results/vqa-mac-fresh-test/REPORT.md)

**26. How many tests pass?**
The integration log records the latest full pytest, Vitest, TypeScript and production Playwright totals, including the separate offline browser case.
[Integration log](../plan/INTEGRATION_LOG.md)

## Novelty

**27. What is actually new here?**
Not a new model. What we contribute is an agent that refuses rather than guesses: preregistered gates, controls such as shuffled labels, identical image pairs and question-only baselines, and a verifiable trace for every answer. The clearest result is negative: CDVQA change answers can be predicted from the question text, which we found and documented.
Source: integ:docs/plan/DECISIONS.md:57-66; integ:docs/hypotheses/T13b.md; integ:results/t13b/REPORT.md:5

**28. Is optical-SAR "fusion" a learned model?**
The optical-SAR tool is not: it reports deterministic Sentinel-2 indices and Sentinel-1 backscatter summaries on co-registered inputs. Separately, a learned S1+S2 fusion model (late fusion) has been evaluated on BigEarthNet under simulated cloud, and it passed its pre-registered gate (FUSION-V1; the gain over S2-only grows with cloud cover). Caveats: late fusion averages two separately trained models, so part of the gain may be an ensemble effect; and the evaluation used simulated opaque cloud, Europe rather than India, and one training seed. It is wired into the app behind `SATQUERY_FUSION` (on for the finale). It fires only for a land-cover question on an S1+S2 scene with cloud above 50%, and it is labelled outside tested domain, unverified. It is not demoed live (see 36).
Source: integ:README.md:19; integ:docs/research/ps-requirement-gap-matrix.md:13; integ:core/tool_status.json:18; integ:results/fusion-v1/ANALYSIS.md

General questions on fresh S1-only rasters fail before inference because the VQA pixel loader needs an optical display image. Counting and grounding refuse SAR. The finale manifest lists no SAR scene. Ask's flood and change-refusal examples use real Sentinel-1 chips `India_900498` and `India_956930`. [Pixel loader](../../backend/ask_scenes.py#L73-L80) · [Adapter input checks](../../core/adapter_domain.py#L32-L37) · [Finale manifest](../../data/demo/manifest.json) · [Ask examples](../plan/E2E_ACCEPTANCE.md#L18)

## The failed promotion gate

**29. Did one Ludhiana scene decide the India promotion?**
G3 checked class rankings on Ludhiana and Punjab. The original Ludhiana input carried a duplicate BOA offset. Once corrected, built areas and cropland each ranked first on their respective scene. The independent calibration criterion still failed, so the candidate stays out of deployment.
Source: [India promotion decision on `feature/ben-landcover` at `90ccde3`](https://github.com/sohamsssssssssssssssss/sih2026/blob/90ccde3aa4c4d6eb0ee6e7d2d8591e4b792d905a/results/landcover-india-promotion/DECISION.md)

**30. What did the second calibration attempt show?**
Temperature scaling improved S1 from fold B to A and S2 from A to B. The reverse directions got worse in each mode, so both modes failed the requirement to improve in both directions. Per-class Platt calibration had already worsened held-out macro calibration error for both modes.
Source: [India promotion decision on `feature/ben-landcover` at `90ccde3`](https://github.com/sohamsssssssssssssssss/sih2026/blob/90ccde3aa4c4d6eb0ee6e7d2d8591e4b792d905a/results/landcover-india-promotion/DECISION.md)

**31. What changed in the optical data after the bug fix?**
Earth Search S2 acquisition now checks whether the BOA offset has already been applied. We regenerated the Ludhiana, Delhi and Mumbai backups from the same item IDs and grids and corrected the separate cloudy-Mumbai fixture. The older TIFFs remain available for comparison.
Source: integ:`84d7f57`, `404039f`, `980cab7`; integ:docs/plan/INTEGRATION_LOG.md, 2026-11-20.

## Follow-up questions

**32. Why are your scores uncalibrated?**
All three India calibration attempts failed the region-transfer requirement. The third method lowered calibration error in only 2 of 10 held-out group-mode comparisons. The Europe checkpoints serve uncalibrated presence scores and the API reports `confidence: null`.
[Promotion decision](https://github.com/sohamsssssssssssssssss/sih2026/blob/2ed45bdfadd9c5767ecd6f78a9b6fbca3ad980c4/results/landcover-india-promotion/DECISION.md#attempt-3-decision-24-nov-2026) · [Attempt 3 score report](https://github.com/sohamsssssssssssssssss/sih2026/blob/2ed45bdfadd9c5767ecd6f78a9b6fbca3ad980c4/results/landcover-india-promotion/attempt3/REPORT.md#attempt-3-scored-results-24-nov-2026)

**33. How did you find the offset bug?**
We compared the exact Earth Search window with the same acquisition from Planetary Computer and checked the ESA L2A metadata. Earth Search had already removed 1,000 DN, and the old fetch removed it again. The corrected input restored built areas to first place on live Ludhiana.
Source: integ:`84d7f57`; integ:docs/plan/INTEGRATION_LOG.md, 2026-11-20, BOA offset entry.

**34. What happens on bad Wi-Fi?**
The overall live fetch budget is 20 seconds. When a matching cache exists, Ask displays “Live fetch timed out after Ns — showing cached scene from <date>”. Otherwise it returns a clear refusal. The S2 per-read timeout is 60 seconds. The controlled one-second Ludhiana trial returned the dated cached message and the usual land-cover answer.
Source: integ:`ecb651e`, `5a778ba`; integ:docs/plan/INTEGRATION_LOG.md, 2026-11-20, live-fetch deadline entry.

**35. Why is the yellow ship unverified?**
The 07272 image is in the DIOR-RSVG official test split but not in the grounding gate's scored eval pack. Its phrase is therefore not in `configs/grounding_test_vocabulary.json`, and the app labels it "outside tested domain, unverified" by design. A grounding answer is "validated domain" only when the input is RGB, is declared optical aerial, and uses an exact phrase from that pack.
Source: integ:core/adapter_domain.py; integ:data/demo/manifest.json

**36. Can you show fusion?**
We show the FUSION-V1 results. The learned S1+S2 model passed on European BigEarthNet imagery under simulated cloud, and `SATQUERY_FUSION` is on for the finale. A qualifying finale pair was not found. The local G4 pack has 1,600 real Indian pairs, none with recorded optical cloud above 50%.
[FUSION-V1 gate](../gates/FUSION-V1.md) · [Analysis](../../results/fusion-v1/ANALYSIS.md) · [App reproduction](../../results/fusion-v1-wiring/repro.json) · [G4 evidence](../evidence/INDEX.md)

**37. Why does a correct answer say "Low confidence" or "Checks not run"?**
The heading reports what was checked, not whether the answer happens to be right. The result heading says how far to trust an answer. **Answer**: a validated tool and every gate check passed. **Checks not run: cloud cover, image statistics**: a validated tool (counting or grounding) in its validated domain, where the only gate warnings are checks that could not run, because uploads carry no cloud metadata and these adapters have no band statistics. **Low confidence**: anything weaker, meaning an unvalidated tool (base-Qwen VQA, land cover, flood, fusion), an "outside tested domain, unverified" label, or a warning that fired (heavy cloud, out of distribution, region unknown). **Low confidence, count not given**: the counting abstention. Nothing here makes an answer look more certain than its checks allow: the confidence field stays empty in every case.
Source: integ:core/answer.py (UNRUN_CHECKS and the status rule); integ:core/gate.py

**38. What is the "Plain model" column?**
It appears only when the app is started with `SATQUERY_COMPARE=1` and the Compare with a plain AI box is ticked. It is the same base Qwen2.5-VL-3B that SatQuery runs on, already in memory, with its adapters switched off and nothing around it: no gate, no abstention, no domain label, the question passed verbatim. Its reply is shown word for word, including when it agrees with SatQuery or is right, and it never becomes SatQuery's answer. The point is the difference: where SatQuery withholds a count, the plain model still gives one. It fell below the accepted memory floor in the 11 Dec soak, so it is off at the finale; the RUNBOOK records the numbers.
Source: integ:backend/ask_service.py (plain, compare); integ:models/mac_adapters.py (disable_adapter); docs/RUNBOOK.md (compare section)

