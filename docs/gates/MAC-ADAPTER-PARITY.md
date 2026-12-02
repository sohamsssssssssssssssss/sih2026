# Offline Mac adapter parity preregistration

Registered before running either adapter on the Mac for this check. The original Kaggle gate decisions and scores stay on record. This check determines whether the demo may serve each adapter live through the shared FP16 Apple MPS runtime. A missing input or interrupted run leaves the relevant adapter unavailable live.

## Fixed inputs and selection

Use the sealed original adapters and base revision `66285546d2b821cf421d4f5eb2576359d3770cd3`. Use the same JPEGs, labels, prompts, generation parameters and parsers from the frozen Counting V2 and Grounding V1 evaluations. The Grounding V1 reference runner used FP16 on CUDA. Counting V2 used NF4 on CUDA.

For counting, select 100 positive and 100 zero-gold rows from the frozen Counting V2 eval. For grounding, select 100 DIOR-RSVG and 100 VRSBench grounding eval rows from the frozen Grounding V1 pack. In each stratum sort by SHA-256 of the UTF-8 string `17:mac-parity:{id}` (image ID for counting, expression ID for grounding), breaking ties by ID, and take the first 100. Check the reference outputs and data identities before inference. Stop on missing or mismatched rows. Do not replace rows.

## Decision

- Counting passes if raw decoded reply agreement is at least 95% and the absolute difference in parsed exact accuracy is at most 3 percentage points on the same rows. Compare decoded strings verbatim. A malformed count is an accuracy miss and stays in the denominator.
- Grounding passes if at least 90% of rows have valid Mac and Kaggle boxes with paired IoU at least 0.5, and the absolute difference in ground-truth Acc@0.5 is at most 3 percentage points. Invalid or missing boxes are misses for both calculations and stay in all denominators. With equal dataset sizes, pooled accuracy gives the datasets equal weight.

Report aggregate PASS or FAIL separately, time per question, process peak RSS and sampled peak MPS driver allocation. For the memory measurement with both adapters loaded, load both into one shared base before timing. Record incomplete measurement explicitly if an adapter is unavailable. Preserve per-row inputs and outputs outside the repository.

## Live release

Only a completed PASS at the registered thresholds can enable the corresponding Mac path. The runtime must load the matching sealed artifacts and use the same FP16 MPS implementation and package versions as the check. A FAIL remains unavailable live and the Kaggle evidence remains visible. SAR and multispectral inputs are refused. Domain labels describe input rules and do not affect the parity decision.
