# Mac demo memory: automated three-path soak

## Method

`.venv/bin/python -m eval.mac_demo_soak --output-dir /private/tmp/<new-dir>` runs the runbook soak with no clicking. It:

- records available memory (free, inactive and speculative pages), swap usage and the top 15 processes by RSS before any server starts
- starts the instrumented backend (`eval.mac_demo_memory`, shared MPS profile, `SATQUERY_VQA_MLX=0`) and the production frontend
- drives one headless Chrome tab through `frontend/e2e/soak.spec.ts`. The spec uploads `data/demo/grounding/07272.jpg` as "Optical aerial or satellite image", then asks the three questions ten times, waiting for each `/ask` response
- fails if any answer comes from a tool other than `qwen-counting-v2`, `qwen-grounding-v1` or `qwen2.5vl-3b`
- stops the backend with SIGINT so the sampler writes its report

The sampler polls every 250 ms. Each sample records wall-clock time, available memory, MPS driver allocation, MPS current allocation (live tensors) and backend RSS. Each question's row gets the samples taken while it was in flight. Per-row output (`soak.json`, `samples.jsonl`) stays outside the checkout.

**Caveat (3–4 Dec runs; not clean).** Codex and other desktop apps (Antigravity, Claude Desktop, Spotify, opencode) were open throughout. Absolute available-memory figures are therefore pessimistic and drift between runs. Before/after comparisons below use MPS and RSS, which belong to the backend alone, and treat available memory as indicative.

## Baseline (code at 80a2b0a, run 3 Dec 2026 23:05 local time)

30/30 questions answered, each by its expected tool. Answers were identical in all ten rounds:

| Question | Tool | Answer |
| --- | --- | --- |
| How many ships are in this image? | qwen-counting-v2 | `1 (ship)`, validated domain |
| Locate a yellow ship. | qwen-grounding-v1 | box [0.274, 0.168, 0.695, 0.832], outside tested domain, unverified |
| Are there boats visible in the image? | qwen2.5vl-3b | `Yes, 1` |

| Measure | Value |
| --- | ---: |
| Available before servers started | 10.81 GiB |
| Minimum available, whole run | **1.32 GiB** (target 3 GiB: not met) |
| Minimum available, cold first question (base load) | 2.02 GiB |
| Minimum available, warm questions 2–30 | 1.32 GiB |
| Sampled peak MPS driver allocation | 8.60 GiB |
| Sampled peak MPS current allocation (live tensors) | 7.19 GiB |
| Backend RSS peak, cold load | 3.97 GiB |
| Backend RSS peak, warm questions | 0.55 GiB |
| Process peak RSS (`ru_maxrss`) | 4.08 GiB |
| Swap in use when the run started | 3.52 GiB |

Latency: the cold first question took 24.9 s, including hashing and loading the 7.5 GB base. The warm means were 1.52 s for counting, 2.59 s for grounding and 1.47 s for VQA, with a slowest warm question of 2.79 s.

**Reading the baseline**

- The RSS peak is a load-time transient. Weights are built on the CPU, converted from bf16 to fp16 and then copied to MPS. Once warm, the backend holds about 0.4–0.6 GiB RSS.
- Live MPS tensors reach 7.19 GiB, roughly the fp16 base plus two LoRA adapters. The other ~1.4 GiB of driver allocation is the MPS caching allocator's reserve and per-request working buffers. That reserve stays flat at 8.60 GiB from the second question to the last.
- The minimum available memory comes during warm questions, not at load. Available memory fell steadily over the run while the backend's MPS and RSS stayed flat, so the decline came from outside the backend (browser, other apps, file cache).

## Output-identical memory cuts

### Where the memory goes

These measurements come from `eval.mac_output_identity record` after loading both adapters and after running 400 rows:

| Item | Finding |
| --- | --- |
| Weights | 7.57 GB of parameters, all on `mps:0`. fp16, except a few small fp32 tensors (LoRA and buffers). No CPU copy is kept after loading. |
| Duplicate weights | None. The base loads once. `embed_tokens` and `lm_head` share storage (tied). LoRA stays unmerged, and both adapters add about 35 MB. |
| Live MPS after load | 7.60 GB. The driver holds 8.04 GB, so the load leaves 0.44 GB of allocator slack. |
| Live MPS after 400 requests | 7.60 GB. The driver holds 9.22 GB: about 1.2 GB of cached blocks kept after inference, which is the MPS caching allocator. |
| Graph state | Generation already runs under `torch.inference_mode()`. Gradient checkpointing is off. `requires_grad` flags on active LoRA tensors don't allocate under inference mode. |
| Load-time RSS | 4.0–4.8 GB, briefly. Transformers builds the fp16 model on the CPU before `.to("mps")`. After warm-up, RSS is 0.4–0.6 GB. |
| Image buffers | 800x800 input gives about 15 MB of pixel values. Negligible. |

### Reference and identity check

Before any change, `eval.mac_output_identity record` saved raw reply strings outside the checkout for:

- the same 200 frozen parity rows as `eval.mac_adapter_parity` (100 DIOR-RSVG and 100 VRSBench grounding rows, plus 100 present and 100 absent counting rows), sampled in the same order
- the three soak answers on 07272.jpg through the live model wrappers

A second recording in a fresh process with unchanged code was byte-identical, so MPS inference is deterministic here and exact equality is a valid gate. `eval.mac_output_identity compare` must report `identical: true` for a change to be accepted.

| Change | Outputs | Decision |
| --- | --- | --- |
| C1: load straight onto MPS (`device_map="mps"`) to avoid the CPU copy | Not reached. The load failed twice with `torch.OutOfMemoryError: MPS command buffer execution failed: Insufficient Memory` inside transformers' threaded tensor materialisation, with 11.9 GiB available. | **Rejected** and reverted |
| C2: `torch.mps.empty_cache()` after every request | 400/400 rows and 3/3 soak answers byte-identical. 30/30 soak answers identical. | **Accepted** |

C1 would only have lowered the cold-load transient, and that is not the binding minimum: cold load reached 2.02 GiB against 1.32 GiB warm.

### Soak before and after

Both runs use the same command with the same apps open. Absolute available memory moves with whatever else the Mac is doing, so compare the backend-owned figures first.

| Measure | Baseline (80a2b0a) | With C2 |
| --- | ---: | ---: |
| Available before servers | 10.81 GiB | 10.07 GiB |
| Minimum available | 1.32 GiB | **1.61 GiB** |
| Server cost (before minus minimum) | 9.49 GiB | 8.46 GiB |
| Peak MPS driver (in a request) | 8.60 GiB | 8.59 GiB |
| MPS driver between requests (lowest warm sample) | 8.55 GiB | **7.46 GiB** |
| Median MPS driver over warm questions | 8.60 GiB | 8.50 GiB |
| Backend RSS, cold load / warm | 3.96 / 0.55 GiB | 4.79 / 0.58 GiB |
| Warm latency: counting / grounding / VQA | 1.52 / 2.59 / 1.47 s | 1.57 / 2.61 / 1.50 s |
| Cold first question | 24.9 s | 30.0 s |

C2 gives back about 1.1 GiB while the backend is idle, which is most of the time in a live demo where people talk between questions. The in-request peak stays at 8.6 GiB: fp16 weights (7.05 GiB) plus about 1.5 GiB of inference working memory. No other output-neutral lever was found. Two changes were tried. What remains is the weights plus in-request working memory, and cutting either changes numerics (see options below). The cold-load RSS (3.96 vs 4.79 GiB) and cold first question (24.9 vs 30.0 s) differences come from load-time variance between runs. C2 doesn't touch loading.

## Clean-Mac soak (9 Dec 2026)

Same automated soak, run after a restart. The driver passed and all 30 questions were answered.

| Measure | Value |
| --- | ---: |
| Minimum available, whole run | **1.44 GiB** (1,542,406,144 B, ~1.54 GB; target 3 GiB = 3,221,225,472 B: **not met**) |
| Available before servers started | 7.49 GiB (8,042,643,456 B) |
| Sampled peak MPS driver allocation | 8.59 GiB (9,223,110,656 B, ~9.2 GB) |
| Sampled peak MPS current allocation (live tensors) | 7.22 GiB (7,751,320,320 B) |
| Process peak RSS (`ru_maxrss`) | 4.94 GiB (5,303,959,552 B) |
| Cold first question | 29.1 s |
| Warm mean: counting / grounding / yes-no VQA | 1.57 / 2.64 / 1.52 s |

The 3–4 Dec runs above were not clean (other desktop apps open). Their minimums were 1.32 GiB (baseline) and 1.61 GiB (with C2). A previous non-clean run reached 1.10 GB. The restart did not raise the floor.

**Decision (pre-agreed rule).** Below 3 GiB with all answers correct is accepted as a known limit. The measured floor is recorded, and no output-changing option is applied without a new gate.

**Reason.** Peak MPS allocation (~9.2 GB) plus macOS leaves ~1.5–2 GB free on a 16 GB Mac. The target is only reachable with a smaller model, which needs a new gate.

## Options that change outputs (not applied)

With C2 the soak minimum is 1.61 GiB, which is still below 3 GiB. The run had other desktop apps open. The first step costs nothing and changes no outputs: repeat the soak after a fresh restart with the runbook's app list closed. The baseline's preflight showed Antigravity, Claude Desktop, Spotify and opencode holding several GiB, and that memory is not part of the demo. Only if that run also falls below 3 GiB is one of the options below needed. Each one changes model outputs and needs a new gate before it can serve live. Estimates come from the measured split: 7.05 GiB of fp16 weights plus up to ~1.5 GiB of in-request working memory.

| Option | Estimated saving | Package / work | Validation required |
| --- | ---: | --- | --- |
| A. Lower the vision-token cap: pass `max_pixels` so 800x800 inputs are downscaled, e.g. to about 640x640 (about 0.64x the vision tokens) | 0.3–0.6 GiB of in-request working memory. Weights unchanged. | None | Grounding: rerun `eval.mac_adapter_parity --task grounding` against the sealed Kaggle reference. Needs ≥90% paired IoU≥0.5 agreement and an accuracy gap ≤3 pp (`parity_passes`). Counting: rerun the 1,000-row V2-Mac gate (`docs/gates/COUNTING-V2-MAC.md`, all four checks), because V2-Mac approval is tied to the current runtime. Grounding is known to drift with input size, so expect this to fail without retraining. |
| B. bf16 instead of fp16 | **None.** Both use 2 bytes per weight. | None | Not worth a gate. Listed because it was asked about. |
| C. MLX 8-bit base (the existing `~/models/qwen2.5-vl-3b-mlx-8bit`, 4.3 GB on disk) serving all three paths, with both LoRA adapters ported to MLX | About 3 GiB of weights | Needs an MLX port of the two PEFT adapters and an MLX runtime in the backend. The `.venv` has no `mlx`/`mlx_vlm`, so it would run through the existing MLX worker venv. | A new preregistered gate for each adapter: grounding parity against the sealed reference at the committed thresholds, and a new V2-Mac-style 1,000-row counting gate (the four checks). VQA fallback stays experimental. |
| D. MLX 4-bit base with ported adapters | About 5 GiB of weights | As C, plus a 4-bit conversion. | As C. Quantisation error is larger, so failing the counting gate is more likely. |
| E. int8 weight-only quantisation in PyTorch (torchao or quanto) | About 3 GiB | Needs a package that isn't in `.venv`, so not possible tonight | As C |
| F. Cap the allocator with `PYTORCH_MPS_HIGH_WATERMARK_RATIO` | Bounds the driver. Outputs are unchanged when a request fits. | Environment only | Not a model change, but a request that exceeds the cap fails with an MPS OOM instead of swapping. Run the soak at the chosen cap and require 30/30 answers. Not recommended for the finale without that run. |

Status after the 9 Dec clean-Mac soak: the floor is accepted and none of these is applied. If one is pursued later, option C is the recommendation. It reuses the 8-bit base already pinned for B13 and recovers the most memory with the least new code. It needs two new gates, so it isn't for finale week.

## Counting input size

Grounding boxes drift with input size, so grounding inputs are resized to 800x800 (bd6e13b). The same check for the counting adapter, with the sealed adapter on the shared MPS runtime and BICUBIC resizing:

| Input | Result against the native 800x800 reply |
| --- | --- |
| 07272.jpg (native 800x800) resized to 512x512, 1024x1024, 1200x800 and 800x1200 | Unchanged: `1` ship at every size |
| All 200 frozen counting parity rows (all native 800x800) resized to 1024x1024 | **40/200 replies changed**: 37/100 present rows and 3/100 absent rows. Exact accuracy moved from 54 to 57 on present rows and from 95 to 92 on absent rows. |

Counting replies depend on input size, and V2 and V2-Mac were validated only on native 800x800 DIOR tiles. Counting now applies the same 800x800 resize as grounding before inference (`models/counting.py`). 800x800 inputs pass through untouched: the resize runs only when `image.size != (800, 800)`, and all 1,000 V2-Mac rows are native 800x800. So the V2-Mac evidence still applies. The identity rerun after the change exercised the new code only through the 07272.jpg soak question, which was unchanged. Its 400 parity replies call the shared runtime directly, skip `CountingModel.infer`, and so don't test this change. The direct evidence is the guard and a unit test. New tests cover 512, 1024, 1200x800 and 800x1200 inputs reaching the model as 800x800, and an 800x800 input reaching it byte-for-byte unchanged.

The change makes non-800 uploads match the validated frame. It does not validate other sizes: accuracy on a downscaled 1,254 px upload, for example, was not measured.

## End-to-end demo check

`make demo-check` (or `.venv/bin/python -m eval.demo_check`) runs against the live servers. It calls the backend API directly and checks the frontend `/ask` page. Each item prints PASS, FAIL or INFO, and the command exits non-zero on any FAIL. Run on 4 Dec 2026 with `SATQUERY_MAC_ADAPTERS=1 SATQUERY_VQA_MLX=0 bash scripts/run-demo.sh`:

| Item | Asserted | Observed |
| --- | --- | --- |
| Frontend `/ask` | HTTP 200 | PASS |
| Capabilities | counting and grounding available | PASS |
| Counting, 07272.jpg uploaded as optical aerial | `qwen-counting-v2`, `N (class)` format, label validated domain | PASS: `1 (ship)`, validated domain |
| Grounding, "Locate a yellow ship." | `qwen-grounding-v1`, one ordered box inside [0, 1], a domain label | PASS: [0.274, 0.168, 0.695, 0.832], outside tested domain, unverified ("a yellow ship" is not in the frozen Grounding V1 vocabulary) |
| Yes/no VQA | `qwen2.5vl-3b` or `vqa_b13_mlx`, `Yes, N` or `No` | PASS: `Yes, 1` |
| 07272.jpg uploaded as SAR | refused with the optical-only message, no tool answer | PASS |
| `tests/fixtures/punjab-s2.tif` (4 bands) | refused with the optical-only message | PASS |
| Non-DIOR LoveDA PNG uploaded as "Unknown or other image" | counting route and format, label outside tested domain, unverified | PASS: `0 (vehicle)`, unverified |
| Same LoveDA PNG uploaded as "Optical aerial or satellite image" | recorded only | **validated domain** |

The last row is expected under the documented rules, which trust the uploader's declaration and use no learned domain detector. It also means a non-DIOR image declared optical aerial is shown as "validated domain". On stage, upload non-DIOR images as "Unknown or other image".
