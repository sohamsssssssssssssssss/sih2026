# Mac demo memory: automated three-path soak

## Method

`.venv/bin/python -m eval.mac_demo_soak --output-dir /private/tmp/<new-dir>` runs the runbook soak with no clicking. It:

- records available memory (free, inactive and speculative pages), swap usage and the top 15 processes by RSS before any server starts
- starts the instrumented backend (`eval.mac_demo_memory`, shared MPS profile, `SATQUERY_VQA_MLX=0`) and the production frontend
- drives one headless Chrome tab through `frontend/e2e/soak.spec.ts`. The spec uploads `data/demo/grounding/07272.jpg` as "Optical aerial or satellite image", then asks the three questions ten times, waiting for each `/ask` response
- fails if any answer comes from a tool other than `qwen-counting-v2`, `qwen-grounding-v1` or `qwen2.5vl-3b`
- stops the backend with SIGINT so the sampler writes its report

The sampler polls every 250 ms. Each sample records wall-clock time, available memory, MPS driver allocation, MPS current allocation (live tensors) and backend RSS. Each question's row gets the samples taken while it was in flight. Per-row output (`soak.json`, `samples.jsonl`) stays outside the checkout.

**Caveat.** Codex and other desktop apps (Antigravity, Claude Desktop, Spotify, opencode) were open throughout. Absolute available-memory figures are therefore pessimistic and drift between runs. Before/after comparisons below use MPS and RSS, which belong to the backend alone, and treat available memory as indicative.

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
