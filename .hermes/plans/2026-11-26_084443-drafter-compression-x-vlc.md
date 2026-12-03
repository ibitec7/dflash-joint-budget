# Drafter pruning × quantization × verify-length control — implementation plan

> **For Hermes:** planning only until approved; then execute task-by-task on the box.

**Goal:** measure whether compressing the DFlash drafter (weight quantization, then depth pruning) makes
inference faster or slower on the A100 when crossed with the verify-length (VLC) knob, and decide whether
the drafter's speedup pays for the acceptance (τ) it loses.

**Architecture:** three gates in falsification order — (0) how much of a round the drafter actually is,
(1) τ under each compressor measured on frozen AR prefixes, (2) end-to-end tok/s and round latency for the
survivors only. Every cell writes resolved knobs into its JSON; `scripts/decide.py` reads the artifacts.

**Tech stack:** sglang 0.5.23 `Engine` with `speculative_algorithm=DFLASH`, torch 2.14.1+cu130, torchao
inton8/int4 weight-only kernels, the repo's existing `run_grid.py` / `run_accept.py` / `decide.py`.

---

## 0. The reframing that decides the experiment

Two facts change what "worth the accuracy drop" can mean:

1. **The output cannot get less accurate.** With greedy decoding and exact rejection at the target,
   speculative decoding returns the target's distribution regardless of drafter quality: a worse drafter
   yields fewer accepted tokens, never different tokens. So the cost of compressing the drafter is
   **τ and time**, not answer accuracy. H6 (`exact_match_ar = 1.000` in deterministic mode) is therefore a
   *bug detector* for this experiment, not an accuracy metric. Any arm that fails H6 is invalid, not "less
   accurate".
2. **The payoff is bounded by the drafter's share of a round**, and prior measurement says that share is
   small. F2 in `docs/RESULTS.md` already observes the mechanism: *"the drafter's wide pass is cheap,
   verifying its output is not"*. At c=1 the round is 15.41 ms with A0 and plain AR costs 11.25 ms/token,
   so the drafter is a minority of the round. With share `s`, the ceiling on any drafter-side win is
   `1/(1-s)`; a perfect drafter at `s = 0.2` is only 1.25x, and the realistic int4 win is inside that.

Drafter size, from the checkpoint's own `config.json` (5 layers, hidden 4096, 32 heads / 8 kv, intermediate
12288, vocab 151936): **1.59 B params, 2.96 GiB in bf16, 1.48 GiB int8, 0.74 GiB int4**.

Consequence for the plan: **Gate 0 is cheap and can kill the idea in ~30 minutes of GPU time.** Run it first.

## 1. What is expressible, and therefore what "VLC" means here

`src/serve.py:223` refuses `draft_width != verify_columns - 1`, and F18 records that the driver indexes the
commit chain with a single `block_size` stride and captures the draft path in a CUDA graph, so
"draft 16 / verify 9" has no expressible shape. Therefore:

- **End-to-end** the verify-length contrast is the *window* at matched geometry: **17 columns (block 16)** vs
  **9 columns (block 8)**, the existing A0 and D8/A3 cells.
- **Per-round adaptive VLC** (`choose_length`, A4) stays standalone-only; H7 is already N/A on this backend.
  This plan does not reopen it.

## 2. Arm space

Arms live in `src/arms.py` and must be registered before any GPU run. Two new fields on `Arm`:
`drafter_quant: str | None` (`"int8"`, `"int4"`) and `drafter_layers: int | None` (depth override).

| Arm | drafter | drafter weight format | verify columns | role |
|---|---|---|---|---|
| A0 | z-lab b16 | bf16 (unchanged) | 17 | existing reference, re-run on today's box |
| D8 | z-lab b16 (block 8) | bf16 | 9 | existing narrow control |
| **A6** | z-lab b16 | int8, per-channel, weight-only | 17 | quant level 1 |
| **A7** | z-lab b16 | int4, per-row scale, group 128, weight-only | 17 | quant level 2 (the BXINT4-style scale) |
| **A8** | z-lab b16 (block 8) | int4 (as A7) | 9 | compressed × narrow window |
| **A9** | z-lab b16, 4 of 5 layers | bf16 | 17 | pruning only, gated on Gate 1 |

`A8 = A7 at the narrow window` is what makes the VLC interaction measurable: it holds the compressor fixed
and moves only the verify window, and it is expressible.

## 3. Phase 0 — the payoff bound (GPU, ~30 min, no engine work)

**Task 0.1 — standalone drafter cost harness.** DONE. `experiments/standalone/drafter_cost.py`.

- Load `z-lab/Qwen3-8B-DFlash-b16` with `trust_remote_code=True`, dtype bf16, batch sizes `{1, 4, 8, 16, 32}`,
  block width 16, fixed token ids, 20 warmup + 100 timed iterations, CUDA events, `torch.cuda.synchronize()`
  around each block; report `ms_p50`, `ms_p95` per batch.
- Write `experiments/standalone/drafter_cost.json` with `{"drafter": ..., "dtype": "bf16", "block": 16,
  "batch": {...}, "resolved_knobs": {...}}`.

**Task 0.2 — turn it into a share.** `drafter_share(c) = ms_drafter(B=c) / ms_round(A0, c)` with
`ms_round` read from `results/A0_math500_c{1,8,32}_s0.json` (`ms_per_round_p50`). Report the ceiling
`1/(1-share)` per concurrency.

**Gate G0 — MEASURED, PASS** (`experiments/standalone/drafter_share.json`, drafter cost from
`experiments/standalone/drafter_cost.json:rows[*].ms_p50`, round times from
`results/A0_math500_c{1,8,32}_s0.json:ms_per_round_p50`). Drafter is 1.049 B params / 2000 MiB bf16.

| c | drafter ms | round ms | share | ceiling `1/(1-s)` |
|---|---|---|---|---|
| 1 | 5.409 | 15.41 | **35.1%** | 1.54x |
| 8 | 5.465 | 19.41 | **28.1%** | 1.39x |
| 32 | 8.396 | 50.74 | **16.5%** | 1.20x |

Standalone repeat drift 1.82% worst case, cv <= 1.9%.

**Limitation, stated because it changes how the number may be used:** this is an *attributed* share, not
an observed one. Three in-engine hook levels were tried and recorded zero calls (class `forward`,
`Module._call_impl`, the builder-returned instance), and sglang's scheduler process is killed without
running `atexit`, so nothing could be flushed. The drafter cost therefore comes from an equivalent
standalone run at the same shapes. The Phase 2 A/B (int4 vs bf16 in the same cell) is what confirms it;
until then no share-based speedup may be quoted as measured end-to-end.

**Consequence for the design:** at a 35% share a perfect drafter is 1.54x, and int4 (0.74 GiB vs 2.00 GiB
of weights, i.e. a memory-bound forward cut ~4x) plausibly saves 3-4 ms of the 15.41 ms round, so the
1.15 bar is reachable *if* τ holds. Gate G1 (τ) is now the binding constraint, not the payoff bound.

## 4. Phase 1 — acceptance under compression (GPU, ~1.5 h)

**Task 1.1 — a drafter-source switch in the acceptance harness.** `experiments/standalone/run_accept.py`
gains `--drafter-quant {bf16,int8,int4}` and `--drafter-dir PATH`; the quantization is applied to the loaded
module (weight-only, dequant-in-kernel, no re-training, no calibration data beyond what the kernel requires).

**Task 1.2 — measure τ.** For each `(quant, layers) ∈ {bf16, int8, int4, 5→4 layers}` and each block
`∈ {16, 8}`, run on the same 32 frozen math500 prompts with `--prompt-mode raw --ar-len 128 --max-new 48`,
`--blocks 16,8`, seeds `{0,1,2}`. Write `experiments/standalone/accept_compress_<quant>_<block>.json` with
`tau`, `tau_by_position`, `n_rounds`, plus the resolved knobs.

**Task 1.3 — the "interventions" table.** Compute per arm: rounds per accepted token `= 1/tau`, and
verify-columns per accepted token `= columns/tau`. This is the quantity the user's question is really about:
a compressor that saves 0.4 ms in the drafter but drops τ from 5.6 to 4.8 costs one extra round per ~5
accepted tokens, each round ~15 ms at c=1.

**Gate G1 (pre-registered):** an arm qualifies for Phase 2 only if `tau(arm)/tau(bf16) >= 0.95` **and**
`exact_match_ar` on its generated text is 1.000 against the bf16 drafter's own AR output in deterministic
mode. A compressor at τ ratio 0.97 with a 20% kernel win is worth a Phase 2 cell; τ ratio 0.85 is not.

## 5. Phase 2 — end-to-end (GPU, ~2 h)

**Task 2.1 — injection by CHECKPOINT SURGERY, not monkeypatch.** The monkeypatch route is disproven on this
build: the class object resolved through `get_class_from_dynamic_module` is not the one sglang's loader
instantiates, `torch.nn.Module._call_impl` is bypassed because the draft path calls `forward` directly, and
the builder in `draft_worker_common.py:66` is imported by value at `dflash_worker_v2.py:82` inside a
scheduler process that is killed without running `atexit` (three attempts, zero recorded calls, see the
WORKLOG entry). Therefore: build a **drafter directory on disk** — copy the checkpoint, replace the
`nn.Linear` modules in its own `dflash.py`/`modeling_dflash.py` copy with an int4 weight-only linear
(packed codes + per-row scale, `torch._weight_int4pack_mm` or dequant+`F.linear` in bf16), rewrite the
safetensors with the packed layout, and pass `--drafter <dir>`. The loader then does the work and no engine
internals are touched. Assert in the same run that the executed drafter's weight dtype differs from bf16
(the inert-flag failure mode).

**Task 2.2 — register arms and record executed geometry.** `src/arms.py` + `scripts/run_grid.py` carry
`drafter_quant`/`drafter_layers`; each record gains `resolved_knobs.executed_drafter_quant`,
`executed_drafter_layers`, `graph_recaptures`. The first cell must prove the flag is *not inert*: assert the
drafter's parameter dtype inside the engine process and fail the run if it is still bf16.

**Task 2.3 — the grid.** Cells: `{A0, A6, A7, A8}` × `c ∈ {1, 8, 32}` × seeds `{0,1,2}` at 32 prompts,
`--max-new-tokens 256`, default kernels for the throughput reading and **one deterministic repeat** of the
c=32 pairs for the H6 losslessness check. A9 only if G1 qualified it.

**Task 2.4 — latency.** Every row reports `ms_per_round_p50`, `ms_per_round_p95`, `tau`, `tok_per_s`,
`tokens_per_round`, `rounds_per_token`. No tok/s is reported without the other four (register rule 3).

## 6. Pre-registration (append to `docs/EXPERIMENTS.md` §2c, before any cell runs)

| ID | Statement | Bar | If it fails, the report says |
|---|---|---|---|
| **H8** | The drafter is enough of a round for drafter-side work to matter | `drafter_share(c=1) >= 0.10` | drafter compression is bounded below the usefulness threshold; publish the share and the ceiling `1/(1-s)` |
| **H9** | int4 weights keep acceptance | `tau(int4)/tau(bf16) >= 0.95` at 17 columns | quantization at this granularity is not acceptance-neutral; publish the τ-by-position curve and the granularity at which it recovers |
| **H10** | int4 makes inference faster end to end | `tok/s(int4)/tok/s(bf16) >= 1.05` at both c=1 and c=32, matched window | the drafter's byte saving does not survive the round; report measured share against predicted |
| **H11** | The VLC interaction is positive | `[tok/s(int4)/tok/s(bf16) at 9 cols] / [same at 17 cols] >= 1.03` | compression is window-neutral; the two knobs are additive, not multiplicative |
| **H12** | Pruning is not dominated by quantization | `tok/s(A9) >= tok/s(A7)` at equal-or-better τ | depth pruning is the weaker lever; report it and stop at quantization |

H6 (`exact_match_ar >= 0.99`) applies to every compressed arm: spec decoding is lossless, so a mismatch is
an implementation bug and invalidates the run, exactly as the register already says.

## 7. Files likely to change

| file | change |
|---|---|
| `experiments/standalone/drafter_cost.py` | new — Phase 0 harness |
| `experiments/standalone/drafter_cost.json` | new — Phase 0 artifact |
| `experiments/standalone/run_accept.py` | add `--drafter-quant`, `--drafter-dir` |
| `src/arms.py` | `drafter_quant`, `drafter_layers` fields, arms A6–A9 |
| `src/drafter_patch.py` | new — torchao injection for the engine process |
| `src/serve.py` | pass `DFLASH_DRAFTER_QUANT` into the engine env, record `executed_*` |
| `scripts/run_grid.py` | arm plumbing + resolved knob recording |
| `scripts/decide.py` | H8–H12 evaluation |
| `docs/EXPERIMENTS.md` | §2c pre-registration (before the run), §2c outcome (after) |
| `docs/RESULTS.md` | new F-findings, one per hypothesis |

## 8. Validation gates this plan must satisfy (from `experiment-validity-gates`)

1. Every number quoted with artifact path + field + command; tables regenerated by a script, not typed.
2. Resolved knobs in every JSON, including `executed_drafter_quant` — a flag that silently no-ops is the
   default failure mode for quantization work.
3. Baseline named per comparison: int4 divides by bf16 **at the same window and the same c**, never by A0 at
   a different c.
4. Each gate shown to fail once: run G1 against a deliberately broken quantizer (weights quantized then
   discarded) and confirm τ changes; run the H6 check on a deliberately perturbed drafter and confirm
   `exact_match_ar` drops.
5. Seeds vary: hash `accept_compress_*.json` across seeds; identical hashes void the CI.
6. Idle box before every timed block (`0` compute processes, `<5%` util), one clock, environment stated with
   the number (driver 580.196.11 / CUDA 13.0 / torch 2.14.1+cu130 on `dflash-a100`).

## 9. Budget, stop conditions, risks

- **GPU cost:** ~4 GPU-hours ≈ $8 at $1.98/h. Phase 0 is 0.5 h and gates everything.
- **Stop conditions:** G0 fails → single confirmatory cell and write the bound. G1 fails for all compressors →
  report τ-vs-compression table only. Torchao's int4 tinygemm lacking a shape for the drafter's GEMMs on
  sm80 → fall back to int8 and say so; do not report a bf16 dequant-at-load as a speedup.
- **Risks:** (a) CUDA-graph capture with quantized weights may force recaptures or a fallback; record
  `graph_recaptures` and the kernel mode per row. (b) The drafter's remote code (`dflash.py`) may allocate
  buffers keyed to dtype; patching after load can break graph capture. (c) Pruning 5→4 layers changes
  `num_hidden_layers`, and the checkpoint's `num_target_layers: 36` mapping may assume 5 draft layers; A9 is
  therefore last and droppable. (d) A Qwen3-8B bf16 target plus a quantized drafter may not co-reside under
  the existing memory plan — check before Phase 2.

## 10. Open questions for the user

1. Is depth pruning in scope for this round, or is quantization-only acceptable if G0 shows a small share?
2. Should the headline be stated as "drafter compression × verify window" (my framing) or as "VLC + compressed
   drafter" (the user's original phrasing) in the report title? No measurement consequence.
