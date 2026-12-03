# DFlash, the gap, and VLC — a walkthrough

**One sentence.** DFlash drafts a 16-token block in one forward pass and verifies the whole block in one target pass; at serving batch that shipped configuration is no faster than plain decoding, and the fix is to verify fewer columns rather than draft narrower — a fix whose *novel* half we tested and could not support.

Everything below is read from `docs/` and the measured JSON in `results/`, `results_det/` and `experiments/standalone/`. No number here is projected except the one labelled PROJ in §5.

---

## 1. What DFlash does

You know speculative decoding: a cheap drafter proposes, the target verifies in parallel, you commit the longest accepted prefix. DFlash changes one thing — **how the drafter proposes**.

| | classic spec-dec | DFlash |
|---|---|---|
| drafter passes per round | 1 per token (autoregressive) | **1 per block** |
| proposals per pass | 1 | up to 16 (γ) |
| drafter attention | causal | **bidirectional inside the block** |

The bidirectional point is the load-bearing one. `dflash.py:41` in the drafter checkpoint (not this repo) sets `is_causal = False` and the drafting forward at `:244` passes the same, so **position *i* of the draft is computed with the entire block in view**. Consequence: proposal *i* of a 16-block and proposal *i* of an 8-block are *different tokens*, not a prefix relation. That single fact is what makes "draft width" and "verify length" two genuinely different knobs, which the whole project turns on.

Terms used below:

- `b` = **draft width**, token slots the drafter computes per round.
- `k` = **verify window / columns**, positions the target verifies in one pass, `k = submitted drafts + 1`. The `+1` is the target's own correction token and is free.
- `τ` = **accepted tokens committed per round**, free correction token included. `τ = 1` is plain decoding.
- `c` = **concurrency**, simultaneous requests in the serving batch.
- AR = plain autoregressive decoding of the target, no speculation. (Not EAGLE-3; no EAGLE-3 arm ran in this repo.)

Paper's headline: **5.1× at c=1** on Qwen3-8B.

## 2. The gap: three things visible in DFlash's own tables

**C1 — the headline is a batch-1 number, and it dies at serving batch.** The paper's Table 3 shows 5.1× → 2.8× by c=32. We measured it on one A100 (`docs/RESULTS-SECTION.md` §2):

| pass | AR tok/s | A0 (16/17) tok/s | A0 / AR |
|---|---|---|---|
| c=1, default | 88.91 | 301.44 | **3.39×** |
| c=32, default, seed 0 | 2451.1 | 2245.11 | **0.916×** |
| c=32, default, seed 1 | 2460.8 | 2234.5 | **0.908×** |
| c=32, default, seed 2 | 2461.1 | 2461.8 | **1.000×** |
| c=32, deterministic kernels | 993.58 | 1674.29 | 1.685× |

At serving concurrency the shipped DFlash arm is **at or below no-speculation at all**. And our A0 did not reproduce the paper's 5.1× even at c=1 — it gave 3.39× (4.08× with batch-invariant kernels), so the pre-registered reproduction check (R5, ≥4.59×) fired and **our A0 replaced the paper's as the baseline**; every ratio in the project is against ours, never against 5.1×.

**C2 — the EAGLE-3 comparison confounds capacity with parallelism.** DFlash's drafter is 5–8 layers; EAGLE-3's is a 1-layer head. The paper's own Table 6 contains the compute-matched row and never compares it.

**C3 — the declared future work is the wrong knob.** DFlash proposes *adaptive block size*. Cutting the block 16→8 costs real acceptance: paper τ 8.01→5.09; ours 5.861→5.001 (−14.7%), measured at c=1 against the paper's Table 8 diagonal within 7.4%.

**Root cause of the collapse** — verified from round times, not inferred:

| arm | c=1 ms/round | c=32 ms/round | growth |
|---|---|---|---|
| A0 (17 columns) | 15.41 | 50.74 | **3.29×** |
| A1 (9 columns) | 15.05 | 30.31 | **2.01×** |

The **verification pass saturates**, drafting does not. One dense target pass costs time proportional to its column count, and at batch 32 that pass fills the GPU.

## 3. VLC: draft wide, verify narrow

**Definition.** `VLC(b, k)` = draft with block width `b`, verify only the first `k` proposals. Per round, the controller submits only the prefix worth verifying, chosen from the drafter's own per-position confidence. Training-free, no new model, no checkpoint change.

`τ_k(b) = E[min(a, k)]` where `a` is the accepted prefix of the block-`b` draft. Since `k` is shared, **the τ ceiling is identical for both arms** — the only difference is which tokens land in those 9 slots.

**Why it should work.** The verify pass is one dense block whose cost scales with columns; how many drafted tokens you choose to *submit* costs nothing extra. So you can keep the wide drafter's better proposals and pay only for a narrow verification window. The pre-registered comparison (`docs/EXPERIMENTS.md` §2b) was:

- treatment **VLC(16, 9)** — 16-slot draft, 9-column window
- control **D8 = arm A3** — inference block 8, same 9-column window
- only drafter width differs; same checkpoint, byte-identical AR prefixes, same kernel mode.

## 4. What the experiments returned — including the part that failed

**The novel claim failed.** `scripts/decide.py` and `scripts/vlc.py` on 7,079 rounds:

| quantity | measured | bar | verdict |
|---|---|---|---|
| `τ_9(16) / τ_9(D8)`, math500 | **1.018**, 95% CI [0.989, 1.049], 20W/12L, p=0.215 | ≥1.05 | **FAIL** |
| `τ_9(16) / τ_9(D8)`, mtbench | 1.052, CI [1.016, 1.094], 25W/7L | ≥1.05 | pass (small) |
| predicted tok/s ratio | 1.013 | ≥1.10 | **FAIL** |
| **H4-VLC overall** | | | **NOT SUPPORTED** |

The nine-width sweep explains why (15,594 rounds, blocks 8–16): at a **fixed** verify length, changing the drafter's width moves acceptance by **under 3% and not monotonically** (block 14 is the minimum, block 16 the maximum, rank correlation 0.38). Raising the *window* from 9 to 16 columns moves it **+19.7%**. So acceptance is a property of the **verify window**, and draft width is only a **ceiling on that window**, not a quality parameter.

**What survives — the load critique and the window remedy.** Measured end to end, c=32, math500 (`docs/RESULTS-VLC.md` Table 1):

| method | b / k | τ | ms/round | tok/s | ×AR | ×DFlash |
|---|---|---|---|---|---|---|
| DFlash | 16 / 17 | 5.516 | 50.74 | 2245.1 | 0.92× | 1.000× |
| VLC (composed) | 16 / 9 | 4.896 | 30.31 | 3019.7 | 1.23× | 1.345× |
| D8 (measured) | 8 / 9 | 4.856 | 29.35 | 3370.4 | 1.38× | 1.501× |
| AR | 1 / 1 | 1.000 | 0.41 | 2451.1 | 1.00× | 1.092× |

mtbench repeats it: D8 at 1.460× over DFlash, DFlash at 0.63× AR. The crossover between wide and narrow windows sits between c=8 and c=16; below it the wide window wins by up to 1.16×, above it the narrow one wins and the gap widens with load.

**The cost model's two fitted parameters were both wrong, and that is a result:**

| parameter | predicted | measured |
|---|---|---|
| ρ (share of a verify pass that is pure weight-read, invariant to columns) | 0.50 | **0.14** |
| w_tail (share of blocks whose acceptance exceeds the truncation cap) | 0.10 | **0.39** |

Verification is **not** weight-read-dominated, and the clipped tail is **four times** larger than assumed. That is exactly why the README's projection (+15.6% / +29.3% / +35.1%) did not materialise: it was fitted to LibraSpec's single published +15.6% anchor, not measured.

Two items that must travel with any sentence drawn from this section:

1. **`decide.py` prints `verdict: INVALID RUN`.** H6 (losslessness) fails on the default-kernel grid because two identical AR runs agree on only 27/64 generations — that grid measures backend nondeterminism, so no *quality* claim may be quoted from it. Losslessness rests solely on `results_det/`, where every arm matches AR 64/64 and A1/A3 read 0.9903. Throughput ratios taken *within* one kernel mode still stand, labelled with their mode.
2. **VLC never ran end to end.** SGLang 0.5.23's `speculative_num_draft_tokens` sets the drafter block and the verify length at once, so `draft 16 / verify 9` is a hard `ValueError` (F5). VLC's row is **composed** (acceptance from a batch-1 harness, round cost from the batch-32 engine), and the composition was shown to over-predict by 14% under CUDA graphs — so the defensible interval is **1.18×–1.41×**, not 1.345× to four figures. Table 1's τ column (pooled, engine-scaled) and its tok/s column (paired, harness-derived) come from two different derivations and differ by ~10%; quote the interval.

## 5. A second lever we tested: compressing the drafter

The obvious next question after the window result — if acceptance is a property of the verify window, can we
shrink the *drafter* instead and bank the time? Yes for bits, no for layers.

**The drafter is worth attacking at all** because it is 35.1% of a serving round at c=1, 28.1% at c=8 and
16.5% at c=32 (`drafter_share.json`): 1.049 B params, 5 layers, 2000 MiB, 5.41 ms of a 15.41 ms round at
batch 1. The payoff ceiling is therefore 1.54x / 1.39x / 1.20x, and nothing larger is available from any
drafter-only change.

| lever | what it costs | τ ratio | net tok/s | verdict |
|---|---|---|---|---|
| 8-bit weights (QDQ) | nothing: weights stay bf16, only numerics change | 1.007 [0.97, 1.03] | not measurable | free |
| 4-bit weights (QDQ) | 25.6% relative output change, 26.6% of rounds accept a different count | 0.993 [0.96, 1.04] | not measurable | **free** |
| drop one of five layers (middle) | 0.856 B, 1632 MiB, 4.30 ms at batch 1 | **0.837** [0.77, 0.90] | 0.90 / 0.89 / 0.87 | slower |
| drop one of five layers (last) | same size, same speed | **0.658** [0.56, 0.75] | 0.71 / 0.70 / 0.68 | slower |

**Why 4-bit weights are free and a missing layer is not.** Quantizing changes each layer's output by a
little (2.45% at int8, 25.6% at int4 relative), but the target's argmax almost never flips, so the accepted
prefix is unchanged: 26.6% of rounds accept a different *count* at int4 yet the aggregate τ is statistically
identical. Deleting a layer removes a whole residual stage, and the proposal distribution moves enough that
30 of 32 prompts lose acceptance.

**Why the number that decides it is a ratio, not a speedup.** A cheaper drafter buys
`round / (round - saving)` of round time, then acceptance multiplies it. Inverting gives break-even
acceptance of **0.928 at c=1**, 0.946 at c=8, 0.968 at c=32 — the bar rises with concurrency because the
drafter is a smaller share of a bigger round. Depth pruning lands at 0.658-0.837, so it loses 10-32% of
throughput at every load; the last layer is worse than the middle one, which is consistent with the last
layer writing most directly into the proposal head but is one measurement, not a proven mechanism.

**The end-to-end 4-bit cell does not exist, and that is the result to carry forward.** Every int4
weight-only GEMM available on this stack is *slower* than bf16 on an A100: `_weight_int4pack_mm` runs
0.89x at batch 1 and 0.27x at batch 48, and torchao 0.18's int4 path needs `mslk`, whose PyPI package is a
0.0.0 stub. So the 1.33x / 1.25x / 1.13x that a 3.5x-cheaper int4 drafter *would* reach is a projection and
is never quoted as a measurement; `decide.py --drafter-compression` prints H10 and H11 as **N/A**, not as
passes or failures.

## 6. One-line version for the report

Second line, if the drafter comes up: its **bits are free and its depth is not** — 4-bit weight
quantization leaves acceptance at 0.993 of bf16 while deleting one of its five layers costs 16-34% of
acceptance and 10-32% of throughput, and no int4 GEMM on this stack is faster than bf16, so the drafter's
35% share of a batch-1 round is not currently collectable.

First line: DFlash's speedup is a batch-1 artefact — at c=32 the shipped block-16 configuration is at parity with plain decoding and the collapse is in the verify pass, not the drafter; verifying 9 columns instead of 17 recovers 1.33–1.50× and is the remedy, while the "better knob" claim (a wider drafter buying more acceptance inside a narrow window) is refuted at 1.018 [0.989, 1.049] on a bidirectional-block drafter.

## 7. Sources

| claim | source |
|---|---|
| block attention bidirectional | drafter checkpoint `dflash.py:41`, `:244` (quoted in `docs/EXPERIMENTS.md` §2b) |
| c=1 and c=32 throughput, ratios | `results/A0_math500_c1_s0.json`, `results/A0_math500_c32_s0.json`, `results/A5_*`, `results_det/*` |
| round-time growth | `ms_per_round_p50` in `results/A0_math500_c32_s0.json` (50.736) and `results/A1_math500_c32_s0.json` (30.309) |
| τ_9(16), τ_9(9), paired ratio, CI, sign test | `experiments/standalone/accept_math500.json`, `scripts/vlc.py` |
| nine-width sweep | `experiments/standalone/accept_math500_sweep.json`, `docs/RESULTS.md` F17 |
| composed VLC value and its trust interval | `scripts/vlc_tokps.py`, `docs/RESULTS.md` F16 |
| ρ, w_tail measured | `uv run python scripts/decide.py` |
| hypothesis thresholds, frozen before runs | `docs/EXPERIMENTS.md` §2, §2b |
| drafter cost, share, ceilings | `experiments/standalone/drafter_cost.json`, `drafter_cost_drop4.json`, `drafter_share.json`; RESULTS F22 |
| τ under 8/4-bit weights, paired CIs | `experiments/standalone/accept_qdq{0,4,8}.json`, `accept_qdq_summary.json`; RESULTS F19 |
| τ and net effect under depth pruning | `accept_prune{2,4}.json`, `accept_prune_summary.json`, `prune_net_effect.json`; RESULTS F20 |
| int4 kernel availability on sm80 | `int4_kernel_probe.json`; RESULTS F21 |
| H8-H12 verdicts | `uv run python scripts/decide.py --drafter-compression` |
| H6 / kernel-mode rule | `docs/RESULTS.md` F6, F11 |
