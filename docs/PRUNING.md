# Pruning the drafter: what it costs, what it buys, and why it is a tax

**Verdict, first.** Deleting one of the DFlash drafter's five layers makes the drafter 19-21% cheaper and
costs 16-34% of its acceptance. Every concurrency loses throughput: **net tok/s 0.680-0.902** against
1.000 for the same drafter unpruned, and no cell is close to break-even. The break-even acceptance ratio is
0.928 at c=1 and *rises* to 0.968 at c=32, so the margin gets worse exactly where the drafter is a smaller
share of the work. Depth pruning is refuted as a lever on this drafter. Its bits are free (an earlier arm
found 4-bit weights cost no acceptance); its depth is not.

The rest of this document is the experiment, every number it produced, and the parts that did not go to plan.

---

## 1. What "losing accuracy" means here, and why the question is really about acceptance

Speculative decoding with an exact rejection rule at the target returns the target's own greedy output
regardless of drafter quality: a worse drafter causes fewer accepted tokens, never a different token. So
pruning cannot cost answer accuracy. Under the repo's losslessness check (`exact_match_ar` against plain AR
in deterministic mode, H6) a pruned arm is either correct or broken, never "slightly less accurate".

What a pruned drafter actually spends is **acceptance**, written `tau`: the mean number of tokens a round
commits before the target rejects one. A serving round costs one drafter pass plus one target verify pass.
Making the drafter cheaper multiplies round throughput by

```
round_gain    = round_ms / (round_ms - saved_ms)          # saved_ms = drafter_ms(bf16) - drafter_ms(pruned)
net tok/s     = round_gain * (tau_pruned / tau_bf16)      # the ratio the experiment measures
break-even    = 1 / round_gain                            # the smallest tau ratio that does not lose
```

so the question "is the speedup worth the accuracy drop" is the inequality
`tau_pruned / tau_bf16 >= 1 / round_gain`. Everything below is an attempt to measure that ratio honestly.

## 2. The drafter and what was pruned

| property | value |
|---|---|
| checkpoint | `z-lab/Qwen3-8B-DFlash-b16` (block drafter for `Qwen/Qwen3-8B`) |
| parameters | 1,048,626,432 (bf16: 2,000 MiB of weights) |
| decoder layers | 5, each 192,946,432 params (368 MiB bf16) |
| draft block | 16 tokens per proposal |
| target layers tapped | `[1, 9, 17, 25, 33]`, concatenated to a 20,480-wide hidden input |

The intervention is **structured depth pruning**: `del draft.layers[i]` on the five-layer `ModuleList`, no
retraining, no re-indexing, no calibration. Two positions are admissible:

* `i = 4` (last layer): the final hidden state becomes layer 3's output, then the existing norm and head.
* `i = 2` (middle layer): layer 4 still runs and is still last, so the head sees a full-depth refinement.

A third position, `i = 0`, is **inadmissible rather than null**. Deleting the first layer leaves the
remaining layers numbered 1..4 while the drafter's `DynamicCache` indexes by `layer_idx`; the forward dies in
`apply_rotary_pos_emb` with `tensor a (17) vs b (135)` at dim 2. The raw traceback is retained
(`logs/drop0_full.log`, `PY-RC=1`). Pruning this drafter by depth is mechanically valid only from the tail or
the middle, or with every remaining layer re-indexed and its cache rebuilt. That was not done, so head
pruning is untested, not refuted.

## 3. The experiment

### 3.1 Shape

Three gates in falsification order, pre-registered in the plan file before any cell ran (gate G1 and its
0.95 bar in §4, hypotheses H8-H12 in §6 of
`.hermes/plans/2026-11-26_084443-drafter-compression-x-vlc.md`), then recorded in `docs/EXPERIMENTS.md`:

1. **G0, payoff bound.** How much of a serving round is the drafter? If it is small, nothing on the drafter
   can pay. Already measured: 35.1% / 28.1% / 16.5% at c = 1 / 8 / 32, ceilings 1.54x / 1.39x / 1.20x
   (`experiments/standalone/drafter_share.json`). G0 passes at every concurrency, so G1 is the binding gate.
2. **G1, acceptance.** Does `tau` survive the intervention? Measured on frozen contexts with the harness
   below, one paired comparison per prompt against the unpruned drafter.
3. **G2, end-to-end.** Only reached by an arm that passes G1. No pruning arm passed, so G2 was not run for
   pruning; the net numbers in §4.5 are the projection described in the caveats, not an engine measurement.

### 3.2 Harness and why it is a valid instrument

`experiments/standalone/run_accept.py`, one process per arm:

* 32 frozen math500 prompts (the same frozen set the engine runs), `--prompt-mode raw`, an `ar_len=128`
  greedy AR prefix per prompt, `max_new=48`.
* For each context, the loop drafts a block, verifies it with the target, and records the committed count
  per round. One pass per block width gives `tau_k(b) = E[min(committed, k)]` for every verify window `k`,
  so the same rounds price every `k` (a round commits `min(committed, k)` for any window).
* **Reference gate.** Before measuring, the loop is diffed token for token against the checkpoint's own
  `spec_generate` (`REFERENCE_MISMATCH` aborts the run) and its tau must clear a floor
  (`REFERENCE_DEGENERATE` aborts). Both pruned arms printed `REFERENCE_OK mode=raw`, with its own tau read
  at 2.63 (last layer) and 3.36 (middle) against a 1.50 floor, so the loss was visible in the second
  instrument too, not just in the harness it was meant to check.
* **Pre-flight gate on the intervention itself.** A prune that silently does nothing would report "no
  acceptance loss" while measuring nothing. `experiments/standalone/prune_perturb.json` re-measures the
  `qdq_gate.py --drop-layer` quantity: relative output change on one fixed batch is **0.315** (drop 4) and
  **0.185** (drop 2), finite, correctly shaped, and not identical to the base output. Re-measured on the
  host (RTX 3050, sm_86, torch 2.15.0+cu132) because the committed A100 reading of 0.303 has no retained
  log; the two agree that the pruned drafter's numerics move materially.

### 3.3 Arms, and the bars they had to clear

Commands, verbatim from the driver (`logs/box/tau_prune.sh`, `logs/box/tau_drop0.sh`):

```bash
python experiments/standalone/run_accept.py --bench math500 --prompt-mode raw \
  --prompts 32 --blocks 16,8 --ar-len 128 --max-new 48 \
  --drafter-drop-layer {2,4,0} --out experiments/standalone/accept_prune{L}.json
python experiments/standalone/drafter_cost.py --drop-layer 4 --batch 1,8,32 --iters 60
```

| ID | statement | bar (pre-registered) | measured |
|---|---|---|---|
| H10a | one of five layers can go without paying acceptance | `tau_k9(pruned)/tau_k9(bf16) >= 0.95` | 0.658 (last) / 0.837 (middle) |
| H10b | the drafter saving pays for the acceptance loss | net tok/s >= 1.00 | 0.680-0.902 |
| H10c | pruning is the cheaper lever than quantization | prune at least as good as int4 on tau and on the round | 0.658-0.837 against 0.993; round gain 1.033-1.078 against 1.33 |
| H12 | pruning is not dominated by quantization (the same bar, pre-registered form) | `tok/s(pruned) >= tok/s(int4)` at equal-or-better tau | FAIL |

H10c is the comparison the original question implies, and it is the one that decides "worth it". 4-bit
drafter weights were already measured at **tau ratio 0.993** (95% CI includes 1), i.e. free on the accuracy
side, with 4x fewer weight bytes and a 1.33x round ceiling if a faster kernel existed (`docs/RESULTS.md`
F19, F21). Pruning's saving is 18.4% of the weights and 19-21% of the drafter's latency, and it costs 16-34%
of acceptance. Against a lever that costs nothing on that axis, a saving of 7.8% of a round at c=1 (against a
projected 25% for int4) that spends the one quantity the trade is about does not compete: the verdict line
reads *quantization free, pruning refuted*, and H10c is why.

### 3.4 Environment

A100 80 GB PCIe (sm_80), driver 580.196.11, CUDA 13.0, torch 2.14.1+cu130, sglang 0.5.23 for the engine
round times, transformers 5.19.0 (`logs/ENV_REPORT-2026-11-26.txt`). Round times come from
`results/A0_math500_c{1,8,32}_s0.json:ms_per_round_p50` = 15.4096 / 19.4146 / 50.7361 ms. Drafter latencies
are standalone, CUDA-event p50 over 100 iterations (control) and 60 (pruned), worst repeat drift 1.8% and
1.0%.

## 4. Results

### 4.1 Acceptance (`tau_k9`, paired per prompt)

`tau_k9` is the mean of `min(committed, 9)` per prompt, then averaged over the 32 prompts. Each prompt weighs
the same regardless of how many rounds it needed. The interval is a paired t interval over per-prompt
differences (df = 31); the committed summary carries a percentile bootstrap instead, which reproduces to
within 0.01 of these endpoints (see §7).

| drafter | tau_k9 | paired diff vs bf16 | 95% CI | ratio | prompts worse |
|---|---|---|---|---|---|
| bf16 (control) | 4.867 | - | - | 1.000 | - |
| drop layer 2 (middle) | 4.075 | -0.792 | [-1.135, -0.449] | 0.837 | 26/32 |
| drop layer 4 (last) | 3.202 | -1.664 | [-2.166, -1.163] | 0.658 | 30/32 |

Two prompts improve under the tail prune and six under the middle prune, so the loss is a strong tendency,
not a law. It is also not an artifact of the 9-token window: with the window removed (`tau_k16`, i.e. the
unclipped mean committed tokens per round, block 16), the ratios are 0.717 and 0.549, and the tail prune
loses on 32 of 32 prompts.

| drafter | tau_k16 (unclipped) | ratio | prompts worse |
|---|---|---|---|
| bf16 (control) | 5.891 | 1.000 | - |
| drop layer 2 (middle) | 4.226 | 0.717 | 28/32 |
| drop layer 4 (last) | 3.233 | 0.549 | 32/32 |

Even the favourable end of the paired-difference interval misses the 0.95 bar: the 95% CI's upper bound
implies `tau` of 4.418 (middle, ratio 0.908) and 3.704 (last, ratio 0.761). The refutation does not depend on
the point estimate.

The instrument's calibration is visible here. The harness's per-prompt tau at block 16 is 5.891 against the
engine's own 5.639 on the same benchmark (+4.5%), which is the cross-instrument agreement `run_accept.py`
asks for. The pooled-over-rounds tau stored in each artifact's `tau` table is lower (4.861 at k=16) because
prompts whose drafter does worse produce more rounds and therefore more weight; that is why the printed
`TAU b16:k9=` lines in `logs/tau_prune_markers.log` read 2.97 and 3.69 while the headline numbers are 3.20
and 4.08. Same rows, different estimator. The per-prompt one is reported everywhere.

### 4.2 Where the acceptance is lost

Per-prompt mean of `min(committed, k)` as the verify window widens, from the same rounds:

| k | bf16 (control) | drop layer 2 (middle) | drop layer 4 (last) |
|---|---|---|---|
| 1 | 1.00 | 1.00 | 1.00 |
| 2 | 1.81 | 1.82 | 1.78 |
| 3 | 2.50 | 2.44 | 2.32 |
| 4 | 3.06 | 2.91 | 2.65 |
| 5 | 3.54 | 3.28 | 2.87 |
| 6 | 3.95 | 3.59 | 3.02 |
| 7 | 4.30 | 3.81 | 3.11 |
| 8 | 4.60 | 3.96 | 3.17 |
| 9 | 4.87 | 4.08 | 3.20 |
| 10 | 5.09 | 4.15 | 3.22 |
| 11 | 5.30 | 4.19 | 3.22 |
| 12 | 5.46 | 4.20 | 3.23 |
| 13 | 5.60 | 4.22 | 3.23 |
| 14 | 5.70 | 4.22 | 3.23 |
| 15 | 5.79 | 4.23 | 3.23 |
| 16 | 5.89 | 4.23 | 3.23 |

A round always commits at least one token, the target's own greedy token carried over from the previous step,
which is why `tau_k1 = 1.00`; the first draft position is therefore position 2. The quantity that matters is
the marginal survival `p_j`, the chance that draft position `j` is also accepted given position `j-1` was,
equal to `tau_j - tau_{j-1}`. Selected positions:

| position | bf16 (control) | drop layer 2 (middle) | drop layer 4 (last) |
|---|---|---|---|
| 2 | 0.81 | 0.82 | 0.78 |
| 3 | 0.68 | 0.63 | 0.54 |
| 4 | 0.56 | 0.47 | 0.33 |
| 5 | 0.48 | 0.37 | 0.23 |
| 6 | 0.41 | 0.31 | 0.14 |
| 8 | 0.30 | 0.16 | 0.05 |
| 10 | 0.23 | 0.08 | 0.01 |
| 12 | 0.17 | 0.02 | 0.00 |
| 16 | 0.10 | 0.00 | 0.00 |

The tail-pruned drafter is essentially out of drafts by position 11: `p_12` rounds to 0.00. Its 16-token
block therefore buys 0.03 tokens over a 9-token window (`tau_k16 - tau_k9`), against 1.02 tokens for the
control. Two consequences follow. First, the wide block is wasted work on the pruned drafter, so its real
cost per useful token is worse than the latency table suggests. Second, the loss depends on the window it is
measured at: the tail ratio is 0.658 at k=9 and 0.549 at k=16, so a single-window measurement would
understate how badly the pruned drafter wastes verify columns. That is the interaction the VLC experiment
exists to isolate.

### 4.3 The loss is not a block-16 artifact

Block 8 (9-column verify geometry), same contexts, `tau_k8` = mean committed per round:

| drafter | tau_k8 at block 8 | ratio | prompts worse |
|---|---|---|---|
| bf16 (control) | 4.487 | 1.000 | - |
| drop layer 2 (middle) | 3.714 | 0.828 | 27/32 |
| drop layer 4 (last) | 2.756 | 0.614 | 32/32 |

The ratios move by at most 0.044 from the block-16 measurement (0.658 -> 0.614 for the tail, 0.837 -> 0.828
for the middle), so the conclusion is about the drafter, not about the draft width it was tested at.

### 4.4 The speed side

The pruned drafter really is cheaper. Same shapes as a serving round (cache 128, one anchor token, block 16):

| batch | bf16 ms (100 iters) | 4-layer ms (60 iters) | cut |
|---|---|---|---|
| 1 | 5.409 | 4.299 | 20.5% |
| 8 | 5.465 | 4.412 | 19.3% |
| 32 | 8.396 | 6.767 | 19.4% |

Weights fall 2,000 -> 1,632 MiB and parameters 1.049 B -> 0.856 B, i.e. one 368 MiB layer (18.4% of the
weights) for a 19-21% latency cut: the forward is memory-bound at these shapes, which is why the latency cut
slightly exceeds the byte cut. As a share of a serving round the drafter goes 35.1% -> 27.9% at c=1,
28.1% -> 22.7% at c=8, 16.5% -> 13.3% at c=32, worth a `round_gain` of 1.078, 1.057, 1.033.

### 4.5 Net throughput, and the number that decides it

`net = round_gain * tau_ratio`; `break-even tau` is the ratio at which a round's saving exactly pays for the
extra rounds a token needs. `projected tok/s` applies the ratio to the control's recorded tok/s and is a
projection, never a measurement (§7).

| drafter | c | drafter ms | saved ms | share of round | round gain | tau ratio | net tok/s | break-even tau | projected tok/s | rounds per token |
|---|---|---|---|---|---|---|---|---|---|---|
| bf16 (control) | 1 | 5.409 | 0.000 | 35.1% | 1.000 | 1.000 | **1.000** | 1.000 | 301 | 0.205 |
| bf16 (control) | 8 | 5.465 | 0.000 | 28.1% | 1.000 | 1.000 | **1.000** | 1.000 | 1391 | 0.205 |
| bf16 (control) | 32 | 8.396 | 0.000 | 16.5% | 1.000 | 1.000 | **1.000** | 1.000 | 2245 | 0.205 |
| drop layer 2 (middle) | 1 | 5.409 | 1.111 | 27.9% | 1.078 | 0.837 | **0.902** | 0.928 | 272 | 0.245 |
| drop layer 2 (middle) | 8 | 5.465 | 1.053 | 22.7% | 1.057 | 0.837 | **0.885** | 0.946 | 1231 | 0.245 |
| drop layer 2 (middle) | 32 | 8.396 | 1.629 | 13.3% | 1.033 | 0.837 | **0.865** | 0.968 | 1942 | 0.245 |
| drop layer 4 (last) | 1 | 5.409 | 1.111 | 27.9% | 1.078 | 0.658 | **0.709** | 0.928 | 214 | 0.312 |
| drop layer 4 (last) | 8 | 5.465 | 1.053 | 22.7% | 1.057 | 0.658 | **0.696** | 0.946 | 968 | 0.312 |
| drop layer 4 (last) | 32 | 8.396 | 1.629 | 13.3% | 1.033 | 0.658 | **0.680** | 0.968 | 1526 | 0.312 |

Read the columns together: the drafter gets 20% cheaper, the round gets 3-8% cheaper, and acceptance falls
16% or 34%. The round is mostly target verification, so the saving is small in the denominator that
determines throughput. That is the whole result.

### 4.6 Drafter time per accepted token

The clearest way to see the trade as a tax rather than a trade:

| drafter | tau_k9 | drafter ms (c=1) | ms per accepted token (c=1) | drafter ms (c=32) | ms per accepted token (c=32) |
|---|---|---|---|---|---|
| bf16 (control) | 4.867 | 5.409 | 1.111 | 8.396 | 1.725 |
| drop layer 2 (middle) | 4.075 | 4.299 | 1.055 | 6.767 | 1.661 |
| drop layer 4 (last) | 3.202 | 4.299 | 1.342 | 6.767 | 2.113 |

The middle prune is marginally cheaper per accepted token *in drafter time* (1.055 vs 1.111 ms) and still
slower end to end, because the drafter is a third of a round and throughput is counted per round. At c=1 the
middle prune needs 0.2454 rounds per token against 0.2055 for the control: the extra 0.0399 rounds cost
0.615 ms of round time per token, the cheaper round returns 0.273 ms, and the net is **+0.343 ms per token**
(3.166 -> 3.509 ms), which is the 0.902 in the table above. The tail prune is worse on both counts: +0.1068
rounds per token, +1.299 ms per token. The per-token view also shows why "the drafter is cheaper" is not a
defence: at c=32 the tail-pruned drafter spends 2.113 ms of drafter time per accepted token against 1.725 ms
for the drafter it replaced.

### 4.7 What a retrained 4-layer drafter would have to recover

The pruning here is untrained surgery; a 4-layer drafter distilled from the 5-layer one would recover some
acceptance. The bar for it to be worth building, on the pre-registered throughput rule:

| drafter | c | tau needed to break even | tau measured | share of the lost acceptance |
|---|---|---|---|---|
| drop layer 2 (middle) | 1 | 4.516 | 4.075 | 56% |
| drop layer 2 (middle) | 8 | 4.603 | 4.075 | 67% |
| drop layer 2 (middle) | 32 | 4.710 | 4.075 | 80% |
| drop layer 4 (last) | 1 | 4.516 | 3.202 | 79% |
| drop layer 4 (last) | 8 | 4.603 | 3.202 | 84% |
| drop layer 4 (last) | 32 | 4.710 | 3.202 | 91% |

A tail-pruned drafter would have to recover 79% of what it lost to break even at c=1 and 91% at c=32; a
middle-pruned one, 56% to 80%. That is the honest form of "is it worth it": not "can a retrained 4-layer
drafter beat an untrained one" (it probably will) but "can it land within a few percent of the 5-layer one",
which is a much harder ask for a model whose layers each carry 192 M parameters of the function.

## 5. What was found

1. **Depth pruning costs 16% (middle) to 34% (last) of acceptance.** Ratios 0.837 and 0.658 with paired
   intervals excluding zero by a wide margin; 26/32 and 30/32 prompts worse; the interval's favourable end
   still misses the 0.95 bar (0.908 and 0.761).
2. **The saving is real but structurally small.** 19-21% of the drafter, 1.11 / 1.05 / 1.63 ms at c = 1 / 8 /
   32, which shortens a round by 7.8 / 5.7 / 3.3%. The ceiling on any drafter-side win at these shares is
   1.54x / 1.39x / 1.20x, so removing a fifth of the drafter converts to 14-17% of its own ceiling at either
   end of the concurrency range.
3. **Net throughput falls at every concurrency, monotonically with c**: 0.902/0.885/0.865 (middle) and
   0.709/0.696/0.680 (last) at c = 1/8/32. The direction is not marginal and not concurrency-dependent.
4. **Break-even acceptance rises with concurrency** (0.928, 0.946, 0.968) while the measured ratio is flat
   in c. Batching makes this lever worse, because the drafter's share falls as the verify pass grows.
5. **Which layer you delete matters more than how much you delete.** Both arms remove one of five layers and
   the same 18.4% of weights; the tail costs 0.658 and the middle 0.837. Keeping the final refinement stage
   before the head is worth ~0.18 of tau ratio. *Hypothesis, not tested:* the last layer is the one that
   maps the stack's representation onto the vocabulary the head reads, so it has the least redundant
   function. Testing it would need the re-indexed, cache-rebuilding copy of the drafter that the `i = 0`
   constraint currently blocks, and then an ablation per position.
6. **The pruned drafter wastes its wide block.** Marginal survival falls to 0.05 by position 8 and 0.00 by
   position 12 (tail), so a 16-token draft buys 0.03 tokens over a 9-token window. Any deployment of a
   pruned drafter should shrink the block, which removes part of the speed advantage the pruning was for.
7. **Pruning is dominated by weight quantization on this drafter.** 4-bit weight-only QDQ (same numerics as a
   real int4 format, zero speed change) measured tau ratio 0.993 with a CI including 1, and would be worth
   up to 1.33x if a faster kernel existed. Pruning is 0.680-0.902 today, from a lever that costs acceptance.
   The comparison is not close, and it is the reason the verdict line reads *quantization free, pruning
   refuted*.
8. **The question "is the accuracy loss worth the speedup" has an answer that does not need a kernel**: the
   speedup is obtainable (the pruned drafter runs 19-21% faster as a module) and it is still not worth it,
   because the acceptance loss is spent at every token while the time saving is spent once per round. This
   is the one pruning-related conclusion that does not depend on the missing int4 GEMM.

## 6. What this does and does not establish

**Established for this drafter, these prompts, this geometry.** Dropping one of five layers by depth, with no
retraining, loses throughput at every tested concurrency; the loss is larger when the deleted layer is the
last one; it is larger than the win from the same drafter's quantization to 4 bits.

**Not established.** That depth pruning cannot work in general, or on this drafter after distillation. That
head or width pruning fails (untested; layer 0 is inadmissible for a cache reason, not an accuracy result).
That the projection transfers to a real engine cell (never run: no pruning arm passed G1). That other
benchmarks behave the same (math500 only).

**The strongest counterargument, and why it does not move the verdict.** A distilled 4-layer drafter trained
to imitate the 5-layer one could plausibly recover most of the acceptance loss, and vendor-style
prune-then-distill pipelines routinely do. But the bar is not "recover most": it is 79% (tail, c=1) to 91%
(tail, c=32) of everything that was lost, at 20% cheaper drafter and 3-8% cheaper round. Meanwhile the same
round saving is available from 4-bit weights at a measured acceptance cost of about zero, if the kernel
exists. Pruning has to beat quantization to be the right lever, and it starts 0.16 (middle) to 0.34 (tail) of
tau ratio behind. That is the comparison the pre-registered H10c made, and it failed by the widest margin in
the set.

## 7. Threats to validity, stated where they bite

1. **The net numbers are projections.** The round is assumed to shrink by exactly the drafter's delta, and
   the drafter cost is attributed from a standalone run at the serving shapes rather than traced in-engine:
   three hook designs inside sglang recorded zero calls, and the scheduler process is killed without running
   `atexit` (`logs/WORKLOG.md`, 2026-11-26). `drafter_share.json` carries that limitation in its own
   `limitation` field. The sign of the result does not depend on it: acceptance would have to hold at 0.93
   to break even, and it fell to 0.66-0.84.
2. **The ratio is assumed to transfer.** `net = round_gain * tau_ratio` applies a standalone-measured
   acceptance ratio to engine throughput. The harness's absolute tau (5.891 at block 16, per prompt) is
   within 5% of the engine's (5.639 at c=1), which supports the transfer but does not prove the ratio
   transfers: an engine-side optimisation that interacts with drafter depth would break it. Only a real
   in-engine pruned-drafter cell would settle that, and it was not run.
3. **n = 32 prompts, one benchmark, one seed, no recovery training.** The paired design controls prompt
   difficulty, and the block-8 replicate reproduces the ratios to within 0.044, but this is a math500 measurement
   of a drafter that was trained for general drafting. `mtbench` was not run for pruning.
4. **Estimator choice is visible, and it matters.** Per-prompt means (used here) give tau_k9 4.867; pooling
   rounds gives 4.203, because failing prompts generate more rounds. The committed summary and every table
   above use the per-prompt estimator. The `TAU b16:k9=` lines printed to `logs/tau_prune_markers.log` are the
   pooled ones; they are not a different measurement.
5. **The interval method is not recorded in the committed artifact.** `accept_prune_summary.json` reports
   [-2.157, -1.210] and [-1.125, -0.471]; a percentile bootstrap of the paired differences reproduces both to
   within 0.01 at 4,000 resamples, and a t interval gives [-2.166, -1.163] and [-1.135, -0.449]. Both
   exclude zero. The defect is the missing method field, not the number.
6. **The gate number for the intervention is from two devices.** 0.303 on the A100 (recorded in
   `docs/RESULTS.md` F22, log not retained) and 0.315/0.185 re-measured on sm_86 today
   (`experiments/standalone/prune_perturb.json`). The quantity is a bf16 forward's output change, so
   different reduction orders are expected to move the third digit; both readings establish non-identity.
7. **A driver bug cost one arm's log, not its result.** The first `drop 0` run was piped through
   `grep -E` before its exit status was captured, so python's failure was hidden behind grep's success and
   the arm produced no artifact. Re-run with unfiltered logging it failed mechanically
   (`PY-RC=1`, the rotary-embedding shape error above). Lesson applied to the rest of the sweep: capture the
   program's own status and keep its raw log before filtering anything.

## 8. Reproduction

```bash
# tables in this document, and the guard that they still match the committed summaries
uv run python scripts/prune_report.py
uv run python scripts/prune_report.py --check     # exits 1 if a summary disagrees with the raw rows

# the verdict line (H8-H12)
uv run python scripts/decide.py --drafter-compression

# the arms themselves (A100, on the box)
python experiments/standalone/run_accept.py --bench math500 --prompt-mode raw --prompts 32 \
  --blocks 16,8 --ar-len 128 --max-new 48 --drafter-drop-layer 4 \
  --out experiments/standalone/accept_prune4.json
python experiments/standalone/drafter_cost.py --drop-layer 4 --batch 1,8,32 --iters 60
```

Artifacts:

| artifact | what it holds |
|---|---|
| `experiments/standalone/accept_qdq0.json` | control (bf16 drafter), 316 block-16 rounds, 32 prompts |
| `experiments/standalone/accept_prune2.json` | middle layer deleted, 404 rounds |
| `experiments/standalone/accept_prune4.json` | last layer deleted, 514 rounds |
| `experiments/standalone/accept_prune_summary.json` | paired tau9, diffs, bootstrap CIs, wins/losses |
| `experiments/standalone/drafter_cost.json` | bf16 drafter latency, batch 1-32, 100 iters |
| `experiments/standalone/drafter_cost_drop4.json` | 4-layer drafter latency, batch 1/8/32, 60 iters |
| `experiments/standalone/drafter_share.json` | G0: drafter share of a round, ceilings, limitation |
| `experiments/standalone/prune_net_effect.json` | round gain, tau ratio, net ratio, break-even per cell |
| `experiments/standalone/prune_perturb.json` | pre-flight gate: pruned output change, finite, shaped |
| `logs/drop0_full.log`, `logs/tau_prune_markers.log` | the inadmissible arm's traceback; per-arm gate lines |

Related: `docs/RESULTS.md` F19 (quantization costs no acceptance), F20 (this result, short form), F21/F22
(the missing int4 GEMM and the consolidated drafter-compression answer). The pairing matters: pruning is the
arm where the accuracy half of the question costs something, and it is the arm that fails.
