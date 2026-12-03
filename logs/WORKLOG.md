## 2026-11-18 (UTC) — the acceptance instrument, and the first number out of it

commits: e3ba3c6, 8395501, c30b598, 1217f5b, d93b9f9, b155a86, 18fd968, 0196266

- what: three defects in run_accept.py, each found by running it. (1) the reference loop overshot
  the token budget by one. (2) the gate could pass while measuring nothing: at tau 1.03 both loops
  are plain greedy decoding and agree whatever the drafter does, so the gate now refuses a
  reference under 0.6x the engine's tau. (3) two implementations of the same loop: the separate
  draft/verify path reported tau 1.00 on every prompt while the reference loop accepted 3.73
  tokens per round on the same weights, an off-by-one in the verify positions. One validated loop
  now does both the gate and the measurement and records per-round draft and verify times.
- worked: the loop reproduces the checkpoint's own spec_generate token for token on both prompt
  conventions (raw and chat), and the first measurement gives tau_9(16)=3.948 against
  tau_9(9)=3.901, ratio 1.012, inside the pre-committed collapse band.
- partial: F14 is n=8 and has no CI. The harness sits 24% below the engine's absolute tau at block
  16 (4.45 against 5.861) because it decodes from its own greedy contexts and its widest block is
  one column narrower than the engine's; only the ratio travels, and the 32-prompt run decides.
- failed and why: E10 ran the whole benchmark on the off-by-one path and produced tau 1.03 for
  every block. The numbers were thrown away rather than explained away, and the gate that would
  have caught it did not exist yet.
- also: the A1/A0 ratio was being quoted as 1.409 from the two seeds that agree; s0 is 1.498 and
  the 64-prompt run 1.364, so the docs now carry the range 1.32-1.50.

## 2026-11-18 evening (UTC) — the surface, the composition, and the audit

commits: 72925a0, 1bfa599, 24ca5fb, 7d5da11

- what: two sweeps (nine drafter widths x every verify window, math500 and mtbench, 15594 and 21735
  rounds), a composition script that multiplies acceptance by the engine's round cost with a
  bootstrap CI, four figures, 13 tests, and an independent numeric audit of every claim in the four
  docs.
- worked: acceptance is a property of the verify window, not the drafter's width. At a fixed nine
  columns the nine blocks span under 3% on math500 (4.284 to 4.409, non-monotone) and 5.2% on
  mtbench, while raising the window from 9 to 16 columns at b16 is +19.7%. Composed over the
  shipped block-16 arm: 1.345 math500, 1.344 mtbench, CI [1.291, 1.406], acceptance factor 0.80 and
  cost factor 1.674.
- partial: the composition is not end-to-end. The driver indexes the commit chain with one
  block_size stride, allocates every per-round buffer at bs*block_size, and captures the draft path
  in a CUDA graph, so draft 16 / verify 9 has no expressible shape (RESULTS F18, with file:line).
  The model is calibrated against the engine: 0.7% error on default kernels, 14% under graphs, so
  the defended interval is 1.18x to 1.41x.
- failed and why: the first composition priced the wide arm by scaling its 16-column verify down to
  9 with a proportional model, inventing a 39% saving and reporting a cost factor of 1.596 that
  carried the throughput bar on its own. Measured flatness at batch 1 is 0.8%, so the model was
  replaced by the flat one and the direction of the cost factor corrected (control over treatment).
- also: the audit found 25 defects, including a control-arm substitution that would have flipped the
  tau bar (it was a unit confusion between verify columns and draft width, but vlc.py defaulted to
  the wrong arm and now does not), mode labels swapped on the 0.998/0.990 pair, a cross-k ratio
  quoted as equal-k, and H7 printed as NA where decide.py prints PASS. results_s, results_p64 and
  the n=8 acceptance pass are now in the repo, so the 1.32-1.50 seed spread is sourced.

## 2026-11-26T08:05Z — Brev A100 re-provision for the next round (rev dad4e2e, no experiment run)

- tasked: stand up an A100 80GB box with this repo, toolchain and weights, ready for an experiment
  the user has not named yet. No measurement is claimed by this entry.
- worked: `brev create dflash-a100 --type a100-80gb.1x` (crusoe, stoppable, $1.98/hr, 128 GB disk);
  repo shipped as a git-tracked tarball (1.8 MB, 159 entries) + `$HOME/SOURCE_REV`
  (`rev=dad4e2e`, tarball sha256 `20f9a041…`); `scripts/box_bootstrap.sh` reached `MARK-DONE rc=0`;
  weights pulled (`Qwen/Qwen3-8B` 16.4 GB + `z-lab/Qwen3-8B-DFlash-b16`, 18 GB total under
  `/ephemeral/cache`, `~/.cache` is a symlink to it); 120 repo tests pass on the box.
- worked: E0 probe in its shipped form — `E0-Q1: YES` (drafter emits, 140.05 tok/s, tau 16.0 via the
  transformers reference path), `E0-Q2: NO`, `E0-Q3: NOT MEASURABLE`, `E0-DONE rc=0`, matching the
  RUNBOOK's expected verdicts; `logs/e0.json` written on the box (187 KB).
- worked: one real sglang cell, `A0 math500 c=1` on 4 prompts: `tau=4.68 tok/s=233.5 match=0.750`
  (`results_smoke/`, a plumbing gate only — 4 prompts is not a measurement).
- failed and why: the image ships driver 565.57.01, and sglang 0.5.23's prebuilt `sgl_kernel 0.4.10`
  links `libnvrtc.so.13`, so every `sglang.srt` import died. Fixed by moving the box to driver
  580.196.11 + CUDA 13.0 + torch 2.14.1+cu130, which is the branch docs/RESULTS.md was measured on
  (that header says 580.178.04; this box runs 580.196.11, same 580 branch, not the identical build).
- failed and why: the driver upgrade needed three apt passes — `libnvidia-extra-565` owns
  `gbm/nvidia-drm_gbm.so`, which `libnvidia-gl-580` also ships, so the unpack aborted and purging
  565's dkms left the box with no kernel module and `Failed to initialize NVML`. `dpkg --purge
  --force-all` on the five leftover 565 packages, then `apt-get install -f`, then a reboot, resolved
  it; `dkms status` shows `nvidia/580.196.11` installed and `nvidia-smi` reports 580.196.11.
- failed and why: `torchcodec 0.17.0` (pulled by `sglang[all]`) is built against the cu13 torch ABI, so
  after re-pinning torch to cu126 it raised `Could not load this library: libtorchcodec_image.so` from
  `import sglang`. Uninstalled; nothing in this repo's path uses it.
- failed and why: the first smoke cell died with `FileNotFoundError: 'ninja'` from flashinfer's runtime
  JIT — `ninja` lives in `$HOME/.venv312/bin`, which the generated env file did not put on PATH.
  `scripts/box_bootstrap.sh` now prepends `$VENV/bin` to PATH in `dflash_env.sh` (uncommitted change
  in this working tree).
- also: ncu smoke-profiled a bf16 matmul with `/opt/nvidia/nsight-compute/2025.3.1/ncu` under `sudo -n
  env HOME=$HOME` (659 KB report, attach works); it profiled `distribution_elementwise_grid…` because
  the probe's `randn` fills count as launches — real profiles need `--kernel-name regex:<name>`.

## 2026-11-26T09:55Z — drafter compression × verify window, Phases 0 and 1a (G0 PASS, H9 PASS)

- tasked: does compressing the DFlash drafter (pruning/quantization) with the verify-length knob make
  inference faster or slower on the A100, and is the drafter's speedup worth the acceptance it loses?
- worked (G0, the payoff bound): `experiments/standalone/drafter_cost.py` times the drafter at the serving
  round's shapes (cache 128, anchor 1, block 16, batch 1..32): **5.409 / 5.465 / 8.396 ms** at batch 1/8/32,
  cv <= 1.9%, repeat drift 1.82%. Divided by the engine's own rounds
  (`results/A0_math500_c{1,8,32}_s0.json:ms_per_round_p50` = 15.41 / 19.41 / 50.74) the drafter is
  **35.1% / 28.1% / 16.5%** of a round, ceilings 1.54x / 1.39x / 1.20x
  (`experiments/standalone/drafter_share.json`). Gate G0 (share >= 0.10) passes at every concurrency.
- worked (H9): 4-bit and 8-bit weight-only QDQ on all 35 drafter Linear layers leaves acceptance
  unchanged: tau_k9 4.867 bf16, 4.900 int8 (ratio 1.007, 95% CI [-0.030, +0.106]), 4.832 int4 (ratio
  0.993, CI [-0.200, +0.124]) over 32 frozen prompts, paired per prompt. Proposals do change (26.6% of
  rounds differ at int4), the aggregate does not. RESULTS F19, register H9a/H9b PASS, H9c REFUTED.
- failed and why (instrument, three attempts): in-engine drafter timing never recorded a call. Patching
  `DFlashDraftModel.forward` misses because sglang's loader builds the draft model as a different module
  object; patching `torch.nn.Module._call_impl` misses because the draft path calls `forward` directly;
  patching `build_draft_tp_worker` (definition plus a rebind of every live copy) never wrapped because the
  scheduler subprocess is killed without running `atexit` and its dump never landed. Deleted after the
  third failure; the share is therefore *attributed* from the standalone run, which
  `drafter_share.json` states in its own `limitation` field.
- failed and why (kernels, so the speed half is still unmeasured): torchao 0.18's int4 needs
  `mslk >= 1.0.0` and the PyPI `mslk` is a 0.0.0 stub; its `Int8WeightOnlyConfig` leaves the weight in
  bf16 and runs 4.6x SLOWER than bf16 on a 4096x4096 GEMM at batch 16 (0.115 vs 0.025 ms), so it is not an
  int8 GEMM and may not be quoted as one.
- failed and why (harness bug the gate caught): the first `qdq_gate.py` redrew random inputs per arm and
  reported a 0.89 output change for BOTH precisions, which reads as "quantization destroys the drafter".
  Fixed by generating the inputs once (`make_inputs`, seeded generator); the real figures are 2.45% (int8)
  and 25.6% (int4).
- also: `--drafter-qdq/--qdq-group` added to `run_accept.py`; `experiments/standalone/qdq_gate.py` is the
  no-op detector; all three accept artifacts are in the repo with their `drafter_qdq` config block.

## 2026-11-26T10:20Z — depth pruning of the drafter (H10 REFUTED)

- worked: `run_accept.py --drafter-drop-layer {2,4}` plus `drafter_cost.py --drop-layer 4`. Deleting one of
  five layers is a 20.5% cheaper drafter (5.409 -> 4.299 ms, 2000 -> 1632 MiB) and costs 34-42% of tau:
  tau_k9 3.202 (last layer, ratio 0.658, 30/32 prompts worse) and 4.075 (middle, 0.837, 26/32), against a
  0.928 break-even. Net throughput 0.709/0.902 at c=1 and 0.680/0.865 at c=32, i.e. pruning is slower
  everywhere. RESULTS F20, register H10a/b/c REFUTED, `prune_net_effect.json` carries the derivation.
- failed and why: the `--drop-layer 0` arm ran (rc=0) but produced no artifact and no TAU line; the driver
  script piped the run through `grep -E`, so the failure text was discarded and `$?` captured grep instead
  of python. Not measured, not invented. Lesson: never filter a run's output in the driver before its exit
  status is captured, and never let a pipeline's status stand in for the program's.
- also: `qdq_gate.py --drop-layer N` refuses a prune that produces non-finite or mis-shaped output before
  tau is trusted (drop 4 perturbs the drafter output 30.3%, forward stays finite and correctly shaped).

## 2026-11-26T10:35Z — drop-layer-0 arm re-run with unfiltered logging (cause found)

- worked: reran the arm that failed silently above, keeping the program's own exit status and the raw log.
  `PY-RC=1`, and the failure is mechanical, not noisy: after deleting layer 0 the drafter's DynamicCache
  desynchronises and `apply_rotary_pos_emb` gets `tensor a (17) vs b (135)` at dim 2, because the cache
  keys layers by their `layer_idx` and the remaining layers are numbered 1..4 while the cache expects a
  contiguous 0-based run. Deleting the tail or a middle layer keeps indices contiguous from 0 and works.
- consequence: depth pruning of this drafter is only mechanically valid from the tail (or with every
  remaining layer re-indexed and its cache rebuilt). H10 was measured on the two admissible positions
  (middle, tail) and is REFUTED there; layer 0 is not a third measurement, it is an inadmissible arm.

## 2026-11-26T10:45Z — Phase 2 attempt: int4 drafter GEMM (blocked by the kernel stack), H8-H12 decided

- failed and why, four routes, all measured: (1) torchao 0.18 `Int4WeightOnlyConfig` raises
  `Requires mslk >= 1.0.0` and PyPI `mslk` is a 0.0.0 stub with no module; (2) `Int8WeightOnlyConfig` keeps
  weights in bf16 and is 4.6x slower; (3) `torch._weight_int4pack_mm` via `_replace_linear_int4` is 0.82x at
  batch 1 and 0.38x at batch 32 (bf16 activations), and its `copy_weights=False` default silently left the
  weight uninitialised so the first numerics read `rel_err` 1.0; (4) the canonical `Int4WeightOnlyQuantizer`
  gives correct numerics (`rel_err` 0.10) and is still slower: 0.89/0.84/0.59/0.38/0.27x at batch
  1/8/16/32/48, with fp16 activations rejected by the op. Artifact
  `experiments/standalone/int4_kernel_probe.json`.
- consequence: H10 and H11 are N/A rather than measured or failed; the 1.33x/1.25x/1.13x figure stays a
  projection and is labelled as one. A hand-written INT4 GEMM for this shape class is the only route.
- worked: `scripts/decide.py --drafter-compression` decides H8-H12 from the standalone artifacts and prints
  `QUANTIZATION FREE, PRUNING REFUTED, H10, H11 N/A on this kernel stack`; two tests added
  (`test_drafter_verdict_reads_the_committed_artifacts`, `..._incomplete_without_an_artifact`), 122 pass.
- also: `qdq_gate.py` gained `--bits`/`--drop-layer`; `int4_kernel_gate.py` and `int4_dtype_probe.py` are the
  failing probes, kept because they are the evidence for the blocker.

## 2026-11-26T10:55Z — results consolidated for the report, box artifacts transferred, instance torn down

- worked: `docs/RESULTS.md` F22 consolidates the drafter-compression experiment (method, gates, the
  bf16/int8/int4/drop-2/drop-4 table, round-gain arithmetic with break-even 0.928/0.946/0.968, and the two
  caveats that travel with it). `docs/EXPLAINER-DFLASH-VLC.md` gained §5 "A second lever we tested:
  compressing the drafter", §7 Sources rows, and a second report line; its header now says the single
  projection is labelled PROJ rather than claiming no number is projected.
- worked: transferred everything the box produced that the host lacked, by `brev copy` of two tarballs:
  `logs/{e0.json,e0.log,drafter_trace*}.json`, `logs/{drop0_full,drop0_markers,tau_prune_markers}.log`,
  `results_smoke/`, `results_trace{,2,3,4,5,6}/`, and the box-side probe scripts into `logs/box/`.
  md5 verified on six spot-checked files (all match). Box-side tarballs: `session_artifacts.tar.gz`
  (93,100 B), `homelogs.tar.gz` (1,695 B), `repocopy.tar.gz`.
- note: `docs/EXPLAINER-DFLASH-VLC.pdf` (Nov 22) is now stale relative to the updated markdown and cannot be
  rebuilt on this host (no pandoc, no weasyprint). Left in place, not deleted.
- torn down: A100 instance `dflash-a100` deleted after the transfer; all weights lived under `/ephemeral`.

## 2026-12-03T18:16Z — the pruning experiment written up as `docs/PRUNING.md`, numbers recomputed from raw rows

- worked: `docs/PRUNING.md` is the long-form account of H10/H12: the question (acceptance, not answer
  accuracy), the drafter and the admissible prune positions, the gate order and the reference gate, the bars,
  the acceptance tables, the per-position survival curve, the block-8 replicate, the cost table with
  break-even per concurrency, drafter time per accepted token, what a retrained 4-layer drafter would have to
  recover, and the threats to validity with the driver bug that hid the `drop 0` failure.
- worked: `scripts/prune_report.py` generates every measurement table from the artifacts;
  `--check` re-derives `accept_prune_summary.json` and `prune_net_effect.json` from the raw per-round rows.
  tau9/diff/ratio/wins/losses agree exactly; the net-effect ratios agree to 3 decimals (the committed file's
  derivation differs in the 6th digit). The doc's tables are byte-identical to the script's output.
- found (estimator, worth knowing before quoting): the headline tau is a per-prompt mean, 4.867 at k=9;
  pooling over rounds gives 4.203 because failing prompts produce more rounds. The `TAU b16:k9=` lines in
  `logs/tau_prune_markers.log` are the pooled ones (2.97 / 3.69), so they look different from the reported
  3.20 / 4.08 while being the same rows. Also: the harness's per-prompt tau at block 16 (5.891) lands within
  4.5% of the engine's own tau (5.639 at c=1), which is the cross-instrument agreement the harness asks for.
- worked: `experiments/standalone/prune_perturb.json` is new: the depth-prune perturbation re-measured on the
  host GPU (0.315 for drop 4, 0.185 for drop 2, finite, shaped, not identical) because the A100 reading of
  0.303 in RESULTS F22 has no retained log. `qdq_gate.py` deepcopies the 2 GB drafter and OOMs below ~4.5 GB
  VRAM, so the probe reloads the model per arm instead, same inputs and metric.
- note: `accept_prune_summary.json` carries no CI-method field. A percentile bootstrap of the paired
  differences reproduces its intervals to within 0.01 at 4,000 resamples; a t interval gives
  [-2.166, -1.163] and [-1.135, -0.449]. Recorded in the doc's threats section rather than rewriting a
  committed artifact.
- note: `docs/RESULTS.md` F20 now points at `docs/PRUNING.md`; the verdict line is unchanged
  (`QUANTIZATION FREE, PRUNING REFUTED, H10, H11 N/A on this kernel stack`).
