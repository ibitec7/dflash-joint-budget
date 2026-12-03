"""Cost of one DFlash drafter round, standalone: how much of a round is the drafter?

The question this answers is a bound, not a speedup. If the drafter is a share `s` of a round, no
drafter-side compression can buy more than `1/(1-s)`, whatever the kernel does.

The call costed here is the one the serving loop makes (see `experiments/standalone/run_accept.py`
and the checkpoint's own `spec_generate`):

    draft(target_hidden=th, noise_embedding=embed(block), position_ids=pos,
          past_key_values=cache, use_cache=True, is_causal=False)

with the invariant that took a failed run to find: **`len(position_ids) == len(target_hidden) +
len(block)`** — the rotary embedding is built for the new tokens only, while the cached keys are
appended afterwards. A round in steady state therefore looks like: a cache of `ctx` keys, one
committed token's target hidden (the anchor), and a block-16 noise embedding.

Inputs are synthetic bf16 tensors at those shapes. The forward is dense, so latency is
shape-determined; to prove the harness is not timing a shortcut it asserts the drafting output
shape and finiteness, and it re-runs the whole sweep to report drift.

Run on the box, from the repo root, after `source ~/dflash_env.sh`:

    $PY experiments/standalone/drafter_cost.py --batch 1,4,8,16,32 --ctx 128 --iters 100 \
        --out experiments/standalone/drafter_cost.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch
from transformers import AutoModel, DynamicCache

DRAFT_ID = "z-lab/Qwen3-8B-DFlash-b16"


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    if not s:
        return float("nan")
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def time_batch(draft, batch: int, ctx: int, blk: int, th_dim: int, h_dim: int,
               iters: int, warmup: int) -> dict:
    dev = "cuda"
    cache = DynamicCache()

    # Prefill the cache to `ctx` keys with the same invariant the timed call uses.
    pre_th = torch.randn(batch, ctx - blk, th_dim, dtype=torch.bfloat16, device=dev)
    pre_noise = torch.randn(batch, blk, h_dim, dtype=torch.bfloat16, device=dev)
    pre_pos = torch.arange(ctx, device=dev).unsqueeze(0).expand(batch, -1).contiguous()
    with torch.no_grad():
        draft(target_hidden=pre_th, noise_embedding=pre_noise, position_ids=pre_pos,
              past_key_values=cache, use_cache=True, is_causal=False)
    cached = int(cache.get_seq_length())
    if cached != ctx:
        raise SystemExit(f"CACHE_LEN_MISMATCH batch={batch}: prefill wrote {cached}, expected {ctx}")

    # Steady-state round: one anchor token of target hidden + a block of noise embeddings.
    anchor_th = torch.randn(batch, 1, th_dim, dtype=torch.bfloat16, device=dev)
    blk_noise = torch.randn(batch, blk, h_dim, dtype=torch.bfloat16, device=dev)
    span = 1 + blk
    blk_pos = torch.arange(ctx, ctx + span, device=dev).unsqueeze(0).expand(batch, -1).contiguous()

    def one() -> torch.Tensor:
        out = draft(target_hidden=anchor_th, noise_embedding=blk_noise, position_ids=blk_pos,
                    past_key_values=cache, use_cache=True, is_causal=False)
        cache.crop(ctx)
        return out

    for _ in range(warmup):
        with torch.no_grad():
            one()
    torch.cuda.synchronize()

    times: list[float] = []
    out = None
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        with torch.no_grad():
            out = one()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))

    shape = tuple(out.shape) if out is not None else None
    # The drafter returns hidden states for the block positions only (q_len = len(noise_embedding)),
    # not for the anchor: the anchor's logits come from the target's lm_head.
    if shape != (batch, blk, h_dim):
        raise SystemExit(f"OUTPUT_SHAPE_MISMATCH batch={batch}: got {shape}, expected "
                         f"{(batch, blk, h_dim)}")
    if not bool(torch.isfinite(out).all()):
        raise SystemExit(f"NONFINITE_OUTPUT batch={batch}: the module did not run its real path")

    return {
        "batch": batch, "ctx": ctx, "block": blk, "iters": iters,
        "ms_p50": statistics.median(times),
        "ms_p95": pct(times, 0.95),
        "ms_mean": statistics.fmean(times),
        "ms_std": statistics.pstdev(times),
        "out_shape": list(shape),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drafter", default=DRAFT_ID)
    ap.add_argument("--batch", default="1,4,8,16,32")
    ap.add_argument("--ctx", type=int, default=128, help="KV cache context length per sequence")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--drop-layer", type=int, default=None,
                    help="delete this index from the drafter's layer list before timing (depth prune)")
    ap.add_argument("--out", default="experiments/standalone/drafter_cost.json")
    a = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device")
    torch.cuda.init()
    device_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)

    draft = AutoModel.from_pretrained(a.drafter, trust_remote_code=True,
                                      dtype=torch.bfloat16).cuda().eval()
    if a.drop_layer is not None:
        before = len(draft.layers)
        del draft.layers[a.drop_layer]
        print(f"PRUNE dropped_index={a.drop_layer} layers {before}->{len(draft.layers)}", flush=True)
    blk = int(draft.block_size)
    th_dim = int(draft.config.hidden_size) * len(list(draft.target_layer_ids))
    h_dim = int(draft.config.hidden_size)
    params = sum(p.numel() for p in draft.parameters())
    weight_bytes = sum(p.numel() * p.element_size() for p in draft.parameters())
    print(f"CONFIG block={blk} hidden={h_dim} target_hidden_dim={th_dim} "
          f"target_layers={list(draft.target_layer_ids)} params={params / 1e9:.3f}B "
          f"weights={weight_bytes / 2**20:.0f}MiB", flush=True)

    batches = [int(b) for b in a.batch.split(",")]
    rows = [time_batch(draft, b, a.ctx, blk, th_dim, h_dim, a.iters, a.warmup) for b in batches]
    for r in rows:
        print(f"  batch={r['batch']:>2} ms_p50={r['ms_p50']:.3f} ms_p95={r['ms_p95']:.3f} "
              f"cv={r['ms_std'] / r['ms_mean'] * 100:.1f}%", flush=True)

    repeat = [time_batch(draft, b, a.ctx, blk, th_dim, h_dim, a.iters, a.warmup) for b in batches]
    drift = {str(f["batch"]): s["ms_p50"] / f["ms_p50"] - 1.0 for f, s in zip(rows, repeat)}
    worst = max(abs(v) for v in drift.values())
    print(f"REPEAT_DRIFT worst={worst * 100:.2f}% by_batch="
          + " ".join(f"{k}:{v * 100:+.2f}%" for k, v in drift.items()), flush=True)
    if worst > 0.05:
        raise SystemExit(f"UNSTABLE_TIMING: identical rerun drifted {worst * 100:.1f}%, box not quiet")

    payload = {
        "drafter": a.drafter, "dtype": "bfloat16", "gpu": device_name,
        "sm": f"{props.major}{props.minor}", "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "block": blk, "hidden": h_dim,
        "target_hidden_dim": th_dim, "target_layers": list(draft.target_layer_ids),
        "params": params, "weight_bytes": weight_bytes, "rows": rows,
        "dropped_layer": a.drop_layer,
        "repeat_drift_p50": drift, "repeat_worst_abs_drift": worst,
        "inputs": "synthetic bf16 at the serving-round shapes (cache=ctx, anchor=1, block=blk, "
                  "pos=anchor+block); forward is dense so latency is shape-determined; lm_head "
                  "excluded (a target weight)",
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        json.dump(payload, fh, indent=1)
    print(f"WROTE {out} rows={len(rows)}")


if __name__ == "__main__":
    main()
