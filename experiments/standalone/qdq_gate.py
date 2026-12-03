"""Gate: prove the QDQ injection actually perturbs the drafter's output.

A quantizer that silently does nothing would report "no acceptance loss" while measuring nothing, which
is the exact failure mode this gate exists to catch. Expected: int4 perturbs more than int8, both are
finite, and neither is identity.
"""

import sys
from pathlib import Path

import torch
from transformers import AutoModel, DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_accept import DRAFT_ID, qdq_weights  # noqa: E402


def make_inputs(batch, ctx, blk, th_dim, h_dim) -> dict:
    """One fixed input set, reused for every arm: re-drawing inputs between arms measures the inputs."""
    g = torch.Generator(device="cuda").manual_seed(1234)
    kw = dict(dtype=torch.bfloat16, device="cuda", generator=g)
    return {
        "pre_th": torch.randn(batch, ctx - blk, th_dim, **kw),
        "pre_noise": torch.randn(batch, blk, h_dim, **kw),
        "anchor": torch.randn(batch, 1, th_dim, **kw),
        "noise": torch.randn(batch, blk, h_dim, **kw),
        "ctx": ctx, "blk": blk, "batch": batch,
    }


def one_forward(draft, inp) -> torch.Tensor:
    blk, ctx, batch = inp["blk"], inp["ctx"], inp["batch"]
    cache = DynamicCache()
    pos = torch.arange(ctx, device="cuda").unsqueeze(0).expand(batch, -1).contiguous()
    with torch.no_grad():
        draft(target_hidden=inp["pre_th"], noise_embedding=inp["pre_noise"], position_ids=pos,
              past_key_values=cache, use_cache=True, is_causal=False)
    pos = torch.arange(ctx, ctx + 1 + blk, device="cuda").unsqueeze(0).expand(batch, -1).contiguous()
    with torch.no_grad():
        out = draft(target_hidden=inp["anchor"], noise_embedding=inp["noise"], position_ids=pos,
                    past_key_values=cache, use_cache=True, is_causal=False)
    return out.clone()


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--drop-layer", type=int, default=None,
                    help="also prove a depth prune changes the output (0..4)")
    ap.add_argument("--bits", default="8,4", help="precisions to probe")
    args = ap.parse_args()

    draft = AutoModel.from_pretrained(DRAFT_ID, trust_remote_code=True,
                                      dtype=torch.bfloat16).cuda().eval()
    blk = int(draft.block_size)
    th_dim = int(draft.config.hidden_size) * len(list(draft.target_layer_ids))
    h_dim = int(draft.config.hidden_size)
    inp = make_inputs(8, 128, blk, th_dim, h_dim)
    base = one_forward(draft, inp)

    import copy

    results = []
    for bits in [int(b) for b in args.bits.split(",") if b]:
        d = copy.deepcopy(draft)
        info = qdq_weights(d, bits, 128)
        out = one_forward(d, inp)
        rel = float((out - base).norm() / base.norm())
        identical = bool(torch.equal(out, base))
        results.append({"bits": bits, "rel_change": rel, "identical": identical, **info})
        print(f"QDQ{bits}: linears={info['linears']} grouped={info['grouped_linears']} "
              f"rel_change={rel:.5f} identical={identical}", flush=True)
        del d

    ok = all((not r["identical"]) and r["rel_change"] > 0 for r in results)
    print(f"GATE identical_free={ok}")
    if not ok:
        raise SystemExit("QDQ_NO_OP: the injection did not change the drafter's output")
    if len(results) == 2:
        ordered = results[0]["rel_change"] < results[1]["rel_change"]
        print(f"GATE int4_perturbs_more_than_int8={ordered}")
        if not ordered:
            raise SystemExit("QDQ_ORDERING: int4 should perturb more than int8")

    if args.drop_layer is not None:
        import copy

        d = copy.deepcopy(draft)
        before = len(d.layers)
        del d.layers[args.drop_layer]
        out = one_forward(d, inp)
        rel = float((out - base).norm() / base.norm())
        finite = bool(torch.isfinite(out).all())
        shape_ok = tuple(out.shape) == tuple(base.shape)
        print(f"DROP layer {args.drop_layer}/{before} -> {len(d.layers)} layers "
              f"rel_change={rel:.5f} finite={finite} shape_ok={shape_ok}", flush=True)
        if finite is False or shape_ok is False:
            raise SystemExit("DROP_BROKEN: pruned drafter did not produce a sane forward")
        if rel == 0.0:
            raise SystemExit("DROP_NO_OP: deleting a layer changed nothing")


if __name__ == "__main__":
    main()
