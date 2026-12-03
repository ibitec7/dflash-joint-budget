"""Does a real int4 weight-only GEMM exist here, and what does it buy?

`torchao` 0.18's new int4 workflow is unavailable on this box (it requires `mslk`, whose PyPI package is a
0.0.0 stub), but the legacy tinygemm path in `torchao.quantization.linear_quant_modules` calls
`torch.ops.aten._weight_int4pack_mm` directly and needs nothing else. This checks it end to end on a GEMM
shaped like the drafter's: numerics against bf16, then latency at the batch sizes a serving round uses.

Threshold for proceeding to the drafter: int4 must be faster than bf16 at batch 16 AND batch 32 (the
concurrencies the grid actually runs) and its relative error must be the ~1% a 4-bit group-128 format
gives. A slower int4 is not a candidate and must not be reported as one.
"""

import time

import torch

from torchao.quantization.linear_quant_modules import replace_linear_int4

SHAPE = (4096, 4096)   # drafter attention/MLP GEMM shape class


def bench(mod, batch: int, iters: int = 50, warmup: int = 10) -> float:
    x = torch.randn(batch, SHAPE[1], dtype=torch.bfloat16, device="cuda")
    for _ in range(warmup):
        mod(x)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        mod(x)
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - start) / iters


def main() -> None:
    torch.manual_seed(0)
    g, ikt = 128, 8

    holder = torch.nn.Sequential(torch.nn.Linear(SHAPE[1], SHAPE[0], bias=False,
                                                 dtype=torch.bfloat16)).cuda()
    ref = torch.nn.Sequential(torch.nn.Linear(SHAPE[1], SHAPE[0], bias=False,
                                              dtype=torch.bfloat16)).cuda()
    ref[0].weight.data.copy_(holder[0].weight.data)

    # positional: the public wrapper is (module, groupsize, inner_k_tiles, padding_allowed)
    replace_linear_int4(holder, g, ikt, True)
    q = holder[0]
    print(f"replaced with {type(q).__name__}; weight {tuple(q.weight.shape)} {q.weight.dtype}; "
          f"group={g} inner_k_tiles={ikt}")

    x = torch.randn(16, SHAPE[1], dtype=torch.bfloat16, device="cuda")
    y_ref = ref(x)
    y_q = holder(x)
    rel = float((y_q.float() - y_ref.float()).norm() / y_ref.float().norm())
    print(f"rel_err vs bf16 = {rel:.5f}  finite={bool(torch.isfinite(y_q).all())}")

    print(f"{'batch':>6} {'bf16_ms':>9} {'int4_ms':>9} {'speedup':>8}")
    speedups = {}
    for batch in (1, 8, 16, 32, 48):
        t_bf16 = bench(ref, batch)
        t_int4 = bench(holder, batch)
        speedups[batch] = t_bf16 / t_int4
        print(f"{batch:>6} {t_bf16:>9.4f} {t_int4:>9.4f} {speedups[batch]:>8.2f}x")

    ok = rel < 0.05 and all(speedups[b] > 1.0 for b in (16, 32))
    print(f"GATE int4_viable={ok} (needs rel_err<0.05 and speedup>1 at batch 16 and 32)")
    if not ok:
        raise SystemExit("INT4_NOT_VIABLE: slower than bf16 at serving batch, or numerically wrong")


if __name__ == "__main__":
    main()
