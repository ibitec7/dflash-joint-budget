"""Which activation precision gives a fast int4 weight-only GEMM on sm80?

First attempt (`int4_kernel_gate.py`) used bf16 activations and got 0.40-0.92x, i.e. slower than bf16, and
rel_err 1.0 because the replacement left the weight uninitialised (`_replace_linear_int4` defaults
`copy_weights=False`). tinygemm's int4 path is fp16-oriented on Ampere, so this probe:

  1. copies the weights (`copy_weights=True`) so numerics are meaningful,
  2. compares each int4 arm against a bf16 AND an fp16 bf16-precision control, so the kernel's effect is
     separated from the dtype's,
  3. reports the layout of the packed weight so the shape rules are visible.

Proceed only if an int4 arm beats its own dtype control at batch 16 and 32.
"""

import time

import torch

from torchao.quantization.linear_quant_modules import _replace_linear_int4

N = K = 4096


def build(dtype: torch.dtype) -> torch.nn.Linear:
    lin = torch.nn.Linear(K, N, bias=False, dtype=dtype).cuda()
    with torch.no_grad():
        lin.weight.normal_(0.0, 0.02)
    return lin


def bench(mod, batch: int, dtype: torch.dtype, iters: int = 50, warmup: int = 10) -> float:
    x = torch.randn(batch, K, dtype=dtype, device="cuda")
    for _ in range(warmup):
        mod(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        mod(x)
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / iters


def main() -> None:
    torch.manual_seed(0)
    g, ikt = 128, 8
    refs = {d: build(d) for d in (torch.bfloat16, torch.float16)}
    x_probe = torch.randn(16, K, dtype=torch.float16, device="cuda")

    arms = {}
    for prec in (torch.bfloat16, torch.float16):
        holder = torch.nn.Sequential(build(prec))
        _replace_linear_int4(holder, g, ikt, True, None, precision=prec,
                             scales_precision=prec, copy_weights=True)
        arms[prec] = holder
        qw = holder[0].weight
        print(f"int4 activations={str(prec).split('.')[-1]}: weight {tuple(qw.shape)} {qw.dtype} "
              f"scales {tuple(holder[0].scales_and_zeros.shape)} "
              f"{holder[0].scales_and_zeros.dtype}")

    print(f"\n{'arm':>22} {'batch':>6} {'ms':>8} {'rel_err':>9}")
    for prec, holder in arms.items():
        x = x_probe.to(prec)
        y_q = holder(x)
        y_ref = refs[prec](x)
        rel = float((y_q.float() - y_ref.float()).norm() / y_ref.float().norm())
        print(f"{'int4/' + str(prec).split('.')[-1]:>22} {'16':>6} {bench(holder, 16, prec):>8.4f} {rel:>9.5f}")

    print(f"\n{'batch':>6} {'bf16_ms':>9} {'fp16_ms':>9} {'int4_bf16':>10} {'int4_fp16':>10} "
          f"{'int4_fp16/fp16':>15}")
    verdict = {}
    for batch in (1, 8, 16, 32, 48):
        t_bf16 = bench(refs[torch.bfloat16], batch, torch.bfloat16)
        t_fp16 = bench(refs[torch.float16], batch, torch.float16)
        t_qb = bench(arms[torch.bfloat16], batch, torch.bfloat16)
        t_qf = bench(arms[torch.float16], batch, torch.float16)
        sp = t_fp16 / t_qf
        verdict[batch] = sp
        print(f"{batch:>6} {t_bf16:>9.4f} {t_fp16:>9.4f} {t_qb:>10.4f} {t_qf:>10.4f} {sp:>15.2f}x")

    ok = all(verdict[b] > 1.0 for b in (16, 32))
    print(f"\nGATE int4_fp16_beats_fp16_at_serving_batch={ok}")
    if not ok:
        raise SystemExit("INT4_SLOW: int4 is not faster than its own dtype control at batch 16/32")


if __name__ == "__main__":
    main()
