import time, torch
from torchao.quantization.linear_quant_modules import Int4WeightOnlyQuantizer

def bench(mod, batch, dt, iters=50, warmup=10):
    x = torch.randn(batch, 4096, dtype=dt, device="cuda")
    for _ in range(warmup): mod(x)
    torch.cuda.synchronize(); t0=time.perf_counter()
    for _ in range(iters): mod(x)
    torch.cuda.synchronize(); return 1000*(time.perf_counter()-t0)/iters

torch.manual_seed(0)
for prec in (torch.bfloat16, torch.float16):
    base = torch.nn.Sequential(torch.nn.Linear(4096, 4096, bias=False, dtype=prec).cuda())
    with torch.no_grad(): base[0].weight.normal_(0, 0.02)
    ref = torch.nn.Sequential(torch.nn.Linear(4096, 4096, bias=False, dtype=prec).cuda())
    ref[0].weight.data.copy_(base[0].weight.data)
    try:
        q = Int4WeightOnlyQuantizer(groupsize=128, inner_k_tiles=8, precision=prec, device=torch.device("cuda")).quantize(base)
    except Exception as e:
        print(f"{prec} quantize FAIL {type(e).__name__}: {str(e)[:120]}"); continue
    x = torch.randn(16, 4096, dtype=prec, device="cuda")
    try:
        yq, yr = q(x), ref(x)
    except Exception as e:
        print(f"{prec} forward FAIL {type(e).__name__}: {str(e)[:140]}"); continue
    rel = float((yq.float()-yr.float()).norm()/yr.float().norm())
    line = f"{str(prec).split('.')[-1]}: rel_err={rel:.5f}"
    for b in (1,8,16,32):
        tb, tq = bench(ref,b,prec), bench(q,b,prec)
        line += f" | b{b} {tb:.4f}/{tq:.4f}={tb/tq:.2f}x"
    print(line, flush=True)
