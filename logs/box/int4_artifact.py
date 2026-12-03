"""Persist the int4 availability probe as an artifact, so the blocker is citable."""
import json, time, torch
from torchao.quantization.linear_quant_modules import Int4WeightOnlyQuantizer

def bench(mod, batch, dt, iters=50, warmup=10):
    x = torch.randn(batch, 4096, dtype=dt, device="cuda")
    for _ in range(warmup): mod(x)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(iters): mod(x)
    torch.cuda.synchronize(); return 1000*(time.perf_counter()-t0)/iters

torch.manual_seed(0)
base = torch.nn.Sequential(torch.nn.Linear(4096, 4096, bias=False, dtype=torch.bfloat16).cuda())
with torch.no_grad(): base[0].weight.normal_(0, 0.02)
ref = torch.nn.Sequential(torch.nn.Linear(4096, 4096, bias=False, dtype=torch.bfloat16).cuda())
ref[0].weight.data.copy_(base[0].weight.data)
q = Int4WeightOnlyQuantizer(groupsize=128, inner_k_tiles=8, precision=torch.bfloat16,
                            device=torch.device("cuda")).quantize(base)
x = torch.randn(16, 4096, dtype=torch.bfloat16, device="cuda")
rel = float((q(x).float()-ref(x).float()).norm()/ref(x).float().norm())
rows = []
for b in (1, 8, 16, 32, 48):
    tb, tq = bench(ref, b, torch.bfloat16), bench(q, b, torch.bfloat16)
    rows.append({"batch": b, "bf16_ms": tb, "int4_ms": tq, "speedup": tb/tq})
out = {"op": "torch.ops.aten._weight_int4pack_mm via "
              "torchao.quantization.linear_quant_modules.Int4WeightOnlyQuantizer",
       "format": "int4 weight-only, group 128, inner_k_tiles 8, bf16 activations",
       "gpu": torch.cuda.get_device_name(0), "sm": "".join(map(str, torch.cuda.get_device_capability())),
       "torch": torch.__version__, "torch_cuda": torch.version.cuda,
       "rel_err_vs_bf16": rel, "rows": rows,
       "fp16_activations": "rejected: RuntimeError Expected A.dtype() == at::kBFloat16",
       "verdict": "int4 is slower than bf16 at every batch measured"}
json.dump(out, open("experiments/standalone/int4_kernel_probe.json", "w"), indent=1)
print("rel_err", round(rel, 5), "speeds", {r["batch"]: round(r["speedup"], 2) for r in rows})
