import torch
from transformers import AutoModel
d = AutoModel.from_pretrained("z-lab/Qwen3-8B-DFlash-b16", trust_remote_code=True,
                              dtype=torch.bfloat16).cuda().eval()
print("children:", [(n, type(m).__name__) for n, m in d.named_children()])
for name in ("layers", "model", "h"):
    obj = getattr(d, name, None)
    if obj is not None:
        print(f"{name}: {type(obj).__name__}", end=" ")
        try:
            print("len", len(obj), [type(x).__name__ for x in obj][:6])
        except TypeError:
            print("no len")
cfg = d.config
for attr in ("num_hidden_layers", "num_target_layers", "layer_types", "block_size"):
    print(attr, "=", getattr(cfg, attr, getattr(d, attr, "MISSING")))
print("target_layer_ids", d.target_layer_ids)
print("candidate_selector", type(getattr(d, "candidate_selector", None)).__name__,
      "lilicorr", type(getattr(d, "lilicorr", None)).__name__)
