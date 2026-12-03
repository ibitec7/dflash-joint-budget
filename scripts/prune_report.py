"""Regenerate the measurement tables in docs/PRUNING.md from the committed artifacts.

Every number in that document's tables is printed here, never typed by hand. `--check` re-derives
the committed summaries (accept_prune_summary.json, prune_net_effect.json) from the raw per-round
rows and fails if they disagree, which is the guard against a summary drifting from its artifact.

Usage:
    uv run python scripts/prune_report.py            # markdown tables
    uv run python scripts/prune_report.py --check    # assert summaries match the raw rows
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "experiments" / "standalone"
RESULTS = ROOT / "results"

ARMS = {  # name -> (acceptance artifact, dropped layer index or None)
    "bf16 (control)": ("accept_qdq0.json", None),
    "drop layer 2 (middle)": ("accept_prune2.json", 2),
    "drop layer 4 (last)": ("accept_prune4.json", 4),
}
BLOCK = 16      # the block width every pruning cell was measured at
K = 9           # the verify window the headline tau is clipped to
T31 = 2.0395    # two-sided 95% t, df=31 (32 paired prompts)


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def per_prompt_tau(art: dict, k: int, block: int = BLOCK) -> dict[int, float]:
    """Mean of min(committed, k) per prompt. Each prompt weighs the same regardless of round count.

    Pooling over rounds instead gives a different number (4.203 vs 4.867 at k=9 for the control):
    prompts whose drafter does worse produce more rounds and would carry more weight. The
    per-prompt estimator is the one the summary commits to, so it is the one reported.
    """
    by: dict[int, list[int]] = {}
    for r in art["rows"]:
        if r["block"] == block:
            by.setdefault(r["prompt"], []).append(min(r["accepted"], k))
    return {p: statistics.fmean(v) for p, v in sorted(by.items())}


def paired(arm: dict[int, float], base: dict[int, float]) -> dict:
    ps = sorted(set(arm) & set(base))
    d = [arm[p] - base[p] for p in ps]
    n = len(d)
    m = statistics.fmean(d)
    se = statistics.stdev(d) / n ** 0.5
    return {"n": n, "mean_arm": statistics.fmean(arm.values()),
            "mean_base": statistics.fmean(base.values()), "diff": m, "se": se,
            "lo": m - T31 * se, "hi": m + T31 * se,
            "wins": sum(1 for v in d if v > 0), "losses": sum(1 for v in d if v < 0),
            "ties": sum(1 for v in d if v == 0)}


def net_rows() -> list[dict]:
    """Round gain from the drafter delta, multiplied by the measured acceptance ratio."""
    base_cost = {r["batch"]: r["ms_p50"] for r in load(ART / "drafter_cost.json")["rows"]}
    pruned_cost = {r["batch"]: r["ms_p50"] for r in load(ART / "drafter_cost_drop4.json")["rows"]}
    taus = {name: per_prompt_tau(load(ART / f), K) for name, (f, _) in ARMS.items()}
    out = []
    for name, (_, _idx) in ARMS.items():
        for c in (1, 8, 32):
            rec = load(RESULTS / f"A0_math500_c{c}_s0.json")
            round_ms = rec["ms_per_round_p50"]
            saved = base_cost[c] - pruned_cost[c] if name != "bf16 (control)" else 0.0
            gain = round_ms / (round_ms - saved)
            ratio = statistics.fmean(taus[name].values()) / statistics.fmean(taus["bf16 (control)"].values())
            out.append({"arm": name, "c": c, "round_ms": round_ms, "drafter_ms": base_cost[c],
                        "pruned_ms": pruned_cost[c], "saved_ms": saved,
                        "share": (pruned_cost[c] if saved else base_cost[c]) / round_ms,
                        "actual_ms": pruned_cost[c] if saved else base_cost[c],
                        "gain": gain, "tau_ratio": ratio, "net": gain * ratio,
                        "breakeven": 1.0 / gain,
                        "tok_s": rec["tok_per_s"] * gain * ratio,
                        "rounds_per_token": 1.0 / (statistics.fmean(taus[name].values())),
                        "record": rec["tok_per_s"]})
    return out


def check() -> int:
    """Every committed summary number must come back from the raw rows."""
    bad = []
    summ = load(ART / "accept_prune_summary.json")
    taus = {name: per_prompt_tau(load(ART / f), K) for name, (f, _) in ARMS.items()}
    for arm, key in (("drop layer 2 (middle)", "prune2"), ("drop layer 4 (last)", "prune4")):
        p = paired(taus[arm], taus["bf16 (control)"])
        s = summ[key]
        for field, got, want in (("tau9", p["mean_arm"], s["tau9"]), ("diff", p["diff"], s["diff"]),
                                 ("ratio", p["mean_arm"] / p["mean_base"], s["ratio"])):
            if abs(got - want) > 1e-6:
                bad.append(f"{key}.{field}: recomputed {got!r} != committed {want!r}")
        if (p["wins"], p["losses"]) != (s["wins"], s["losses"]):
            bad.append(f"{key} wins/losses: {(p['wins'], p['losses'])} != {(s['wins'], s['losses'])}")
        print(f"check {key}: tau9={p['mean_arm']:.4f} ratio={p['mean_arm'] / p['mean_base']:.4f} "
              f"wins/losses={p['wins']}/{p['losses']} agree")

    committed = {(r["arm"], r["c"]): r for r in load(ART / "prune_net_effect.json")["rows"]}
    # 1e-3, not 1e-9: the committed file's derivation differs from this one in the 6th digit
    # (its saved delta is carried at 12 significant digits). Agreement to 3 decimals is what a
    # cross-path recomputation can promise; anything larger is a real disagreement.
    for r in net_rows():
        key = {"drop layer 2 (middle)": "prune2", "drop layer 4 (last)": "prune4"}.get(r["arm"])
        if key is None:
            continue
        c = committed[(key, r["c"])]
        for field, got in (("round_gain", r["gain"]), ("tau_ratio", r["tau_ratio"]),
                           ("net_tokps_ratio_projected", r["net"]),
                           ("breakeven_tau_ratio", r["breakeven"])):
            if abs(got - c[field]) > 1e-3:
                bad.append(f"{key} c={r['c']} {field}: recomputed {got!r} != committed {c[field]!r}")
        print(f"check {key} c={r['c']}: gain={r['gain']:.4f} net={r['net']:.4f} agree")

    for line in bad:
        print(f"MISMATCH {line}")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify the summaries, print nothing else")
    a = ap.parse_args()
    if a.check:
        return check()

    arts = {name: load(ART / f) for name, (f, _) in ARMS.items()}
    taus = {name: per_prompt_tau(art, K) for name, art in arts.items()}
    taus16 = {name: per_prompt_tau(art, 16) for name, art in arts.items()}

    print("### Acceptance\n")
    print("| drafter | tau_k9 | paired diff vs bf16 | 95% CI | ratio | prompts worse |")
    print("|---|---|---|---|---|---|")
    for name in ARMS:
        if name.startswith("bf16"):
            print(f"| {name} | {statistics.fmean(taus[name].values()):.3f} | - | - | 1.000 | - |")
            continue
        p = paired(taus[name], taus["bf16 (control)"])
        print(f"| {name} | {p['mean_arm']:.3f} | {p['diff']:+.3f} | "
              f"[{p['lo']:+.3f}, {p['hi']:+.3f}] | {p['mean_arm'] / p['mean_base']:.3f} | "
              f"{p['losses']}/{p['n']} |")
    print("\n| drafter | tau_k16 (unclipped) | ratio | prompts worse |")
    print("|---|---|---|---|")
    for name in ARMS:
        p = paired(taus16[name], taus16["bf16 (control)"])
        worse = "-" if name.startswith("bf16") else f"{p['losses']}/{p['n']}"
        print(f"| {name} | {statistics.fmean(taus16[name].values()):.3f} | "
              f"{p['mean_arm'] / p['mean_base']:.3f} | {worse} |")

    print("\n### Per-position acceptance\n")
    ks = list(range(1, 17))
    curve = {name: [statistics.fmean(per_prompt_tau(art, k).values()) for k in ks]
             for name, art in arts.items()}
    print("| k | " + " | ".join(ARMS) + " |")
    print("|---|" + "---|" * len(ARMS))
    for i, k in enumerate(ks):
        print(f"| {k} | " + " | ".join(f"{curve[n][i]:.2f}" for n in ARMS) + " |")
    print("\n| position j | " + " | ".join(f"p_{j}" for j in ARMS) + " |")
    print("|---|" + "---|" * len(ARMS))
    for i in range(len(ks)):
        marg = {n: (curve[n][i] - (curve[n][i - 1] if i else 0.0)) for n in ARMS}
        print(f"| {i + 1} | " + " | ".join(f"{marg[n]:.2f}" for n in ARMS) + " |")

    print("\n### Block 8 replicate\n")
    print("| drafter | tau_k8 at block 8 | ratio | prompts worse |")
    print("|---|---|---|---|")
    t8 = {name: per_prompt_tau(art, 8, block=8) for name, art in arts.items()}
    for name in ARMS:
        p = paired(t8[name], t8["bf16 (control)"])
        worse = "-" if name.startswith("bf16") else f"{p['losses']}/{p['n']}"
        print(f"| {name} | {statistics.fmean(t8[name].values()):.3f} | "
              f"{p['mean_arm'] / p['mean_base']:.3f} | {worse} |")

    print("\n### Cost and net throughput\n")
    rows = net_rows()
    print("| drafter | c | drafter ms | saved ms | share of round | round gain | tau ratio | "
          "net tok/s | break-even tau | projected tok/s | rounds per token |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['arm']} | {r['c']} | {r['drafter_ms']:.3f} | {r['saved_ms']:.3f} | "
              f"{r['share'] * 100:.1f}% | {r['gain']:.3f} | {r['tau_ratio']:.3f} | "
              f"**{r['net']:.3f}** | {r['breakeven']:.3f} | {r['tok_s']:.0f} | "
              f"{r['rounds_per_token']:.3f} |")

    base = statistics.fmean(taus["bf16 (control)"].values())
    print("\n### Drafter time per accepted token\n")
    print("| drafter | tau_k9 | drafter ms (c=1) | ms per accepted token (c=1) | "
          "drafter ms (c=32) | ms per accepted token (c=32) |")
    print("|---|---|---|---|---|---|")
    for name in ARMS:
        tau = statistics.fmean(taus[name].values())
        ms1 = next(r for r in rows if r["arm"] == name and r["c"] == 1)["actual_ms"]
        ms32 = next(r for r in rows if r["arm"] == name and r["c"] == 32)["actual_ms"]
        print(f"| {name} | {tau:.3f} | {ms1:.3f} | {ms1 / tau:.3f} | {ms32:.3f} | {ms32 / tau:.3f} |")

    print("\n### What a retrained 4-layer drafter would have to recover\n")
    print("| drafter | c | tau needed to break even | tau measured | share of the lost acceptance |")
    print("|---|---|---|---|---|")
    for r in rows:
        if r["arm"].startswith("bf16"):
            continue
        need, got = r["breakeven"] * base, r["tau_ratio"] * base
        print(f"| {r['arm']} | {r['c']} | {need:.3f} | {got:.3f} | "
              f"{(need - got) / (base - got) * 100:.0f}% |")

    pruned = load(ART / "drafter_cost_drop4.json")
    print(f"\npruned drafter params={pruned['params']} weight_bytes={pruned['weight_bytes']} "
          f"iters={pruned['rows'][0]['iters']} worst_drift={pruned['repeat_worst_abs_drift']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
