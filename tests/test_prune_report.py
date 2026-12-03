"""The numbers in docs/PRUNING.md must come from the artifacts, not from typing."""

import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import prune_report


def test_committed_summaries_reproduce_from_the_raw_rows():
    """prune_report --check: a summary that drifted from its artifact would fail here."""
    assert prune_report.check() == 0


def test_headline_acceptance_ratios():
    arms = {name: prune_report.load(prune_report.ART / f)
            for name, (f, _) in prune_report.ARMS.items()}
    taus = {name: statistics.fmean(prune_report.per_prompt_tau(a, prune_report.K).values())
            for name, a in arms.items()}
    base = taus["bf16 (control)"]
    assert round(base, 3) == 4.867
    assert round(taus["drop layer 2 (middle)"] / base, 3) == 0.837
    assert round(taus["drop layer 4 (last)"] / base, 3) == 0.658
