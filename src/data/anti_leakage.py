"""
Reusable Anti-Leakage Guard against dev_100.

Ensures NO pair from any training source (EXACT train_pool, Tier 2/3 repairs,
Symbolic Augmentation, LLM Synthetic, or External datasets like MALLS/Willow/FOLIO)
overlaps with dev_100_pairs.jsonl.

Checks enforced:
  1. Exact normalized NL match
  2. Exact canonical FOL match
  3. Near-duplicate NL token Jaccard >= jaccard_thresh (default 0.35 for sentence-level)
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_SRC_ROOT = str(_Path(__file__).resolve().parent.parent)
if _SRC_ROOT not in _sys.path:
    _sys.path.insert(0, _SRC_ROOT)

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

DEV_PAIRS_PATH = Path(r"d:\DS310\Project\data\processed\dev_100_pairs.jsonl")
WORD_RE = re.compile(r"[a-z0-9]+")


def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def token_set(s: str) -> Set[str]:
    return set(WORD_RE.findall(s.lower()))


class DevLeakageGuard:
    def __init__(self, dev_pairs_path: Path = DEV_PAIRS_PATH, jaccard_thresh: float = 0.75):
        self.jaccard_thresh = jaccard_thresh
        self.dev_nl_exact: Set[str] = set()
        self.dev_fol_exact: Set[str] = set()
        self.dev_nl_tokens: List[Set[str]] = []

        with dev_pairs_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                nl = normalize_text(row["nl"])
                fol = row["fol"].strip()
                self.dev_nl_exact.add(nl)
                self.dev_fol_exact.add(fol)
                ts = token_set(nl)
                if ts:
                    self.dev_nl_tokens.append(ts)

    def check_pair(self, nl: str, fol: str) -> Tuple[bool, str]:
        """Returns (is_safe, reason). is_safe=False means leaked/blocked."""
        nl_norm = normalize_text(nl)
        fol_norm = fol.strip()

        if nl_norm in self.dev_nl_exact:
            return False, "exact_nl_match_with_dev"
        if fol_norm in self.dev_fol_exact:
            return False, "exact_fol_match_with_dev"

        ts = token_set(nl_norm)
        if ts:
            for dts in self.dev_nl_tokens:
                inter = len(ts & dts)
                if inter == 0:
                    continue
                union = len(ts | dts)
                if inter / union >= self.jaccard_thresh:
                    return False, f"near_dup_nl_with_dev(jaccard>={self.jaccard_thresh})"

        return True, "ok"

    def filter_pairs(self, pairs: Iterable[Dict[str, str]]) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
        kept: List[Dict[str, str]] = []
        blocked_stats: Dict[str, int] = {}
        for row in pairs:
            ok, reason = self.check_pair(row["nl"], row["fol"])
            if ok:
                kept.append(row)
            else:
                blocked_stats[reason] = blocked_stats.get(reason, 0) + 1
        return kept, blocked_stats


if __name__ == "__main__":
    guard = DevLeakageGuard(jaccard_thresh=0.75)
    train_recs = json.loads(Path(r"d:\DS310\Project\data\processed\train_pool_nl_fol.json").read_text(encoding="utf-8"))
    train_pairs = [
        {"nl": nl, "fol": fol}
        for r in train_recs
        for nl, fol in zip(r["premises-NL"], r["premises-FOL"])
    ]
    kept, blocked = guard.filter_pairs(train_pairs)
    print(f"Loaded {len(guard.dev_nl_exact)} unique dev NL / {len(guard.dev_fol_exact)} unique dev FOL.")
    print(f"Checked {len(train_pairs)} train_pool pairs -> kept: {len(kept)}, blocked: {blocked}")
