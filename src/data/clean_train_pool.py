"""
Clean train_pool (pair-level filtering + rule-based Tier 2 auto-repair + DevLeakageGuard).

Outputs:
  - data/processed/train_in_domain_t1_t2.jsonl : Clean, canonicalized (nl, fol) pairs (SVR = 100%, 0% leakage)
  - data/processed/train_tier3_to_rewrite.json : Syntax-valid abbreviated-predicate records for LLM expansion
  - data/processed/train_cleaning_summary.json : Detailed cleaning & repair statistics
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_SRC_ROOT = str(_Path(__file__).resolve().parent.parent)
if _SRC_ROOT not in _sys.path:
    _sys.path.insert(0, _SRC_ROOT)

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

from data.anti_leakage import DevLeakageGuard, normalize_text
from logic.fol_parser import parse_and_canonicalize
from data.prepare_dev_100 import (
    ANAPHORA_RE,
    HEAVY_MATH_RE,
    NL_FOL_LEAK_RE,
    NOT_NEC_RE,
    OUT_DIR,
    VIET_CHAR_RE,
    is_meta_implication,
)

TRAIN_POOL_PATH = OUT_DIR / "train_pool_nl_fol.json"


def rule_repair_fol(fol: str) -> Tuple[str, List[str]]:
    """Apply safe, deterministic rule-based repairs to a noisy FOL string."""
    repairs: List[str] = []
    s = fol.strip()

    # 1. Fix corrupted LaTeX quantifier replacement char ()
    if "\ufffd" in s:
        s_new = re.sub(r"\ufffd\s*forall\b", "∀", s, flags=re.IGNORECASE)
        s_new = re.sub(r"\ufffd\s*exists\b", "∃", s_new, flags=re.IGNORECASE)
        if s_new != s:
            repairs.append("fix_corrupt_quantifier")
            s = s_new

    # 2. Trim excess trailing ')' if parentheses are unbalanced only at the end
    open_c = s.count("(")
    close_c = s.count(")")
    if close_c > open_c:
        diff = close_c - open_c
        if s.endswith(")" * diff):
            s = s[:-diff]
            repairs.append(f"trim_trailing_rparen({diff})")

    # 3. Parse and check for unbound lowercase variables -> wrap with ∀v (...)
    analysis = parse_and_canonicalize(s)
    if analysis.valid and analysis.unbound_vars:
        # Sort variables deterministically (prefer 'x' first if present)
        uvars = sorted(analysis.unbound_vars, key=lambda v: (0 if v == "x" else 1, v))
        prefix = " ".join(f"∀{v}" for v in uvars)
        s = f"{prefix} ({analysis.canonical})"
        repairs.append(f"bind_unbound_vars({','.join(uvars)})")

    return s, repairs


def main() -> None:
    train_recs = json.loads(TRAIN_POOL_PATH.read_text(encoding="utf-8"))
    guard = DevLeakageGuard(jaccard_thresh=0.75)

    stats = Counter()
    repair_counts = Counter()

    clean_t1_t2_pairs: List[Dict[str, str]] = []
    tier3_records: List[Dict[str, List[str]]] = []

    for rec_idx, rec in enumerate(train_recs):
        nls = rec.get("premises-NL", [])
        fols = rec.get("premises-FOL", [])
        stats["total_train_pool_records"] += 1

        # Record-level hard drops (Tier 4 severe noise)
        if not fols or len(nls) != len(fols):
            stats["dropped_rec_misaligned_or_missing"] += 1
            continue
        if any(NL_FOL_LEAK_RE.search(nl) for nl in nls):
            stats["dropped_rec_nl_has_fol"] += 1
            continue
        if any(VIET_CHAR_RE.search(nl) for nl in nls):
            stats["dropped_rec_nl_has_viet"] += 1
            continue

        # Process each pair with sentence-level filtering & Tier 2 rule repair
        rec_valid_pairs: List[Tuple[str, str]] = []
        rec_pred_lens: List[int] = []
        rec_pred_arities: Dict[str, set] = {}

        for nl, raw_fol in zip(nls, fols):
            stats["total_raw_pairs_in_aligned_recs"] += 1

            # Drop sentence-level non-self-contained / non-FOL / artificial noise patterns
            if ANAPHORA_RE.search(nl):
                stats["dropped_pair_anaphora"] += 1
                continue
            if NOT_NEC_RE.search(nl):
                stats["dropped_pair_semantic_negation"] += 1
                continue
            if HEAVY_MATH_RE.search(raw_fol):
                stats["dropped_pair_non_fol_algebra"] += 1
                continue

            repaired_fol, repairs = rule_repair_fol(raw_fol)
            a = parse_and_canonicalize(repaired_fol)

            if not a.valid:
                stats["dropped_pair_parse_error"] += 1
                continue
            if a.unbound_vars:
                stats["dropped_pair_still_unbound"] += 1
                continue
            if not a.predicates:
                stats["dropped_pair_no_predicates"] += 1
                continue
            if is_meta_implication(a.canonical or ""):
                stats["dropped_pair_meta_implication"] += 1
                continue

            for rp in repairs:
                repair_counts[rp.split("(")[0]] += 1
            if repairs:
                stats["repaired_pairs_success"] += 1

            for pname, arity in a.predicates:
                rec_pred_lens.append(len(pname))
                rec_pred_arities.setdefault(pname, set()).add(arity)

            rec_valid_pairs.append((nl.strip(), a.canonical or repaired_fol))

        if not rec_valid_pairs:
            continue

        # Check predicate arity consistency across kept pairs in the record
        if any(len(ars) > 1 for ars in rec_pred_arities.values()):
            stats["dropped_rec_arity_mismatch"] += 1
            continue

        avg_plen = sum(rec_pred_lens) / len(rec_pred_lens) if rec_pred_lens else 0.0
        if avg_plen < 5.0:
            # Tier 3: syntactically clean but abbreviated predicates -> queue for LLM expansion
            # Filter individual pairs against dev_100 before saving
            safe_nl, safe_fol = [], []
            for nl, fol in rec_valid_pairs:
                ok, reason = guard.check_pair(nl, fol)
                if ok:
                    safe_nl.append(nl)
                    safe_fol.append(fol)
                else:
                    stats[f"blocked_leakage_tier3_{reason}"] += 1
            if safe_nl:
                tier3_records.append({"premises-FOL": safe_fol, "premises-NL": safe_nl})
                stats["tier3_kept_records"] += 1
                stats["tier3_kept_pairs"] += len(safe_nl)
        else:
            for nl, fol in rec_valid_pairs:
                clean_t1_t2_pairs.append({"nl": nl, "fol": fol})

    # Deduplicate exact (nl, fol) pairs inside clean_t1_t2_pairs
    seen = set()
    dedup_t1_t2 = []
    for row in clean_t1_t2_pairs:
        key = (normalize_text(row["nl"]), row["fol"].strip())
        if key not in seen:
            seen.add(key)
            dedup_t1_t2.append(row)
        else:
            stats["dropped_pair_internal_dup"] += 1

    # Enforce DevLeakageGuard on clean_t1_t2_pairs
    final_t1_t2, blocked = guard.filter_pairs(dedup_t1_t2)

    # Verify SVR = 100% on final_t1_t2
    svr_ok = sum(1 for r in final_t1_t2 if parse_and_canonicalize(r["fol"]).valid)

    # Save outputs (minimal clean schema)
    with (OUT_DIR / "train_in_domain_t1_t2.jsonl").open("w", encoding="utf-8") as f:
        for row in final_t1_t2:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    (OUT_DIR / "train_tier3_to_rewrite.json").write_text(
        json.dumps(tier3_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = {
        "train_in_domain_t1_t2_pairs": len(final_t1_t2),
        "train_in_domain_t1_t2_svr_valid": svr_ok,
        "train_in_domain_t1_t2_svr_rate": round(svr_ok / max(1, len(final_t1_t2)), 4),
        "tier3_to_rewrite_records": len(tier3_records),
        "tier3_to_rewrite_pairs": sum(len(r["premises-NL"]) for r in tier3_records),
        "blocked_leakage_t1_t2": blocked,
        "rule_repair_counts": dict(repair_counts),
        "detailed_stats": dict(stats),
    }
    (OUT_DIR / "train_cleaning_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== TRAIN POOL CLEANING SUMMARY ===")
    print(f"Final clean T1+T2 pairs (0% leakage): {len(final_t1_t2)} | SVR: {svr_ok}/{len(final_t1_t2)}")
    print(f"Tier 3 records queued for LLM rewrite: {len(tier3_records)} recs ({summary['tier3_to_rewrite_pairs']} pairs)")
    print(f"Rule repairs applied: {dict(repair_counts)}")
    print(f"Blocked leakage (T1+T2): {blocked}")
    print("Dropped stats:")
    for k, v in sorted(stats.items()):
        if k.startswith("dropped"):
            print(f"  {k:40s}: {v}")


if __name__ == "__main__":
    main()
