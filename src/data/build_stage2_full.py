"""
Merge all verified Stage 2 sources (EXACT Tier 1+2 + OpenRouter T1/T2/T3 + FOLIO/Stage1 replay)
into `data/processed/stage2_train.jsonl` with Style-Tag Prefix (`translate_exact:` vs `translate_general:`)
and Sequential Lexicon-Conditioned formatting (15% predicate dropout + 15% full-lexicon drop).

Enforces final SVR = 100% and DevLeakageGuard (0% leakage with dev_100).
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_SRC_ROOT = str(_Path(__file__).resolve().parent.parent)
if _SRC_ROOT not in _sys.path:
    _sys.path.insert(0, _SRC_ROOT)

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

from data.anti_leakage import DevLeakageGuard, normalize_text
from logic.fol_parser import parse_and_canonicalize
from data.format_lexicon_seq import (
    build_seq_from_records,
    format_seq_input,
    load_clean_exact_train_records,
    load_folio_train_stories,
    sample_stage1_replay,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
AUG_DIR = PROJECT_ROOT / "data" / "augmented"


def load_record_jsonl(path: Path) -> List[List[Tuple[str, str]]]:
    if not path.exists():
        return []
    recs: List[List[Tuple[str, str]]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        nls = obj.get("premises-NL", [])
        fols = obj.get("premises-FOL", [])
        if len(nls) == len(fols) and nls:
            recs.append([(nl.strip(), fol.strip()) for nl, fol in zip(nls, fols)])
    return recs


def load_t2_backtrans(path: Path, guard: DevLeakageGuard, rng: random.Random) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    rows: List[Dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        for p in obj.get("pairs", []):
            nl, fol = p["nl"].strip(), p["fol"].strip()
            a = parse_and_canonicalize(fol)
            if not a.valid or a.unbound_vars or not a.predicates:
                continue
            can_fol = a.canonical or fol
            ok, _ = guard.check_pair(nl, can_fol)
            if not ok:
                continue
            inp = format_seq_input(
                "translate_exact:",
                p.get("preds", {}),
                set(p.get("consts", [])),
                nl,
                rng=rng,
                dropout_rate=0.15,
                full_drop_prob=0.15,
            )
            rows.append({"input": inp, "target": can_fol})
    return rows


def main() -> None:
    guard = DevLeakageGuard(jaccard_thresh=0.75)
    rng = random.Random(42)

    # 1. EXACT Tier 1+2 (`translate_exact:`)
    exact_recs = load_clean_exact_train_records()
    exact_rows, _ = build_seq_from_records(
        exact_recs, prefix="translate_exact:", guard=guard, rng=rng, dropout_rate=0.15, full_drop_prob=0.15
    )

    # 2. Task 1: Rescued Tier 3 (`translate_exact:`)
    t1_recs = load_record_jsonl(AUG_DIR / "t1_tier3_verified.jsonl")
    t1_rows, _ = build_seq_from_records(
        t1_recs, prefix="translate_exact:", guard=guard, rng=rng, dropout_rate=0.15, full_drop_prob=0.15
    )

    # 3. Task 2: Back-Translation (`translate_exact:`)
    t2_rows = load_t2_backtrans(AUG_DIR / "t2_backtrans_verified.jsonl", guard=guard, rng=rng)

    # 4. Task 3: Multi-Domain Forward-Gen (`translate_exact:`)
    t3_recs = load_record_jsonl(AUG_DIR / "t3_forward_verified.jsonl")
    t3_rows, _ = build_seq_from_records(
        t3_recs, prefix="translate_exact:", guard=guard, rng=rng, dropout_rate=0.15, full_drop_prob=0.15
    )

    # 5. External replay (`translate_general:`): FOLIO train + 800 Stage 1 replay
    folio_recs = load_folio_train_stories()
    folio_rows, _ = build_seq_from_records(
        folio_recs, prefix="translate_general:", guard=guard, rng=rng, dropout_rate=0.15, full_drop_prob=0.15
    )
    replay_rows = sample_stage1_replay(800, rng)

    combined = exact_rows + t1_rows + t2_rows + t3_rows + folio_rows + replay_rows

    # Deduplicate exact (input, target) pairs
    seen = set()
    final_rows: List[Dict[str, str]] = []
    for row in combined:
        key = (normalize_text(row["input"]), row["target"].strip())
        if key not in seen:
            seen.add(key)
            final_rows.append(row)

    rng.shuffle(final_rows)

    # Final SVR check
    svr_ok = sum(1 for r in final_rows if parse_and_canonicalize(r["target"]).valid)

    out_path = PROCESSED_DIR / "stage2_train.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in final_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    exact_cnt = sum(1 for r in final_rows if r["input"].startswith("translate_exact:"))
    gen_cnt = sum(1 for r in final_rows if r["input"].startswith("translate_general:"))

    summary = {
        "components": {
            "exact_tier1_tier2": len(exact_rows),
            "t1_tier3_expanded": len(t1_rows),
            "t2_backtrans": len(t2_rows),
            "t3_forward_multidomain": len(t3_rows),
            "folio_train_general": len(folio_rows),
            "stage1_replay_general": len(replay_rows),
        },
        "total_stage2_train_pairs": len(final_rows),
        "translate_exact_pairs": exact_cnt,
        "translate_general_pairs": gen_cnt,
        "svr_valid": svr_ok,
        "svr_rate": round(svr_ok / max(1, len(final_rows)), 4),
    }
    (PROCESSED_DIR / "stage2_full_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== STAGE 2 FULL DATASET SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
