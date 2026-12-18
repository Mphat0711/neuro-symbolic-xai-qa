"""
Build Style-Tagged Sequential Lexicon-Conditioned datasets for Stage 2 & Ablation Eval.

Style-Tag Prefix convention:
  - `translate_exact:`   -> EXACT / Z3-friendly convention (implicit single-domain, unary-preferred,
                            no redundant `Student(x) ∧ ...` guard unless multi-role).
  - `translate_general:` -> External MALLS / FOLIO replay convention (preserves out-of-domain
                            vocabulary & rare operators without polluting `translate_exact:`).

Format:
  input : "<prefix> [PRED] PredA/1, PredB/2 [CONST] Sophia [NL] <premise_nl>"
  target: "<canonical_fol>"

Outputs:
  - data/processed/stage2_seed_seq.jsonl        : EXACT Tier 1+2 (`translate_exact:`) + FOLIO train &
                                                  MALLS replay (`translate_general:`), 0% leakage
  - data/processed/dev_100_seq_eval.jsonl       : dev_100 with running gold lexicon (`translate_exact:`)
  - data/processed/dev_100_exact_indep.jsonl    : dev_100 with empty lexicon (`translate_exact:`) for Ablation
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_SRC_ROOT = str(_Path(__file__).resolve().parent.parent)
if _SRC_ROOT not in _sys.path:
    _sys.path.insert(0, _SRC_ROOT)

import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

from data.anti_leakage import DevLeakageGuard
from data.clean_train_pool import rule_repair_fol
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

EXT_DIR = Path(r"d:\DS310\Project\data\external")


def format_seq_input(
    prefix: str,
    preds: Dict[str, int],
    consts: Set[str],
    nl: str,
    rng: random.Random | None = None,
    dropout_rate: float = 0.0,
    full_drop_prob: float = 0.0,
) -> str:
    pred_items = [f"{p}/{a}" for p, a in preds.items()]
    const_items = sorted(consts)

    if rng is not None:
        if full_drop_prob > 0.0 and rng.random() < full_drop_prob:
            pred_items = []
            const_items = []
        else:
            if dropout_rate > 0.0 and pred_items:
                pred_items = [x for x in pred_items if rng.random() >= dropout_rate]
            rng.shuffle(pred_items)
            rng.shuffle(const_items)
    else:
        pred_items.sort()

    pred_str = ", ".join(pred_items) if pred_items else "none"
    const_str = ", ".join(const_items) if const_items else "none"
    return f"{prefix} [PRED] {pred_str} [CONST] {const_str} [NL] {nl}"


def build_seq_from_records(
    records_nl_fol: List[List[Tuple[str, str]]],
    prefix: str,
    guard: DevLeakageGuard | None,
    rng: random.Random | None,
    dropout_rate: float,
    full_drop_prob: float = 0.0,
) -> Tuple[List[Dict[str, str]], Counter]:
    rows: List[Dict[str, str]] = []
    st = Counter()

    for pairs in records_nl_fol:
        running_preds: Dict[str, int] = {}
        running_consts: Set[str] = set()

        for nl, fol in pairs:
            a = parse_and_canonicalize(fol)
            if not a.valid or a.unbound_vars or not a.predicates:
                st["skipped_invalid"] += 1
                continue
            can_fol = a.canonical or fol

            if guard is not None:
                ok, reason = guard.check_pair(nl, can_fol)
                if not ok:
                    st[f"blocked_{reason}"] += 1
                    continue

            inp = format_seq_input(
                prefix,
                running_preds,
                running_consts,
                nl,
                rng=rng,
                dropout_rate=dropout_rate,
                full_drop_prob=full_drop_prob,
            )
            rows.append({"input": inp, "target": can_fol})
            st["kept_pairs"] += 1

            for pname, arity in a.predicates:
                running_preds[pname] = arity
            for c in a.constants:
                running_consts.add(c)

    return rows, st


def load_clean_exact_train_records() -> List[List[Tuple[str, str]]]:
    train_recs = json.loads((OUT_DIR / "train_pool_nl_fol.json").read_text(encoding="utf-8"))
    cleaned_recs: List[List[Tuple[str, str]]] = []

    for rec in train_recs:
        nls = rec.get("premises-NL", [])
        fols = rec.get("premises-FOL", [])
        if not fols or len(nls) != len(fols):
            continue
        if any(NL_FOL_LEAK_RE.search(nl) or VIET_CHAR_RE.search(nl) for nl in nls):
            continue

        valid_pairs: List[Tuple[str, str]] = []
        pred_lens: List[int] = []
        pred_arities: Dict[str, Set[int]] = {}

        for nl, raw_fol in zip(nls, fols):
            if ANAPHORA_RE.search(nl) or NOT_NEC_RE.search(nl) or HEAVY_MATH_RE.search(raw_fol):
                continue
            rep, _ = rule_repair_fol(raw_fol)
            a = parse_and_canonicalize(rep)
            if not a.valid or a.unbound_vars or not a.predicates:
                continue
            if is_meta_implication(a.canonical or ""):
                continue
            for p, ar in a.predicates:
                pred_lens.append(len(p))
                pred_arities.setdefault(p, set()).add(ar)
            valid_pairs.append((nl.strip(), a.canonical or rep))

        if not valid_pairs:
            continue
        if any(len(ars) > 1 for ars in pred_arities.values()):
            continue
        if sum(pred_lens) / max(1, len(pred_lens)) < 5.0:
            continue
        cleaned_recs.append(valid_pairs)

    return cleaned_recs


def load_folio_train_stories() -> List[List[Tuple[str, str]]]:
    lines = (EXT_DIR / "folio_train.jsonl").read_text(encoding="utf-8").splitlines()
    stories: List[List[Tuple[str, str]]] = []
    seen_sids = set()
    for line in lines:
        if not line.strip():
            continue
        r = json.loads(line)
        sid = r.get("story_id")
        if sid is not None:
            if sid in seen_sids:
                continue
            seen_sids.add(sid)
        nls = r.get("premises", [])
        fols = r.get("premises-FOL", [])
        if len(nls) == len(fols) and nls:
            stories.append([(nl.strip(), fol.strip()) for nl, fol in zip(nls, fols)])
    return stories


def sample_stage1_replay(n_samples: int, rng: random.Random) -> List[Dict[str, str]]:
    """Sample diverse replay examples from Stage 1 (already leak-free & SVR=100%)."""
    s1_path = OUT_DIR / "stage1_train.jsonl"
    if not s1_path.exists():
        return []
    all_rows = [json.loads(l) for l in s1_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    picked = rng.sample(all_rows, min(n_samples, len(all_rows)))
    return [
        {
            "input": format_seq_input("translate_general:", {}, set(), r["nl"]),
            "target": r["fol"],
        }
        for r in picked
    ]


def main() -> None:
    guard = DevLeakageGuard(jaccard_thresh=0.75)
    rng = random.Random(42)

    # 1. EXACT Tier 1+2 -> `translate_exact:` (Z3-friendly convention)
    # Include 15% per-predicate dropout + 15% full-lexicon drop so model handles both seq & independent cleanly
    exact_recs = load_clean_exact_train_records()
    exact_rows, exact_st = build_seq_from_records(
        exact_recs,
        prefix="translate_exact:",
        guard=guard,
        rng=rng,
        dropout_rate=0.15,
        full_drop_prob=0.15,
    )

    # 2. FOLIO train stories -> `translate_general:` (keeps multi-premise diversity without polluting exact style)
    folio_stories = load_folio_train_stories()
    folio_rows, folio_st = build_seq_from_records(
        folio_stories,
        prefix="translate_general:",
        guard=guard,
        rng=rng,
        dropout_rate=0.15,
        full_drop_prob=0.15,
    )

    # 3. Stage 1 replay buffer (600 pairs) -> `translate_general:` (anti-forgetting)
    replay_rows = sample_stage1_replay(600, rng)

    # Upsample EXACT 2x in seed so `translate_exact:` (~3,414) dominates over `translate_general:` (~2,234)
    # Generate a second differently-dropped view of EXACT for extra lexicon robustness
    exact_rows_view2, _ = build_seq_from_records(
        exact_recs,
        prefix="translate_exact:",
        guard=guard,
        rng=rng,
        dropout_rate=0.25,
        full_drop_prob=0.25,
    )

    all_stage2_seed = exact_rows + exact_rows_view2 + folio_rows + replay_rows
    rng.shuffle(all_stage2_seed)

    with (OUT_DIR / "stage2_seed_seq.jsonl").open("w", encoding="utf-8") as f:
        for row in all_stage2_seed:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 4. Build dev_100 eval files using `translate_exact:`
    dev_recs_raw = json.loads((OUT_DIR / "dev_100_nl_fol.json").read_text(encoding="utf-8"))
    dev_grouped = [
        [(nl.strip(), fol.strip()) for nl, fol in zip(r["premises-NL"], r["premises-FOL"])]
        for r in dev_recs_raw
    ]
    # 4a. Sequential Lexicon eval (running gold lexicon, 0% dropout)
    dev_seq_rows, _ = build_seq_from_records(
        dev_grouped, prefix="translate_exact:", guard=None, rng=None, dropout_rate=0.0
    )
    with (OUT_DIR / "dev_100_seq_eval.jsonl").open("w", encoding="utf-8") as f:
        for row in dev_seq_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 4b. Independent eval (empty lexicon `[PRED] none [CONST] none`) for Ablation Study
    dev_indep_rows = [
        {
            "input": format_seq_input("translate_exact:", {}, set(), nl),
            "target": fol,
        }
        for pairs in dev_grouped
        for nl, fol in pairs
    ]
    with (OUT_DIR / "dev_100_exact_indep.jsonl").open("w", encoding="utf-8") as f:
        for row in dev_indep_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("=== STYLE-TAGGED STAGE 2 SEED SUMMARY ===")
    print(f"EXACT Tier 1+2 (`translate_exact:`, 2 views) : {len(exact_rows)} x 2 = {len(exact_rows) + len(exact_rows_view2)} pairs")
    print(f"FOLIO train    (`translate_general:`)        : {len(folio_rows)} pairs")
    print(f"Stage 1 replay (`translate_general:`)        : {len(replay_rows)} pairs")
    print(f"TOTAL stage2_seed_seq.jsonl                  : {len(all_stage2_seed)} pairs")
    print(f"dev_100_seq_eval.jsonl (`translate_exact:`)  : {len(dev_seq_rows)} pairs")
    print(f"dev_100_exact_indep.jsonl (`translate_exact:`): {len(dev_indep_rows)} pairs")


if __name__ == "__main__":
    main()
