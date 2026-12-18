"""
Build Whole-Problem Joint NL-to-FOL JSON datasets for Qwen3-4B QLoRA Fine-Tuning (DS310.R11).

Zero API cost ($0.00) — reuses 100% verified local sources with strict Zero-Leakage vs dev_100:
  1. Multi-Domain T3 scenarios + T4b Z3-verified QA (YNU Direct, YNU Provable, MCQ, Open ?x:φ, UNFORMALIZABLE)
  2. Clean EXACT `train_pool` records + T1 expanded Tier-3 records + T4a Z3-verified QA
  3. FOLIO `train` stories (diverse quantifiers, binary predicates, XOR/biconditional)

Outputs:
  - data/processed/qwen_whole_train.jsonl   (~1,000+ whole-problem JSON records, 0% dev_100 leakage)
  - data/processed/qwen_whole_val.jsonl     (held-out multi-domain scenarios + EXACT records, 0% dev_100 leakage)
  - data/processed/dev_100_whole_eval.jsonl (all 100 dev_100 records / 802 premises for exact Experiment 1 eval)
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
from typing import Any, Dict, List, Set, Tuple

from data.anti_leakage import DevLeakageGuard
from augment.stage3_question_aug import load_clean_train_pool_with_questions
from logic.fol_parser import parse_and_canonicalize
from data.format_lexicon_seq import load_clean_exact_train_records, load_folio_train_stories
from logic.z3_solver import validate_question_target

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
AUG_DIR = PROJECT_ROOT / "data" / "augmented"

WHOLE_SYSTEM_PROMPT = (
    "You are an expert First-Order Logic (FOL) formalizer for a Z3 symbolic reasoning engine.\n"
    "Translate ALL given natural-language premises (and the query / options, if provided) jointly into "
    "canonical Unicode FOL inside ONE valid JSON object.\n\n"
    "STRICT CONVENTIONS:\n"
    "1. Unicode FOL ONLY: ∀x (...), ∃x (...), ¬, ∧, ∨, →, ↔, ⊕, and comparisons (≥, ≤, <, >, =, ≠).\n"
    "2. IMPLICIT SINGLE DOMAIN: Do NOT add redundant type guards (like Student(x), Artifact(x), Patient(x)) "
    "when all premises describe the same entity type.\n"
    "3. 100% CONSISTENCY: Use the EXACT SAME predicate names, arities, and constant names across all "
    "`premises_fol` and `query_fol` / `options_fol`! Normalize hyphenated IDs (e.g. MedKit-7 -> MedKit7) "
    "and never put spaces or '.' inside predicate/constant names.\n"
    "4. Question extensions:\n"
    "   - YNU: standard `φ`, or `Provable(φ)` when asking whether the premises establish/guarantee/satisfy all requirements.\n"
    "   - MCQ: output `criterion` (ENTAILED|CONTRADICTED|UNDETERMINED|STRONGEST|MIN_PREMISES) and `options_fol` (A,B,C,D). "
    "Use `φ ∧ ¬Provable(ψ)` for options stating 'X, but Y is not established'.\n"
    "   - OPEN: `?x : φ(x)` for formalizable entity/value queries, or `UNFORMALIZABLE` for non-logical explanation questions.\n"
    "5. Output valid JSON ONLY (no markdown fences, no commentary)."
)


def format_user_prompt(
    premises_nl: List[str],
    qtype: str = "PREMISES_ONLY",
    query: str = "",
    stem: str = "",
    options: Dict[str, str] | None = None,
) -> str:
    lines = ["Premises:"]
    for i, p in enumerate(premises_nl):
        lines.append(f"P{i}: {p.strip()}")
    lines.append(f"\nTask: {qtype}")
    if qtype in ("YNU", "OPEN") and query:
        lines.append(f"Query: {query.strip()}")
    elif qtype == "MCQ" and stem and options:
        lines.append(f"Stem: {stem.strip()}")
        for let in ("A", "B", "C", "D"):
            if let in options:
                lines.append(f"{let}. {options[let].strip()}")
    return "\n".join(lines)


def check_record_no_leak(
    premises_nl: List[str],
    premises_fol: List[str],
    guard: DevLeakageGuard,
) -> bool:
    for nl, fol in zip(premises_nl, premises_fol):
        ok, _ = guard.check_pair(nl, fol)
        if not ok:
            return False
    return True


def build_t3_t4b_items(guard: DevLeakageGuard) -> Dict[str, List[Dict[str, Any]]]:
    """Group all multi-domain T3 + T4b whole-problem items by scenario_id."""
    t3_path = AUG_DIR / "t3_forward_verified.jsonl"
    t4b_path = AUG_DIR / "s3_t4b_selfqa_verified.jsonl"

    scenarios: Dict[str, Dict[str, Any]] = {}
    for line in t3_path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            obj = json.loads(line)
            scenarios[obj["id"]] = obj

    by_sc: Dict[str, List[Dict[str, Any]]] = {}
    for line in t4b_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        sc_id = str(obj["id"]).replace("t4b_", "")
        sc = scenarios.get(sc_id)
        if not sc:
            continue
        p_nls = sc["premises-NL"]
        p_fols = sc["premises-FOL"]
        if not check_record_no_leak(p_nls, p_fols, guard):
            continue

        sc_items: List[Dict[str, Any]] = []
        # Group MCQ options back into a single 4-option MCQ object
        mcq_groups: Dict[Tuple[str, str], Dict[str, Tuple[str, str]]] = {}
        for p in obj.get("pairs", []):
            task = p["task"]
            tgt = p["target"].strip()
            if task == "translate_yn":
                ok_v, can_t, _ = validate_question_target(tgt, kind="ynu")
                if ok_v and can_t:
                    sc_items.append({
                        "id": f"{sc_id}_yn_{len(sc_items)}",
                        "source": "t3_t4b",
                        "qtype": "YNU",
                        "user": format_user_prompt(p_nls, qtype="YNU", query=p["question"]),
                        "assistant": json.dumps({"premises_fol": p_fols, "query_fol": can_t}, ensure_ascii=False),
                    })
            elif task == "translate_open":
                ok_v, can_t, _ = validate_question_target(tgt, kind="open")
                if ok_v and can_t:
                    sc_items.append({
                        "id": f"{sc_id}_open_{len(sc_items)}",
                        "source": "t3_t4b",
                        "qtype": "OPEN",
                        "user": format_user_prompt(p_nls, qtype="OPEN", query=p["question"]),
                        "assistant": json.dumps({"premises_fol": p_fols, "query_fol": can_t}, ensure_ascii=False),
                    })
            elif task == "translate_mcq_opt":
                key = (p["stem"], p.get("criterion", "ENTAILED"))
                mcq_groups.setdefault(key, {})
                let = ["A", "B", "C", "D"][len(mcq_groups[key])] if len(mcq_groups[key]) < 4 else None
                if let:
                    ok_v, can_t, _ = validate_question_target(tgt, kind="mcq_opt")
                    if ok_v and can_t:
                        mcq_groups[key][let] = (p["option"], can_t)

        for (stem, crit), opt_dict in mcq_groups.items():
            if len(opt_dict) == 4:
                opts_nl = {k: v[0] for k, v in opt_dict.items()}
                opts_fol = {k: v[1] for k, v in opt_dict.items()}
                sc_items.append({
                    "id": f"{sc_id}_mcq_{len(sc_items)}",
                    "source": "t3_t4b",
                    "qtype": "MCQ",
                    "user": format_user_prompt(p_nls, qtype="MCQ", stem=stem, options=opts_nl),
                    "assistant": json.dumps(
                        {"premises_fol": p_fols, "criterion": crit, "options_fol": opts_fol},
                        ensure_ascii=False,
                    ),
                })

        if sc_items:
            by_sc[sc_id] = sc_items
    return by_sc


def build_exact_t4a_items(guard: DevLeakageGuard) -> List[Dict[str, Any]]:
    """Pair T4a Z3-verified questions with their full clean train_pool premises."""
    t4a_path = AUG_DIR / "s3_t4a_z3_verified.jsonl"
    if not t4a_path.exists():
        return []
    tp_recs = load_clean_train_pool_with_questions()
    by_jid = {f"t4a_{i:03d}": r for i, r in enumerate(tp_recs)}

    items: List[Dict[str, Any]] = []
    for line in t4a_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        rec = by_jid.get(obj["id"])
        if not rec:
            continue
        p_nls, p_fols = rec["premises-NL"], rec["premises-FOL"]
        if len(p_nls) > 15 or not check_record_no_leak(p_nls, p_fols, guard):
            continue

        mcq_groups: Dict[Tuple[str, str], Dict[str, Tuple[str, str]]] = {}
        for p in obj.get("pairs", []):
            task = p["task"]
            tgt = p["target"].strip()
            if task == "translate_yn":
                ok_v, can_t, _ = validate_question_target(tgt, kind="ynu")
                if ok_v and can_t:
                    items.append({
                        "id": f"{obj['id']}_yn_{len(items)}",
                        "source": "exact_t4a",
                        "qtype": "YNU",
                        "user": format_user_prompt(p_nls, qtype="YNU", query=p["question"]),
                        "assistant": json.dumps({"premises_fol": p_fols, "query_fol": can_t}, ensure_ascii=False),
                    })
            elif task == "translate_mcq_opt":
                key = (p["stem"], p.get("criterion", "ENTAILED"))
                mcq_groups.setdefault(key, {})
                let = ["A", "B", "C", "D"][len(mcq_groups[key])] if len(mcq_groups[key]) < 4 else None
                if let:
                    ok_v, can_t, _ = validate_question_target(tgt, kind="mcq_opt")
                    if ok_v and can_t:
                        mcq_groups[key][let] = (p["option"], can_t)

        for (stem, crit), opt_dict in mcq_groups.items():
            if len(opt_dict) == 4:
                opts_nl = {k: v[0] for k, v in opt_dict.items()}
                opts_fol = {k: v[1] for k, v in opt_dict.items()}
                items.append({
                    "id": f"{obj['id']}_mcq_{len(items)}",
                    "source": "exact_t4a",
                    "qtype": "MCQ",
                    "user": format_user_prompt(p_nls, qtype="MCQ", stem=stem, options=opts_nl),
                    "assistant": json.dumps(
                        {"premises_fol": p_fols, "criterion": crit, "options_fol": opts_fol},
                        ensure_ascii=False,
                    ),
                })
    return items


def build_premises_only_items(guard: DevLeakageGuard) -> List[Dict[str, Any]]:
    """Whole-record PREMISES_ONLY items from EXACT Tier1+2, T1 Tier-3 expanded, and FOLIO train."""
    items: List[Dict[str, Any]] = []

    # 1. EXACT Tier 1+2 clean records
    for idx, pairs in enumerate(load_clean_exact_train_records()):
        if not (2 <= len(pairs) <= 15):
            continue
        p_nls = [x[0] for x in pairs]
        p_fols = [x[1] for x in pairs]
        if check_record_no_leak(p_nls, p_fols, guard):
            items.append({
                "id": f"exact_p_{idx:03d}",
                "source": "exact_t1_t2",
                "qtype": "PREMISES_ONLY",
                "user": format_user_prompt(p_nls, qtype="PREMISES_ONLY"),
                "assistant": json.dumps({"premises_fol": p_fols}, ensure_ascii=False),
            })

    # 2. T1 Tier-3 expanded records
    t1_path = AUG_DIR / "t1_tier3_verified.jsonl"
    if t1_path.exists():
        for line in t1_path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            p_nls, p_fols = obj["premises-NL"], obj["premises-FOL"]
            if 2 <= len(p_nls) <= 15 and check_record_no_leak(p_nls, p_fols, guard):
                items.append({
                    "id": f"{obj['id']}_p",
                    "source": "t1_tier3",
                    "qtype": "PREMISES_ONLY",
                    "user": format_user_prompt(p_nls, qtype="PREMISES_ONLY"),
                    "assistant": json.dumps({"premises_fol": p_fols}, ensure_ascii=False),
                })

    # 3. FOLIO train stories (canonicalized & leak-checked)
    for idx, pairs in enumerate(load_folio_train_stories()):
        p_nls, p_fols = [], []
        ok = True
        for nl, fol in pairs:
            a = parse_and_canonicalize(fol)
            if not a.valid or a.unbound_vars or not a.predicates:
                ok = False
                break
            p_nls.append(nl)
            p_fols.append(a.canonical or fol)
        if ok and 2 <= len(p_nls) <= 15 and check_record_no_leak(p_nls, p_fols, guard):
            items.append({
                "id": f"folio_p_{idx:03d}",
                "source": "folio_train",
                "qtype": "PREMISES_ONLY",
                "user": format_user_prompt(p_nls, qtype="PREMISES_ONLY"),
                "assistant": json.dumps({"premises_fol": p_fols}, ensure_ascii=False),
            })

    return items


def build_dev_100_whole_eval() -> List[Dict[str, Any]]:
    recs = json.loads((PROCESSED_DIR / "dev_100_nl_fol.json").read_text(encoding="utf-8"))
    out: List[Dict[str, Any]] = []
    for idx, r in enumerate(recs):
        p_nls = r["premises-NL"]
        p_fols = r["premises-FOL"]
        out.append({
            "id": f"dev_{idx:03d}",
            "premises_nl": p_nls,
            "premises_fol": p_fols,
            "user": format_user_prompt(p_nls, qtype="PREMISES_ONLY"),
        })
    return out


def main() -> None:
    guard = DevLeakageGuard(jaccard_thresh=0.75)
    rng = random.Random(42)

    by_sc = build_t3_t4b_items(guard)
    sc_ids = sorted(by_sc.keys())
    rng.shuffle(sc_ids)
    n_val_sc = max(14, len(sc_ids) // 10)
    val_sc_ids = set(sc_ids[:n_val_sc])

    train_items: List[Dict[str, Any]] = []
    val_items: List[Dict[str, Any]] = []

    for sid in sc_ids:
        if sid in val_sc_ids:
            val_items.extend(by_sc[sid])
        else:
            train_items.extend(by_sc[sid])

    exact_t4a = build_exact_t4a_items(guard)
    prem_only = build_premises_only_items(guard)
    rng.shuffle(prem_only)
    val_items.extend(prem_only[:20])
    train_items.extend(prem_only[20:])
    train_items.extend(exact_t4a)

    rng.shuffle(train_items)
    rng.shuffle(val_items)

    def _write_chat_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                rec = {
                    "id": r["id"],
                    "source": r["source"],
                    "qtype": r["qtype"],
                    "messages": [
                        {"role": "system", "content": WHOLE_SYSTEM_PROMPT},
                        {"role": "user", "content": r["user"]},
                        {"role": "assistant", "content": r["assistant"]},
                    ],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    _write_chat_jsonl(PROCESSED_DIR / "qwen_whole_train.jsonl", train_items)
    _write_chat_jsonl(PROCESSED_DIR / "qwen_whole_val.jsonl", val_items)

    dev_whole = build_dev_100_whole_eval()
    with (PROCESSED_DIR / "dev_100_whole_eval.jsonl").open("w", encoding="utf-8") as f:
        for r in dev_whole:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "train_total": len(train_items),
        "train_by_source": dict(Counter(r["source"] for r in train_items)),
        "train_by_qtype": dict(Counter(r["qtype"] for r in train_items)),
        "val_total": len(val_items),
        "val_by_qtype": dict(Counter(r["qtype"] for r in val_items)),
        "dev_100_whole_records": len(dev_whole),
        "dev_100_total_premises": sum(len(r["premises_fol"]) for r in dev_whole),
    }
    (PROCESSED_DIR / "qwen_whole_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("=== QWEN3-4B WHOLE-PROBLEM FOL DATASET SUMMARY ($0 API) ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
