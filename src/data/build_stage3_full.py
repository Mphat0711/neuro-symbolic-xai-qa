"""
Merge verified Stage 3 Question-to-FOL sources (T4a Z3-Verified + T4b Multi-Domain Self-QA)
with Stage 2 Premise Replay into:
  - `data/processed/stage3_train.jsonl` (~56% Question / 44% Premise Replay, 2x lexicon-shuffled Q views)
  - `data/processed/stage3_val.jsonl`   (balanced held-out T4b Question val + Premise val for best-epoch selection)
  - `data/processed/dev_100_questions_eval.json` (clean 105 YNU + 30 MCQ = 135 real dev_100 questions, 0 corrupted MCQs)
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

from data.anti_leakage import DevLeakageGuard, normalize_text
from augment.stage3_question_aug import extract_kb_lexicon, norm_ynu_gold, parse_mcq_text
from logic.fol_parser import parse_and_canonicalize
from logic.z3_solver import validate_question_target

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
AUG_DIR = PROJECT_ROOT / "data" / "augmented"


def format_q_input(
    task: str,
    preds: Dict[str, int],
    consts: List[str],
    rng: random.Random | None = None,
    question: str = "",
    stem: str = "",
    option: str = "",
) -> str:
    pred_items = [f"{p}/{a}" for p, a in preds.items()]
    const_items = list(consts)
    if rng is not None:
        rng.shuffle(pred_items)
        rng.shuffle(const_items)
    else:
        pred_items.sort()
        const_items.sort()
    pred_str = ", ".join(pred_items) if pred_items else "none"
    const_str = ", ".join(const_items) if const_items else "none"

    if task == "translate_yn":
        return f"translate_yn: [PRED] {pred_str} [CONST] {const_str} [Q] {question}"
    if task == "translate_mcq_opt":
        return f"translate_mcq_opt: [PRED] {pred_str} [CONST] {const_str} [STEM] {stem} [OPT] {option}"
    if task == "translate_open":
        return f"translate_open: [PRED] {pred_str} [CONST] {const_str} [Q] {question}"
    raise ValueError(f"Unknown task: {task}")


def load_verified_q_records(
    path: Path,
    guard: DevLeakageGuard,
) -> List[Tuple[str, List[Dict[str, Any]]]]:
    """Return list of (record_id, verified_raw_pair_dicts)."""
    out: List[Tuple[str, List[Dict[str, Any]]]] = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        valid_ps = []
        for p in obj.get("pairs", []):
            task = p["task"]
            tgt = p["target"].strip()
            kind = "ynu" if task == "translate_yn" else ("mcq_opt" if task == "translate_mcq_opt" else "open")
            ok_v, can_tgt, _ = validate_question_target(tgt, kind=kind)
            if not ok_v or not can_tgt:
                continue
            nl_check = p.get("question") or p.get("option") or ""
            if can_tgt != "UNFORMALIZABLE":
                ok_l, _ = guard.check_pair(nl_check, can_tgt)
                if not ok_l:
                    continue
            p_clean = dict(p)
            p_clean["target"] = can_tgt
            valid_ps.append(p_clean)
        if valid_ps:
            out.append((str(obj.get("id", "")), valid_ps))
    return out


def expand_q_records_to_rows(
    recs: List[Tuple[str, List[Dict[str, Any]]]],
    rng: random.Random | None,
    views: int = 1,
) -> Tuple[List[Dict[str, str]], Counter]:
    rows: List[Dict[str, str]] = []
    st = Counter()
    for _, pairs in recs:
        for _ in range(views):
            for p in pairs:
                inp = format_q_input(
                    task=p["task"],
                    preds=p.get("preds", {}),
                    consts=p.get("consts", []),
                    rng=rng,
                    question=p.get("question", ""),
                    stem=p.get("stem", ""),
                    option=p.get("option", ""),
                )
                rows.append({"input": inp, "target": p["target"]})
                st[p["task"]] += 1
    return rows, st


def sample_stage2_replay(n_exact: int, n_general: int, rng: random.Random) -> List[Dict[str, str]]:
    s2_path = PROCESSED_DIR / "stage2_train.jsonl"
    if not s2_path.exists():
        return []
    exact_rows, gen_rows = [], []
    for line in s2_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["input"].startswith("translate_exact:"):
            exact_rows.append(r)
        else:
            gen_rows.append(r)
    return rng.sample(exact_rows, min(n_exact, len(exact_rows))) + rng.sample(gen_rows, min(n_general, len(gen_rows)))


def build_dev_100_questions_eval() -> Dict[str, Any]:
    """Export all clean dev_100 YNU & MCQ questions (strictly excluding corrupted MCQs with non-A/B/C/D answers)."""
    recs = json.loads((PROCESSED_DIR / "dev_100_records.json").read_text(encoding="utf-8"))
    eval_items: List[Dict[str, Any]] = []
    counts = Counter()

    for ri, r in enumerate(recs):
        kb_fols = []
        for f in r.get("premises-FOL", []):
            a = parse_and_canonicalize(f)
            if a.valid:
                kb_fols.append(a.canonical or f)
        preds, consts = extract_kb_lexicon(kb_fols)

        for qi, (q, ans) in enumerate(zip(r.get("questions", []), r.get("answers", []))):
            q_str = q.strip()
            stem, opts = parse_mcq_text(q_str)
            al = str(ans).strip().upper()
            has_mcq_layout = (len(opts) >= 2) or ("\nA." in q_str) or ("\nA)" in q_str)

            if has_mcq_layout:
                if len(opts) == 4 and al in ("A", "B", "C", "D"):
                    eval_items.append({
                        "id": f"dev_{ri:03d}_q{qi}",
                        "type": "MCQ",
                        "kb_fols": kb_fols,
                        "preds": preds,
                        "consts": sorted(consts),
                        "stem": stem,
                        "options": opts,
                        "gold": al,
                    })
                    counts["MCQ"] += 1
                else:
                    counts["skipped_corrupted_mcq"] += 1
            else:
                yn = norm_ynu_gold(ans)
                if yn is not None:
                    eval_items.append({
                        "id": f"dev_{ri:03d}_q{qi}",
                        "type": "YNU",
                        "kb_fols": kb_fols,
                        "preds": preds,
                        "consts": sorted(consts),
                        "question": q_str,
                        "gold": yn,
                    })
                    counts["YNU"] += 1

    out_path = PROCESSED_DIR / "dev_100_questions_eval.json"
    out_path.write_text(json.dumps(eval_items, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"total": len(eval_items), "counts": dict(counts), "path": str(out_path)}


def main() -> None:
    guard = DevLeakageGuard(jaccard_thresh=0.75)
    rng = random.Random(42)

    t4a_recs = load_verified_q_records(AUG_DIR / "s3_t4a_z3_verified.jsonl", guard)
    t4b_recs = load_verified_q_records(AUG_DIR / "s3_t4b_selfqa_verified.jsonl", guard)

    # Hold out 10% of T4b scenarios (17 scenarios, ~90 Q pairs) for Stage 3 validation
    t4b_shuffled = list(t4b_recs)
    rng.shuffle(t4b_shuffled)
    n_val_sc = max(12, len(t4b_shuffled) // 10)
    t4b_val_recs = t4b_shuffled[:n_val_sc]
    t4b_train_recs = t4b_shuffled[n_val_sc:]

    # 2x lexicon-shuffled views for Question-to-FOL training (~56% Question / 44% Premise)
    t4a_rows, st_a = expand_q_records_to_rows(t4a_recs, rng=rng, views=2)
    t4b_train_rows, st_b_tr = expand_q_records_to_rows(t4b_train_recs, rng=rng, views=2)
    t4b_val_rows, st_b_va = expand_q_records_to_rows(t4b_val_recs, rng=None, views=1)

    replay_rows = sample_stage2_replay(n_exact=1050, n_general=350, rng=rng)

    combined = t4a_rows + t4b_train_rows + replay_rows
    seen: Set[Tuple[str, str]] = set()
    final_train: List[Dict[str, str]] = []
    for row in combined:
        key = (normalize_text(row["input"]), row["target"].strip())
        if key not in seen:
            seen.add(key)
            final_train.append(row)
    rng.shuffle(final_train)

    # Build balanced stage3_val.jsonl (~90 held-out Q pairs + 90 dev_100 premise pairs)
    dev_prem_rows = [
        json.loads(l)
        for l in (PROCESSED_DIR / "dev_100_seq_eval.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    val_prem_sample = rng.sample(dev_prem_rows, min(len(t4b_val_rows), len(dev_prem_rows)))
    final_val = t4b_val_rows + val_prem_sample
    rng.shuffle(final_val)

    train_path = PROCESSED_DIR / "stage3_train.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for row in final_train:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    val_path = PROCESSED_DIR / "stage3_val.jsonl"
    with val_path.open("w", encoding="utf-8") as f:
        for row in final_val:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    prefix_train = Counter(r["input"].split()[0] for r in final_train)
    prefix_val = Counter(r["input"].split()[0] for r in final_val)
    dev_q_info = build_dev_100_questions_eval()

    summary = {
        "t4a_train_views": dict(st_a),
        "t4b_train_views": dict(st_b_tr),
        "t4b_val_heldout": dict(st_b_va),
        "stage2_replay_pairs": len(replay_rows),
        "total_stage3_train_pairs": len(final_train),
        "train_prefix_distribution": dict(prefix_train),
        "total_stage3_val_pairs": len(final_val),
        "val_prefix_distribution": dict(prefix_val),
        "dev_100_questions_eval": dev_q_info,
    }
    (PROCESSED_DIR / "stage3_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("=== STAGE 3 UPDATED DATASET SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
