"""
Evaluation suite for Phần 1: Supporting Premise Selection.
Computes:
  - Answer Accuracy (%)
  - Supporting Premise Precision, Recall, F1 (%)
  - Exact Set Match (%)
  - EXACT* = 0.5 * Accuracy + 0.5 * Premise_F1

Outputs JSON summary to `logs/premise_selection/<dataset>_summary.json`
so `src/reporting/make_tables_figures.py` can generate tables & charts automatically.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = str(_Path(__file__).resolve().parent.parent)
if _SRC_ROOT not in _sys.path:
    _sys.path.insert(0, _SRC_ROOT)

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from premise_selection import select_nl_guided


def compute_prf1(pred_idx: Sequence[int], gold_idx: Sequence[int]) -> Tuple[float, float, float, float]:
    ps, gs = set(pred_idx), set(gold_idx)
    if not ps and not gs:
        return 1.0, 1.0, 1.0, 1.0
    if not ps or not gs:
        return 0.0, 0.0, 0.0, 0.0
    inter = len(ps & gs)
    p = inter / len(ps)
    r = inter / len(gs)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    em = 1.0 if ps == gs else 0.0
    return p, r, f1, em


def summarize_predictions(method_name: str, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(records))
    acc_sum = sum(1.0 for r in records if r.get("correct"))
    p_sum = r_sum = f1_sum = em_sum = 0.0
    for rec in records:
        p, r, f1, em = compute_prf1(rec["pred_premises"], rec["gold_premises"])
        p_sum += p
        r_sum += r
        f1_sum += f1
        em_sum += em

    acc = 100.0 * acc_sum / n
    prec = 100.0 * p_sum / n
    rec = 100.0 * r_sum / n
    f1 = 100.0 * f1_sum / n
    em = 100.0 * em_sum / n
    return {
        "method": method_name,
        "num_samples": len(records),
        "answer_acc": round(acc, 2),
        "premise_precision": round(prec, 2),
        "premise_recall": round(rec, 2),
        "premise_f1": round(f1, 2),
        "premise_em": round(em, 2),
        "exact_star": round(0.5 * acc + 0.5 * f1, 2),
    }


def eval_nl_guided_on_test50(data_path: Path) -> Dict[str, Any]:
    items = json.loads(data_path.read_text(encoding="utf-8"))
    recs = []
    for item in items:
        pred_idx = select_nl_guided(item["premises"], item["query"], item.get("options"))
        recs.append({
            "query_id": item["query_id"],
            "correct": False,  # NL-guided is retrieval-only without solver/LLM answer
            "pred_premises": pred_idx,
            "gold_premises": item["gold_premises_used"],
        })
    return summarize_predictions("NL-guided (TF-IDF + Entity)", recs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="test_type1_50.json")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent.parent
    data_path = root / "data" / "processed" / args.dataset
    res = eval_nl_guided_on_test50(data_path)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
