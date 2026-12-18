"""
Run CPU-only baselines (no GPU/LLM required) and save standardized outputs
under `logs/` and `outputs/`.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import json
import time

from evaluation.eval_explanation import evaluate_explanations
from evaluation.eval_premise_selection import summarize_predictions
from premise_selection import select_nl_guided
from reasoning import build_symbolic_derivation_trace
from reporting import generate_all_reports
from verifier import verify_trace


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_premise_local() -> None:
    data_dir = ROOT / "data" / "processed"

    # 1. dev_100 (200 questions)
    dev_records = json.loads((data_dir / "dev_100_records.json").read_text(encoding="utf-8"))
    dev_rows = []
    for r_idx, r in enumerate(dev_records):
        for q_idx, (q, ans, g_idx) in enumerate(zip(r["questions"], r["answers"], r["idx"])):
            t0 = time.time()
            pred_idx = select_nl_guided(r["premises-NL"], q)
            dev_rows.append({
                "query_id": f"dev_{r_idx:03d}_q{q_idx}",
                "correct": False,
                "pred_premises": pred_idx,
                "gold_premises": [i - 1 for i in g_idx],
                "latency_s": round(time.time() - t0, 4),
            })

    dev_dir = ROOT / "logs" / "premise_selection" / "dev100"
    write_jsonl(dev_dir / "nl_guided.jsonl", dev_rows)
    dev_sum = [summarize_predictions("NL-guided (TF-IDF + Entity)", dev_rows)]
    (dev_dir / "summary.json").write_text(json.dumps(dev_sum, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Premise dev100:", dev_sum)

    # 2. test_type1_50 (50 questions)
    test_items = json.loads((data_dir / "test_type1_50.json").read_text(encoding="utf-8"))
    test_rows = []
    for item in test_items:
        t0 = time.time()
        pred_idx = select_nl_guided(item["premises"], item["query"], item.get("options"))
        test_rows.append({
            "query_id": item["query_id"],
            "correct": False,
            "pred_premises": pred_idx,
            "gold_premises": item["gold_premises_used"],
            "latency_s": round(time.time() - t0, 4),
        })

    test_dir = ROOT / "logs" / "premise_selection" / "test50"
    write_jsonl(test_dir / "nl_guided.jsonl", test_rows)
    test_sum = [summarize_predictions("NL-guided (TF-IDF + Entity)", test_rows)]
    (test_dir / "summary.json").write_text(json.dumps(test_sum, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Premise test50:", test_sum)


def run_symbolic_trace_local() -> None:
    data_dir = ROOT / "data" / "processed"
    dev_records = json.loads((data_dir / "dev_100_records.json").read_text(encoding="utf-8"))

    samples = []
    for r_idx, r in enumerate(dev_records):
        gold_0idx = [i - 1 for i in r["idx"][0]]
        t0 = time.time()
        steps = build_symbolic_derivation_trace(r["premises-FOL"], gold_0idx)
        ver = verify_trace(steps, r["premises-FOL"], gold_premises_used=gold_0idx)
        exp = " ".join(
            f"{st['step_id']} ({', '.join(st['sources'])}) -> {st['conclusion_fol']}."
            for st in steps
        )
        samples.append({
            "query_id": f"dev_{r_idx:03d}_q0",
            "method": "B_symbolic_trace",
            "steps": steps,
            "explanation": exp,
            "kb_fols": r["premises-FOL"],
            "gold_premises_used": gold_0idx,
            "gold_explanation": r["explanation"][0],
            "verification": ver,
            "latency_s": round(time.time() - t0, 4),
        })

    exp_dir = ROOT / "logs" / "explanation" / "dev100"
    write_jsonl(exp_dir / "B_symbolic_trace.jsonl", samples)
    exp_sum = [evaluate_explanations("B. Symbolic Trace (No-LLM)", samples)]
    (exp_dir / "summary.json").write_text(json.dumps(exp_sum, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Explanation dev100:", exp_sum)


if __name__ == "__main__":
    run_premise_local()
    run_symbolic_trace_local()
    generate_all_reports(ROOT)
