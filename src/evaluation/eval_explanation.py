"""
Evaluation suite for Phần 2: Reasoning Trace & Explanation Quality.
Computes:
  - Step-wise Logical Validity (%) via FoVer Z3 verifier
  - Proof Validity Rate (%)
  - Premise Coverage (%)
  - BERTScore F1 (%) (with token-F1 fallback if bert-score is unavailable)
  - Optional LLM-as-a-Judge (Faithfulness, Completeness, Coherence, Answer Consistency)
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
from typing import Any, Dict, List, Sequence

from verifier.fover_verifier import verify_trace


def _token_f1(pred: str, ref: str) -> float:
    pt = re.findall(r"[a-z0-9]+", pred.lower())
    rt = re.findall(r"[a-z0-9]+", ref.lower())
    if not pt or not rt:
        return 0.0
    common = sum((Counter(pt) & Counter(rt)).values())
    if common == 0:
        return 0.0
    p = common / len(pt)
    r = common / len(rt)
    return 2 * p * r / (p + r)


def compute_bertscore_f1(preds: Sequence[str], refs: Sequence[str]) -> List[float]:
    try:
        from bert_score import score as bert_score_fn

        _, _, f1 = bert_score_fn(list(preds), list(refs), lang="en", verbose=False)
        return [float(x) for x in f1]
    except Exception:
        return [_token_f1(p, r) for p, r in zip(preds, refs)]


def judge_explanation_with_llm(
    llm_backend: Any,
    premises_nl: Sequence[str],
    question: str,
    gold_answer: str,
    pred_answer: str,
    explanation: str,
) -> Dict[str, float]:
    prem_txt = "\n".join(f"P{i}: {p}" for i, p in enumerate(premises_nl))
    sys_p = (
        "You are an impartial judge evaluating a logical QA explanation on 4 criteria (scale 1-5 each):\n"
        "- faithfulness: strictly grounded in premises, no hallucinated assumptions\n"
        "- completeness: covers all necessary steps to reach the conclusion\n"
        "- coherence: clear, well-organized, easy to follow\n"
        "- answer_consistency: explanation aligns with the predicted answer\n"
        "Return ONLY JSON: {\"faithfulness\": int, \"completeness\": int, \"coherence\": int, \"answer_consistency\": int}."
    )
    usr_p = (
        f"Premises:\n{prem_txt}\n\nQuestion: {question}\n"
        f"Gold Answer: {gold_answer} | Predicted Answer: {pred_answer}\n\n"
        f"Explanation:\n{explanation}"
    )
    raw = llm_backend.generate(
        [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
        max_new_tokens=128,
        temperature=0.0,
    )
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            vals = {
                k: float(obj.get(k, 0))
                for k in ("faithfulness", "completeness", "coherence", "answer_consistency")
            }
            vals["judge_avg"] = sum(vals.values()) / 4.0
            return vals
        except Exception:
            pass
    return {"faithfulness": 0.0, "completeness": 0.0, "coherence": 0.0, "answer_consistency": 0.0, "judge_avg": 0.0}


def evaluate_explanations(
    method_name: str,
    samples: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Each item in `samples` has:
      steps, explanation, kb_fols, gold_premises_used, gold_explanation
    """
    step_vals, proof_vals, cov_vals = [], [], []
    preds, refs = [], []

    for s in samples:
        ver = s.get("verification") or verify_trace(
            s.get("steps", []), s["kb_fols"], gold_premises_used=s.get("gold_premises_used")
        )
        step_vals.append(ver["step_validity_rate"])
        proof_vals.append(ver["proof_validity"])
        cov_vals.append(ver["premise_coverage"])
        preds.append(s.get("explanation", ""))
        refs.append(s.get("gold_explanation", ""))

    bscores = compute_bertscore_f1(preds, refs) if preds else []
    n = max(1, len(samples))
    return {
        "method": method_name,
        "num_samples": len(samples),
        "step_validity": round(100.0 * sum(step_vals) / n, 2),
        "proof_validity": round(100.0 * sum(proof_vals) / n, 2),
        "premise_coverage": round(100.0 * sum(cov_vals) / n, 2),
        "bertscore_f1": round(100.0 * sum(bscores) / max(1, len(bscores)), 2),
    }
