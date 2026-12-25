"""
Evaluation suite for Phase 2B: Reasoning Trace & Explanation Quality.
Computes:
  - Step-wise Logical Validity (%) via FoVer Z3 verifier
  - Proof Validity Rate (%)
  - Premise Coverage (%)
  - BERTScore F1 (%) (with token-F1 fallback if bert-score is unavailable)
  - Cost tracking: avg_llm_calls, avg_latency_sec
  - Standardized LLM-as-a-Judge (anchored 1-5 rubric + CoT rationale + pairwise A/B)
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
) -> Dict[str, Any]:
    """
    Pointwise blind LLM-as-a-Judge with anchored 1-5 rubric and CoT rationale.
    """
    prem_txt = "\n".join(f"P{i}: {p}" for i, p in enumerate(premises_nl))
    sys_p = (
        "You are an impartial logical QA evaluator. Score the explanation on 4 criteria (integer 1-5 each) using the rubric below.\n"
        "First write a brief `rationale` (1-2 sentences) noting any hallucinated assumptions, skipped steps, or contradictions, then output the scores.\n\n"
        "Rubric:\n"
        "- faithfulness: 5=strictly grounded in P_i with 0 outside assumptions; 3=mostly grounded with 1 minor implicit link; 1=hallucinates facts or contradicts premises.\n"
        "- completeness: 5=all intermediate steps present (or states missing condition for Unknown); 3=misses 1 intermediate link; 1=jumps straight to answer.\n"
        "- coherence: 5=clear, well-ordered, natural flow; 3=understandable but choppy/repetitive; 1=disorganized or self-contradictory.\n"
        "- answer_consistency: 5=reasoning directly supports Predicted Answer; 3=ambiguous link to Predicted Answer; 1=explanation contradicts Predicted Answer.\n\n"
        "Return ONLY valid JSON: "
        "{\"rationale\": \"...\", \"faithfulness\": int, \"completeness\": int, \"coherence\": int, \"answer_consistency\": int}."
    )
    usr_p = (
        f"Premises:\n{prem_txt}\n\nQuestion: {question}\n"
        f"Gold Answer: {gold_answer} | Predicted Answer: {pred_answer}\n\n"
        f"Explanation:\n{explanation}"
    )
    raw = llm_backend.generate(
        [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
        max_new_tokens=220,
        temperature=0.0,
    )
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            scores: Dict[str, Any] = {
                k: float(obj.get(k, 0))
                for k in ("faithfulness", "completeness", "coherence", "answer_consistency")
            }
            scores["judge_avg"] = sum(scores.values()) / 4.0
            scores["rationale"] = str(obj.get("rationale", "")).strip()
            return scores
        except Exception:
            pass
    return {
        "faithfulness": 0.0,
        "completeness": 0.0,
        "coherence": 0.0,
        "answer_consistency": 0.0,
        "judge_avg": 0.0,
        "rationale": "",
    }


def judge_pairwise_with_llm(
    llm_backend: Any,
    premises_nl: Sequence[str],
    question: str,
    gold_answer: str,
    exp_a: str,
    exp_b: str,
) -> str:
    """
    2-pass position-swapped pairwise comparison (`A`, `B`, or `TIE`) to eliminate position bias.
    """
    prem_txt = "\n".join(f"P{i}: {p}" for i, p in enumerate(premises_nl))
    sys_p = (
        "You are an impartial logical QA judge. Compare Candidate 1 and Candidate 2 on faithfulness to the premises, "
        "logical completeness, and clarity. Return ONLY JSON: {\"winner\": \"1\" | \"2\" | \"TIE\", \"reason\": \"...\"}."
    )

    def _ask(c1: str, c2: str) -> str:
        usr_p = (
            f"Premises:\n{prem_txt}\n\nQuestion: {question}\nGold Answer: {gold_answer}\n\n"
            f"Candidate 1:\n{c1}\n\nCandidate 2:\n{c2}"
        )
        raw = llm_backend.generate(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            max_new_tokens=128,
            temperature=0.0,
        )
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if m:
            try:
                return str(json.loads(m.group(0)).get("winner", "TIE")).strip().upper()
            except Exception:
                pass
        return "TIE"

    w1 = _ask(exp_a, exp_b)  # 1=A, 2=B
    w2 = _ask(exp_b, exp_a)  # 1=B, 2=A
    if w1 == "1" and w2 == "2":
        return "A"
    if w1 == "2" and w2 == "1":
        return "B"
    return "TIE"


def evaluate_explanations(
    method_name: str,
    samples: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Each item in `samples` has:
      steps, explanation, kb_fols, gold_premises_used, gold_explanation,
      and optional num_llm_calls, latency_sec.
    """
    step_vals, proof_vals, cov_vals = [], [], []
    preds, refs = [], []
    calls, latencies = [], []

    for s in samples:
        ver = s.get("verification") or verify_trace(
            s.get("steps", []), s["kb_fols"], gold_premises_used=s.get("gold_premises_used")
        )
        step_vals.append(ver["step_validity_rate"])
        proof_vals.append(ver["proof_validity"])
        cov_vals.append(ver["premise_coverage"])
        preds.append(s.get("explanation", ""))
        refs.append(s.get("gold_explanation", ""))
        if "num_llm_calls" in s:
            calls.append(float(s["num_llm_calls"]))
        if "latency_sec" in s:
            latencies.append(float(s["latency_sec"]))

    bscores = compute_bertscore_f1(preds, refs) if preds else []
    n = max(1, len(samples))
    out: Dict[str, Any] = {
        "method": method_name,
        "num_samples": len(samples),
        "step_validity": round(100.0 * sum(step_vals) / n, 2),
        "proof_validity": round(100.0 * sum(proof_vals) / n, 2),
        "premise_coverage": round(100.0 * sum(cov_vals) / n, 2),
        "bertscore_f1": round(100.0 * sum(bscores) / max(1, len(bscores)), 2),
    }
    if calls:
        out["avg_llm_calls"] = round(sum(calls) / len(calls), 2)
    if latencies:
        out["avg_latency_sec"] = round(sum(latencies) / len(latencies), 2)
    return out
