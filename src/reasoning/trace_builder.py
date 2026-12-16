"""
Phase 2 Reasoning Trace & Explanation Builders (4 configurations):
  A. `pure_nl_cot`         : SLM/LLM generates trace & explanation from NL only.
  B. `symbolic_trace`      : Symbolic Derivation HashMap (LogicTree/SymBa-style) -> LLM verbalization.
  C. `joint_nl_fol_cot`    : SymbCoT-style joint NL + FOL trace & explanation.
  D. `verified_refinement` : C + FoVer Z3 step verification + Explanation-Refiner loop.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence

from verifier.fover_verifier import verify_step, verify_trace


def _extract_json(raw: str) -> Dict[str, Any]:
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {"steps": [], "explanation": raw.strip()}


def run_pure_nl_cot(
    llm_backend: Any,
    premises_nl: Sequence[str],
    selected_indices: Sequence[int],
    query: str,
    predicted_answer: str,
) -> Dict[str, Any]:
    prem_txt = "\n".join(f"P{i}: {premises_nl[i]}" for i in selected_indices)
    sys_p = (
        "You are an explainable logical reasoning assistant. Given numbered premises, a question, and the predicted answer, "
        "produce a step-by-step reasoning trace and a concise, faithful explanation.\n"
        "Return ONLY valid JSON:\n"
        "{\"steps\": [{\"step_id\": \"D1\", \"sources\": [\"P0\", \"P1\"], \"conclusion_nl\": \"...\"}], \"explanation\": \"...\"}"
    )
    usr_p = f"Selected Premises:\n{prem_txt}\n\nQuestion: {query}\nPredicted Answer: {predicted_answer}"
    raw = llm_backend.generate(
        [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
        max_new_tokens=512,
        temperature=0.0,
    )
    obj = _extract_json(raw)
    return {
        "method": "A_pure_nl_cot",
        "steps": obj.get("steps", []),
        "explanation": str(obj.get("explanation", "")).strip(),
    }


def build_symbolic_derivation_trace(
    premises_fol: Sequence[str],
    selected_indices: Sequence[int],
    max_steps: int = 8,
) -> List[Dict[str, Any]]:
    """
    Lightweight symbolic forward-chaining Derivation HashMap (`D1 <- [P1, P2]`)
    over grounded facts & single-variable universal implications `∀x (A(x) -> B(x))`.
    """
    facts: Dict[str, str] = {}
    rules: List[tuple[str, str, str]] = []  # (pid, antecedent, consequent)
    var_imply_re = re.compile(r"^∀\s*([A-Za-z_]\w*)\s*\((.+?)\s*→\s*(.+)\)$")

    for i in selected_indices:
        pid = f"P{i}"
        f = premises_fol[i].strip()
        m = var_imply_re.match(f)
        if m:
            rules.append((pid, m.group(2).strip(), m.group(3).strip()))
        else:
            facts[pid] = f

    steps: List[Dict[str, Any]] = []
    # Extract ground constants from facts
    consts = set()
    for f in facts.values():
        consts.update(re.findall(r"\(([A-Za-z_][A-Za-z0-9_]*)\)", f))

    derived_formulas = set(facts.values())
    step_num = 0
    changed = True
    while changed and step_num < max_steps:
        changed = False
        for pid, ant, cons in rules:
            for c in sorted(consts):
                ant_g = re.sub(r"\b[x-z]\b", c, ant)
                cons_g = re.sub(r"\b[x-z]\b", c, cons)
                if cons_g in derived_formulas:
                    continue
                # Find matching accepted facts supporting ant_g via Z3 verify_step
                cand_srcs = [fid for fid, ff in facts.items() if c in ff]
                if not cand_srcs:
                    continue
                res = verify_step([facts[s] for s in cand_srcs] + [premises_fol[int(pid[1:])]], cons_g, timeout_ms=1000)
                if res["status"] == "VALID":
                    step_num += 1
                    sid = f"D{step_num}"
                    srcs = sorted(set(cand_srcs + [pid]))
                    steps.append({
                        "step_id": sid,
                        "sources": srcs,
                        "conclusion_fol": cons_g,
                        "conclusion_nl": cons_g,
                    })
                    facts[sid] = cons_g
                    derived_formulas.add(cons_g)
                    changed = True
                    break
            if step_num >= max_steps:
                break
    return steps


def run_symbolic_trace(
    llm_backend: Any,
    premises_nl: Sequence[str],
    premises_fol: Sequence[str],
    selected_indices: Sequence[int],
    query: str,
    predicted_answer: str,
) -> Dict[str, Any]:
    steps = build_symbolic_derivation_trace(premises_fol, selected_indices)
    if llm_backend is None:
        exp = " ".join(f"{st['step_id']} ({', '.join(st['sources'])}) -> {st['conclusion_fol']}." for st in steps)
        return {"method": "B_symbolic_trace", "steps": steps, "explanation": exp}

    prem_txt = "\n".join(f"P{i}: {premises_nl[i]}" for i in selected_indices)
    trace_txt = "\n".join(
        f"{st['step_id']}: from {st['sources']} deduce {st['conclusion_fol']}" for st in steps
    ) or "No intermediate symbolic rule chain derived; cite selected premises directly."
    sys_p = (
        "You are a faithful verbalizer. Convert the provided symbolic proof trace into a clear, "
        "natural-language explanation citing the exact premise IDs (e.g., Premise 1, P0). "
        "Do NOT invent any facts outside the given premises and trace."
    )
    usr_p = (
        f"Premises:\n{prem_txt}\n\nSymbolic Trace:\n{trace_txt}\n\n"
        f"Question: {query}\nPredicted Answer: {predicted_answer}\nExplanation:"
    )
    exp = llm_backend.generate(
        [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
        max_new_tokens=300,
        temperature=0.0,
    )
    return {"method": "B_symbolic_trace", "steps": steps, "explanation": exp.strip()}


def run_joint_nl_fol_cot(
    llm_backend: Any,
    premises_nl: Sequence[str],
    premises_fol: Sequence[str],
    selected_indices: Sequence[int],
    query: str,
    predicted_answer: str,
) -> Dict[str, Any]:
    prem_txt = "\n".join(
        f"P{i}:\n  NL : {premises_nl[i]}\n  FOL: {premises_fol[i]}" for i in selected_indices
    )
    sys_p = (
        "You are a neuro-symbolic reasoning assistant (SymbCoT). Given paired NL & FOL premises, a question, and the predicted answer, "
        "construct a step-by-step trace where each step cites source IDs (`P0`, `D1`, ...) and states both the FOL conclusion and NL conclusion, "
        "followed by a concise NL explanation.\n"
        "Return ONLY valid JSON:\n"
        "{\"steps\": [{\"step_id\": \"D1\", \"sources\": [\"P0\", \"P1\"], \"conclusion_fol\": \"...\", \"conclusion_nl\": \"...\"}], \"explanation\": \"...\"}"
    )
    usr_p = f"Paired Premises:\n{prem_txt}\n\nQuestion: {query}\nPredicted Answer: {predicted_answer}"
    raw = llm_backend.generate(
        [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
        max_new_tokens=640,
        temperature=0.0,
    )
    obj = _extract_json(raw)
    return {
        "method": "C_joint_nl_fol_cot",
        "steps": obj.get("steps", []),
        "explanation": str(obj.get("explanation", "")).strip(),
    }


def run_verified_refinement(
    llm_backend: Any,
    premises_nl: Sequence[str],
    premises_fol: Sequence[str],
    selected_indices: Sequence[int],
    query: str,
    predicted_answer: str,
    max_iters: int = 2,
) -> Dict[str, Any]:
    cur = run_joint_nl_fol_cot(
        llm_backend, premises_nl, premises_fol, selected_indices, query, predicted_answer
    )
    ver = verify_trace(cur["steps"], premises_fol, gold_premises_used=selected_indices)

    for _ in range(max_iters):
        if ver["proof_validity"] == 1.0 or not ver["errors"]:
            break
        err_txt = "\n".join(f"- {e}" for e in ver["errors"])
        prem_txt = "\n".join(
            f"P{i}: {premises_nl[i]} | FOL: {premises_fol[i]}" for i in selected_indices
        )
        sys_p = (
            "You are an Explanation-Refiner. A formal Z3 verifier found logical errors in your reasoning trace. "
            "Fix ONLY the invalid steps using strictly the provided premises (do NOT add outside knowledge). "
            "Return ONLY valid JSON with `steps` and `explanation`."
        )
        usr_p = (
            f"Premises:\n{prem_txt}\n\nQuestion: {query}\nPredicted Answer: {predicted_answer}\n\n"
            f"Previous JSON:\n{json.dumps({'steps': cur['steps'], 'explanation': cur['explanation']}, ensure_ascii=False)}\n\n"
            f"Z3 Verifier Errors:\n{err_txt}"
        )
        raw = llm_backend.generate(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            max_new_tokens=640,
            temperature=0.0,
        )
        cur = _extract_json(raw)
        ver = verify_trace(cur.get("steps", []), premises_fol, gold_premises_used=selected_indices)

    return {
        "method": "D_verified_refinement",
        "steps": cur.get("steps", []),
        "explanation": str(cur.get("explanation", "")).strip(),
        "verification": ver,
    }
