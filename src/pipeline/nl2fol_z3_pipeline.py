"""
Unified Neuro-Symbolic NL-to-FOL + Z3 QA Pipeline (DS310.R11 — Spec v2.0 Complete).

Combines:
  1. Whole-Problem NL-to-FOL translation (`Qwen/Qwen3.5-4B` or `Qwen/Qwen3-4B` + QLoRA adapter)
     with identifier hyphen normalization and 1-step AST Self-Correction.
  2. Deterministic Z3 Symbolic Solving (`logic.z3_solver.Z3KBVerifier`) implementing Spec v2.0:
     - 0-ary propositional symbol normalization (`Prop` -> `Prop(__prop__)`)
     - Meta-ignorance `UNSTATED` premise guard (never asserted as `¬P`, cited when `Uncertain`)
     - Epistemic `Provable(φ)` wrapper for provability YNU queries & `not established` MCQ conjuncts
     - MCQ (5 universal criteria + `assume_fol` + Lazy Activation, partial-valid tolerant)
     - OPEN (`?x : φ(x)` for both Entity constants & unique Int/Real numeric solutions + `UNFORMALIZABLE`)
     - Automatic `premises_used` attribution via Z3 `unsat_core` (plus `UNSTATED` / lexical fallback on `Uncertain`)
  3. Graceful Neural Fallback using the same Qwen3.5-4B backbone when Z3 returns `fallback_needed`
     or when a numeric `"How many ...?"` query cannot be extracted symbolically.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_SRC_ROOT = str(_Path(__file__).resolve().parent.parent)
if _SRC_ROOT not in _sys.path:
    _sys.path.insert(0, _SRC_ROOT)

import argparse
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from data.build_whole_problem_fol import WHOLE_SYSTEM_PROMPT, format_user_prompt
from logic.fol_parser import parse_and_canonicalize
from logic.z3_solver import Z3KBVerifier, validate_question_target

# Spec v2.0 Section 3.1: Meta-ignorance premise detector ("No premise states whether/that...")
UNSTATED_PREMISE_RE = re.compile(
    r"\b(?:no premise states|not stated whether|not stated that|neither stated nor|unknown whether|no information (?:is )?given (?:on|about|whether))\b",
    re.I,
)

# Spec v2.0 Section 3.2: Epistemic provability query & MCQ conjunct detectors
EPISTEMIC_YNU_RE = re.compile(
    r"\b(?:guarantee|guarantees|establish|establishes|established|provable|does it follow|can we conclude|meet all requirements|satisfy (?:every|all) requirement)\b",
    re.I,
)
NOT_ESTABLISHED_OPT_RE = re.compile(
    r"\b(?:is not established|not established|is not guaranteed|not guaranteed|cannot be established|is undetermined|remains undetermined)\b",
    re.I,
)
HOW_MANY_RE = re.compile(r"^\s*how\s+(?:many|much)\b", re.I)
ZERO_ARY_PROP_RE = re.compile(r"^(¬?\s*)([A-Za-z][A-Za-z0-9_]*)$")


def normalize_entity_hyphens(text: str) -> str:
    """Normalize alphanumeric hyphenated IDs (e.g., `MedKit-7` -> `MedKit7`) so FOL lexer never parses `-` as minus."""
    return re.sub(r"\b([A-Za-z][A-Za-z0-9]*)-(\d+)\b", r"\1\2", text)


def normalize_zero_ary_fol(fol: str) -> str:
    """Convert bare 0-ary propositional symbols (e.g. `Needs3Volunteers`) into valid 1-ary `Needs3Volunteers(__prop__)`."""
    s = fol.strip()
    m = ZERO_ARY_PROP_RE.match(s)
    if m and s != "UNFORMALIZABLE":
        neg, name = m.group(1).strip(), m.group(2)
        return f"{neg}{name}(__prop__)"
    return s


def apply_not_established_provable(opt_nl: str, opt_fol: str) -> str:
    """
    If an MCQ option explicitly states '... but/though Y is not established' and the translated
    FOL is `A ∧ ¬B` (without `Provable`), upgrade `¬B` -> `¬Provable(B)` per Spec v2.0 Section 3.2.
    """
    if not NOT_ESTABLISHED_OPT_RE.search(opt_nl) or "Provable(" in opt_fol:
        return opt_fol
    # Split top-level conjunction `A ∧ ¬B` -> `A ∧ ¬Provable(B)`
    m = re.match(r"^(.+?)\s*∧\s*¬\s*(.+)$", opt_fol.strip())
    if m:
        left, right = m.group(1).strip(), m.group(2).strip()
        if right.startswith("(") and right.endswith(")"):
            right = right[1:-1].strip()
        return f"{left} ∧ ¬Provable({right})"
    return opt_fol


def parse_mcq_query(q_text: str) -> Tuple[str, Dict[str, str]]:
    lines = [l.strip() for l in q_text.strip().splitlines() if l.strip()]
    stem_lines: List[str] = []
    opts: Dict[str, str] = {}
    opt_re = re.compile(r"^([A-D])[\.\)]\s*(.+)$")
    for line in lines:
        m = opt_re.match(line)
        if m:
            opts[m.group(1)] = m.group(2).strip()
        elif not opts:
            stem_lines.append(line)
    return " ".join(stem_lines).strip(), opts


def _find_relevant_premises_for_uncertain(
    kb_clean: List[str],
    valid_map: List[int],
    query_fol: str,
    unstated_indices: List[int],
) -> List[int]:
    """When Z3 returns `Uncertain` (empty unsat_core), cite UNSTATED indices + premises sharing symbols with query."""
    cited = set(unstated_indices)
    q_a = parse_and_canonicalize(query_fol)
    q_preds = {p for p, _ in q_a.predicates} if q_a.valid else set()
    q_consts = set(q_a.constants) if q_a.valid else set()
    for kb_i, f in enumerate(kb_clean):
        a = parse_and_canonicalize(f)
        if not a.valid:
            continue
        f_preds = {p for p, _ in a.predicates}
        if (f_preds & q_preds) or (set(a.constants) & q_consts):
            cited.add(valid_map[kb_i])
    return sorted(cited)


def solve_from_fol_json(
    obj: Optional[Dict[str, Any]],
    qtype: str,
    num_premises: int,
    premises_nl: Optional[List[str]] = None,
    query_nl: str = "",
    options_nl: Optional[Dict[str, str]] = None,
    timeout_ms: int = 2000,
) -> Dict[str, Any]:
    """
    Deterministic Z3 execution stage (Spec v2.0 Complete):
    Takes the translated Whole-Problem FOL JSON (+ optional NL for UNSTATED / Provable guards)
    and produces the final `{answer, premises_used, status, ...}` contract.
    """
    raw_prems = obj.get("premises_fol", []) if isinstance(obj, dict) else []
    kb_clean: List[str] = []
    valid_map: List[int] = []
    unstated_indices: List[int] = []

    for idx in range(num_premises):
        # Spec v2.0 Section 3.1: Do NOT assert meta-ignorance ("No premise states whether...") as ¬P in Z3!
        if premises_nl and idx < len(premises_nl) and UNSTATED_PREMISE_RE.search(premises_nl[idx]):
            unstated_indices.append(idx)
            continue
        f = str(raw_prems[idx]).strip() if idx < len(raw_prems) else ""
        f_norm = normalize_zero_ary_fol(f)
        a = parse_and_canonicalize(f_norm)
        if a.valid and not a.unbound_vars and a.predicates:
            kb_clean.append(a.canonical or f_norm)
            valid_map.append(idx)

    verifier = Z3KBVerifier(kb_clean, timeout_ms=timeout_ms)
    base_out: Dict[str, Any] = {
        "qtype": qtype,
        "premises_fol": raw_prems,
        "valid_premises_count": len(kb_clean) + len(unstated_indices),
        "total_premises_count": num_premises,
        "unstated_indices": unstated_indices,
    }

    def _remap_core(core: List[int]) -> List[int]:
        return sorted({valid_map[i] for i in core if 0 <= i < len(valid_map)})

    if qtype == "YNU":
        qf = normalize_zero_ary_fol(str((obj or {}).get("query_fol", "")).strip())
        ok_q, can_q, _ = validate_question_target(qf, kind="ynu")
        if ok_q and can_q:
            # Spec v2.0 Section 3.2: Epistemic provability questions ("guarantee", "establish", "follow")
            is_epistemic = bool(query_nl and EPISTEMIC_YNU_RE.search(query_nl))
            eval_q = f"Provable({can_q})" if (is_epistemic and "Provable(" not in can_q) else can_q
            verdict, core = verifier.verify_ynu(eval_q)
            status = "z3_solved" if verdict in ("Yes", "No", "Uncertain") else "fallback_needed"
            if status == "z3_solved":
                remapped = _remap_core(core)
                if verdict == "Uncertain" or (verdict == "No" and not remapped):
                    remapped = _find_relevant_premises_for_uncertain(kb_clean, valid_map, can_q, unstated_indices)
                base_out.update({
                    "query_fol": eval_q,
                    "answer": verdict,
                    "premises_used": remapped,
                    "status": "z3_solved",
                })
                return base_out
        base_out.update({"query_fol": qf, "answer": None, "premises_used": [], "status": "fallback_needed"})
        return base_out

    if qtype == "MCQ":
        crit = str((obj or {}).get("criterion", "ENTAILED")).strip().upper()
        ass_raw = str((obj or {}).get("assume_fol", "NONE")).strip()
        ass_fol = None
        if ass_raw and ass_raw.upper() != "NONE":
            ok_a, can_a, _ = validate_question_target(normalize_zero_ary_fol(ass_raw), kind="ynu")
            if ok_a and can_a:
                ass_fol = can_a

        opt_raw = (obj or {}).get("options_fol") or {}
        opt_can: Dict[str, str] = {}
        for let in ("A", "B", "C", "D"):
            rf = normalize_zero_ary_fol(str(opt_raw.get(let, "")).strip())
            if options_nl and let in options_nl:
                rf = apply_not_established_provable(options_nl[let], rf)
            ok_o, can_o, _ = validate_question_target(rf, kind="mcq_opt")
            if ok_o and can_o:
                opt_can[let] = can_o

        # Evaluate all valid options (do not discard a valid unique ENTAILED option just because a distractor failed syntax!)
        z3_details: Dict[str, Tuple[str, List[int]]] = {}
        if opt_can:
            chosen, z3_details = verifier.verify_mcq(opt_can, criterion=crit, assume_fol=ass_fol)
            if chosen in ("A", "B", "C", "D"):
                _, core = z3_details[chosen]
                remapped = _remap_core(core)
                if unstated_indices and "Provable(" in opt_can[chosen]:
                    remapped = sorted(set(remapped) | set(unstated_indices))
                base_out.update({
                    "criterion": crit,
                    "options_fol": opt_can,
                    "z3_option_statuses": {k: v[0] for k, v in z3_details.items()},
                    "answer": chosen,
                    "premises_used": remapped,
                    "status": "z3_solved",
                })
                return base_out

        base_out.update({
            "criterion": crit,
            "options_fol": opt_can or opt_raw,
            "z3_option_statuses": {k: v[0] for k, v in z3_details.items()},
            "answer": None,
            "premises_used": [],
            "status": "fallback_needed",
        })
        return base_out

    # OPEN query
    qf = str((obj or {}).get("query_fol", "")).strip()
    ok_q, can_q, _ = validate_question_target(qf, kind="open")
    if ok_q and can_q == "UNFORMALIZABLE":
        base_out.update({"query_fol": "UNFORMALIZABLE", "answer": None, "premises_used": [], "status": "unformalizable_fallback"})
        return base_out
    if ok_q and can_q and can_q.startswith("?"):
        hits, core = verifier.verify_open(can_q)
        if hits:
            ans_str = ", ".join(hits)
            # Guard: if question asks "How many / How much ...?" but Z3 returned a non-numeric entity (e.g. Blue17), trigger fallback!
            if query_nl and HOW_MANY_RE.search(query_nl) and not re.fullmatch(r"\d+(?:\.\d+)?", ans_str.strip()):
                base_out.update({"query_fol": can_q, "answer": None, "premises_used": [], "status": "fallback_needed"})
                return base_out
            base_out.update({
                "query_fol": can_q,
                "answer": ans_str,
                "premises_used": _remap_core(core),
                "status": "z3_solved",
            })
            return base_out

    base_out.update({"query_fol": qf, "answer": None, "premises_used": [], "status": "fallback_needed"})
    return base_out


class NL2FOLZ3Pipeline:
    """End-to-end Qwen3.5-4B / Qwen3-4B (QLoRA) + Z3 Symbolic QA Pipeline with Graceful Fallback."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    @classmethod
    def from_pretrained(cls, base_model_name: str, adapter_dir: str, device_id: int = 0) -> "NL2FOLZ3Pipeline":
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        tok = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
        try:
            base = AutoModelForCausalLM.from_pretrained(
                base_model_name, quantization_config=bnb_cfg, device_map={"": device_id}, trust_remote_code=True
            )
        except Exception:
            from transformers import Qwen3_5ForCausalLM

            base = Qwen3_5ForCausalLM.from_pretrained(
                base_model_name, quantization_config=bnb_cfg, device_map={"": device_id}, trust_remote_code=True
            )
        mdl = PeftModel.from_pretrained(base, adapter_dir).eval()
        mdl.config.use_cache = True
        return cls(mdl, tok)

    def _generate_text(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 896) -> str:
        import torch
        from training.train_qwen_fol import render_prompt_ids

        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        ids = render_prompt_ids(self.tokenizer, msgs)
        inp = torch.tensor([ids], dtype=torch.long, device=self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                input_ids=inp,
                attention_mask=torch.ones_like(inp),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(out[0][len(ids) :], skip_special_tokens=True).strip()

    def _infer_json(self, user_prompt: str, max_new_tokens: int = 896) -> Tuple[Optional[Dict[str, Any]], str]:
        from training.train_qwen_fol import extract_json_obj

        raw = self._generate_text(WHOLE_SYSTEM_PROMPT, user_prompt, max_new_tokens=max_new_tokens)
        return extract_json_obj(raw), raw

    def _neural_fallback(
        self,
        premises: List[str],
        query: str,
        qtype: str,
        z3_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Graceful Fallback using the same Qwen3.5-4B backbone when Z3 cannot determine a unique answer."""
        from training.train_qwen_fol import extract_json_obj

        prem_txt = "\n".join(f"P{i}: {p}" for i, p in enumerate(premises))
        z3_hint = ""
        if qtype == "MCQ" and z3_result.get("z3_option_statuses"):
            z3_hint = f"\nZ3 partial check per option: {json.dumps(z3_result['z3_option_statuses'])}"

        sys_p = (
            "You are a precise logical reasoning assistant. Given numbered premises P0..Pn and a question, "
            "determine the exact answer and the list of 0-based premise indices used.\n"
            "Return valid JSON ONLY: {\"answer\": \"...\", \"premises_used\": [0, 1, ...]}.\n"
            "- For MCQ: `answer` MUST be a single letter: A, B, C, or D.\n"
            "- For YNU: `answer` MUST be Yes, No, or Uncertain.\n"
            "- For OPEN: `answer` MUST be the exact concise entity name or number (e.g. '12', 'Asha')."
        )
        usr_p = f"Premises:\n{prem_txt}\n\nQuestion ({qtype}):\n{query}{z3_hint}"
        raw = self._generate_text(sys_p, usr_p, max_new_tokens=256)
        fb_obj = extract_json_obj(raw)
        if isinstance(fb_obj, dict) and fb_obj.get("answer") is not None:
            ans = str(fb_obj["answer"]).strip()
            used = [int(i) for i in fb_obj.get("premises_used", []) if isinstance(i, int) and 0 <= i < len(premises)]
            z3_result["answer"] = ans
            z3_result["premises_used"] = sorted(set(used))
            z3_result["status"] = "neural_fallback"
        return z3_result

    def solve(
        self,
        premises: List[str],
        query: str,
        options: List[str] | None = None,
        max_new_tokens: int = 896,
        enable_fallback: bool = True,
    ) -> Dict[str, Any]:
        opts = options or []
        prems_norm = [normalize_entity_hyphens(p) for p in premises]
        q_norm = normalize_entity_hyphens(query)
        opt_map: Optional[Dict[str, str]] = None

        if opts == ["Yes", "No", "Uncertain"]:
            qtype = "YNU"
            uprompt = format_user_prompt(prems_norm, qtype="YNU", query=q_norm)
        elif opts == ["A", "B", "C", "D"]:
            qtype = "MCQ"
            stem, opt_map = parse_mcq_query(q_norm)
            uprompt = format_user_prompt(prems_norm, qtype="MCQ", stem=stem, options=opt_map)
        else:
            qtype = "OPEN"
            uprompt = format_user_prompt(prems_norm, qtype="OPEN", query=q_norm)

        obj, _ = self._infer_json(uprompt, max_new_tokens=max_new_tokens)

        # 1-step AST Self-Correction if JSON malformed, premise count mismatched, or any non-UNSTATED premise has syntax error
        need_retry = (
            not isinstance(obj, dict)
            or not isinstance(obj.get("premises_fol"), list)
            or len(obj["premises_fol"]) != len(prems_norm)
        )
        bad_prems: List[str] = []
        if not need_retry and isinstance(obj, dict):
            for idx, f in enumerate(obj["premises_fol"]):
                if UNSTATED_PREMISE_RE.search(prems_norm[idx]):
                    continue
                if not parse_and_canonicalize(normalize_zero_ary_fol(str(f))).valid:
                    bad_prems.append(f"P{idx}: {f}")
            if bad_prems:
                need_retry = True

        if need_retry:
            err_hint = (
                f"Fix syntax errors in: {', '.join(bad_prems)}."
                if bad_prems
                else f"Ensure `premises_fol` has EXACTLY {len(prems_norm)} valid Unicode FOL formulas."
            )
            retry_prompt = uprompt + f"\n\nIMPORTANT: Return ONLY ONE valid JSON object. {err_hint}"
            obj2, _ = self._infer_json(retry_prompt, max_new_tokens=max_new_tokens)
            if isinstance(obj2, dict) and isinstance(obj2.get("premises_fol"), list):
                obj = obj2

        res = solve_from_fol_json(
            obj,
            qtype=qtype,
            num_premises=len(prems_norm),
            premises_nl=premises,
            query_nl=query,
            options_nl=opt_map,
        )

        if enable_fallback and res["status"] != "z3_solved":
            res = self._neural_fallback(premises, query, qtype, res)

        return res


def _self_test() -> None:
    # 1. MCQ with `not established` auto-upgraded to ¬Provable + 0-ary distractor tolerance
    res_mcq = solve_from_fol_json(
        {
            "premises_fol": [
                "∀x (Scanned(x) ∧ MetadataComplete(x) → SearchableOnline(x))",
                "Scanned(RiverCodex)",
                "MetadataComplete(RiverCodex)",
            ],
            "criterion": "ENTAILED",
            "options_fol": {
                "A": "¬SearchableOnline(RiverCodex)",
                "B": "SearchableOnline(RiverCodex) ∧ ¬SafePublicRelease(RiverCodex)",
                "C": "Needs5Volunteers",  # 0-ary prop
                "D": "¬Scanned(RiverCodex)",
            },
        },
        qtype="MCQ",
        num_premises=3,
        options_nl={
            "A": "Not searchable",
            "B": "The River Codex is searchable online, but safe public release is not established",
            "C": "Needs 5 volunteers",
            "D": "Not scanned",
        },
    )
    assert res_mcq["answer"] == "B" and res_mcq["premises_used"] == [0, 1, 2], res_mcq

    # 2. YNU with UNSTATED premise guard
    res_yn = solve_from_fol_json(
        {
            "premises_fol": ["HasLabAccess(Asha)", "¬HasBudgetApproval(Asha)"],
            "query_fol": "HasBudgetApproval(Asha)",
        },
        qtype="YNU",
        num_premises=2,
        premises_nl=["Asha has lab access.", "No premise states whether Asha has budget approval."],
        query_nl="Does Asha have budget approval?",
    )
    assert res_yn["answer"] == "Uncertain" and 1 in res_yn["premises_used"], res_yn

    # 3. Numeric OPEN query
    res_open = solve_from_fol_json(
        {
            "premises_fol": ["enrolled_participants(StudyAlpha) = 12"],
            "query_fol": "?x : enrolled_participants(StudyAlpha) = x",
        },
        qtype="OPEN",
        num_premises=1,
        query_nl="How many enrolled participants does Study Alpha have?",
    )
    assert res_open["answer"] == "12" and res_open["premises_used"] == [0], res_open

    print("ALL UPGRADED SPEC-V2 PIPELINE SELF-TESTS PASSED!")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--self_test", action="store_true")
    if p.parse_args().self_test:
        _self_test()
