"""
Native LLM Premise Selection (NL-only baseline, inspired by Selection-Inference / Direct Prompting).
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Sequence


def _parse_json_response(raw: str, num_premises: int) -> Dict[str, Any]:
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            ans = str(obj.get("answer", "")).strip()
            used = [
                int(i) for i in obj.get("premises_used", [])
                if isinstance(i, int) and 0 <= i < num_premises
            ]
            return {"answer": ans, "premises_used": sorted(set(used)), "raw": raw}
        except Exception:
            pass
    return {"answer": "", "premises_used": [], "raw": raw}


def select_native_llm(
    llm_backend: Any,
    premises_nl: Sequence[str],
    query: str,
    query_type: str,
) -> Dict[str, Any]:
    prem_txt = "\n".join(f"P{i}: {p}" for i, p in enumerate(premises_nl))
    sys_prompt = (
        "You are a precise logical reasoning assistant. Given numbered premises P0..Pn and a question, "
        "determine the exact answer and the minimal 0-based list of premise indices strictly required to prove it.\n"
        "Return ONLY valid JSON: {\"answer\": \"...\", \"premises_used\": [0, 1]}.\n"
        "- For MCQ: `answer` must be A, B, C, or D.\n"
        "- For YNU: `answer` must be Yes, No, or Uncertain.\n"
        "- For OPEN: `answer` must be the concise entity name or number."
    )
    usr_prompt = f"Premises:\n{prem_txt}\n\nQuestion ({query_type}):\n{query}"
    raw = llm_backend.generate(
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": usr_prompt}],
        max_new_tokens=256,
        temperature=0.0,
    )
    return _parse_json_response(raw, len(premises_nl))
