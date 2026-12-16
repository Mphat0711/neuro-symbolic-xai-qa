"""
Stage 2 Full Data Augmentation via OpenRouter API (DS310.R11 NL-to-FOL).

Directly targets the 3 error patterns identified from Stage 2-Seed evaluation:
  - Task 1 (`t1_tier3`): Expand abbreviated predicates in 100 Tier-3 records (978 pairs),
    alternating 50% CamelCase / 50% snake_case, with strict AST skeleton verification.
  - Task 2 (`t2_backtrans`): Back-translate clean EXACT FOL -> 2 natural NL paraphrases
    (prioritizing non-student roles, snake_case, ground facts with counts, negations, thresholds).
  - Task 3 (`t3_forward`): Generate 200 multi-domain 8-premise Horn-chain + ground-fact scenarios
    following EXACT Z3-friendly conventions (no redundant type guards, unary ground facts,
    diverse negations, passive clauses, 50% snake_case / 50% CamelCase), with 2-layer
    Rejection Sampling (AST SVR=100% + arity consistency + DevLeakageGuard).

Features:
  - OpenAI-compatible OpenRouter endpoint (uses only stdlib + `requests`)
  - Parallel execution (`ThreadPoolExecutor`) with automatic retry & exponential backoff
  - Incremental JSONL checkpoint/resume (never re-pays for completed items!)
  - `--dry_run` and `--limit N` modes for safe inspection & smoke testing

Usage:
  $env:OPENROUTER_API_KEY="sk-or-v1-..."
  python src/augment_stage2_openrouter.py --task all --dry_run
  python src/augment_stage2_openrouter.py --task all --limit 3
  python src/augment_stage2_openrouter.py --task all
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_SRC_ROOT = str(_Path(__file__).resolve().parent.parent)
if _SRC_ROOT not in _sys.path:
    _sys.path.insert(0, _SRC_ROOT)

import argparse
import concurrent.futures
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import requests

from data.anti_leakage import DevLeakageGuard, normalize_text, token_set
from logic.fol_parser import (
    ArithNode,
    AtomNode,
    BinOpNode,
    CmpNode,
    FOLParser,
    Node,
    NotNode,
    PredNode,
    QuantNode,
    parse_and_canonicalize,
    tokenize,
)
from data.format_lexicon_seq import load_clean_exact_train_records

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
AUG_DIR = PROJECT_ROOT / "data" / "augmented"

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
NANOGPT_URL = "https://api.nano-gpt.com/api/v1/chat/completions"
NANOGPT_MODELS_URL = "https://api.nano-gpt.com/api/v1/models"

DOMAINS = [
    "university faculty promotion and teaching eligibility",
    "hospital clinical triage and patient treatment protocols",
    "museum artifact conservation and exhibition approval",
    "autonomous drone medical delivery and airspace clearance",
    "cybersecurity incident response and audit readiness",
    "smart greenhouse irrigation and agricultural pest control",
    "vaccine cold-chain logistics and clinic administration",
    "software release engineering, CI/CD, and security compliance",
    "public transit routing and emergency mobility funding",
    "archaeological site preservation and excavation permits",
    "marine coral reef monitoring and restoration management",
    "warehouse robotics navigation and order fulfillment",
    "earth observation satellite imaging and disaster mapping",
    "spacecraft habitat life-support and EVA scheduling",
    "microgrid power resilience and emergency backup readiness",
    "clinical volunteer scheduling and triage desk staffing",
    "scientific manuscript reproducibility and open science review",
    "sustainable restaurant certification and food guide listing",
    "outpatient surgery screening and same-day discharge",
    "graduate research grant eligibility and ethics clearance",
]


# ---------------------------------------------------------------------------
# AST Skeleton Matcher (guarantees Task 1 preserves 100% of logic structure)
# ---------------------------------------------------------------------------

def ast_skeleton(fol: str) -> Optional[str]:
    """Return a canonical structural fingerprint ignoring predicate names."""
    a = parse_and_canonicalize(fol)
    if not a.valid or not a.canonical:
        return None
    toks, err = tokenize(a.canonical)
    if err or not toks:
        return None
    try:
        node = FOLParser(toks).parse()
    except Exception:
        return None

    def _walk(n: Node) -> str:
        if isinstance(n, QuantNode):
            return f"{n.quant}({_walk(n.body)})"
        if isinstance(n, BinOpNode):
            return f"({n.op},{_walk(n.left)},{_walk(n.right)})"
        if isinstance(n, NotNode):
            return f"¬({_walk(n.expr)})"
        if isinstance(n, CmpNode):
            return f"CMP({n.op},{_walk(n.left)},{_walk(n.right)})"
        if isinstance(n, ArithNode):
            return f"ARITH({n.op},{_walk(n.left)},{_walk(n.right)})"
        if isinstance(n, PredNode):
            return f"P/{len(n.args)}"
        if isinstance(n, AtomNode):
            return "A"
        return "?"

    return _walk(node)


# ---------------------------------------------------------------------------
# OpenRouter Client
# ---------------------------------------------------------------------------

def extract_json_block(text: str) -> Any:
    """Robustly parse JSON object/array from LLM response (handles ```json fences)."""
    s = text.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", s)
    if m:
        s = m.group(1).strip()
    return json.loads(s)


def call_llm_api(
    api_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    max_tokens: int = 1600,
    max_retries: int = 4,
) -> Tuple[Optional[str], Dict[str, int]]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if "openrouter.ai" in api_url:
        headers["HTTP-Referer"] = "https://github.com/ds310-nl2fol"
        headers["X-Title"] = "DS310-NL2FOL-Augmentation"

    payload: Dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    # Avoid hidden thinking-token cost blowups on reasoning models (OpenRouter / compatible)
    if "openrouter.ai" in api_url and "gemini-2.5" in model.lower():
        payload["reasoning"] = {"enabled": False}

    for attempt in range(max_retries):
        try:
            resp = requests.post(api_url, headers=headers, json=payload, timeout=90)
            if resp.status_code == 400 and "response_format" in resp.text:
                payload.pop("response_format", None)
                continue
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            return content, {
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
            }
        except Exception as e:
            if attempt == max_retries - 1:
                print(f"  [ERROR] API call failed after {max_retries} tries: {e}")
                return None, {"prompt_tokens": 0, "completion_tokens": 0}
            time.sleep(2 ** (attempt + 1))
    return None, {"prompt_tokens": 0, "completion_tokens": 0}


def load_done_ids(path: Path) -> Set[str]:
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            try:
                done.add(str(json.loads(line)["id"]))
            except Exception:
                pass
    return done


# ---------------------------------------------------------------------------
# Task 1: Tier 3 Abbreviated Predicate Expansion (AST-Verified)
# ---------------------------------------------------------------------------

T1_SYSTEM = (
    "You are an expert First-Order Logic (FOL) formalizer.\n"
    "Your task is to rename abbreviated/single-letter predicates in a list of FOL formulas "
    "into clear, descriptive predicate names based on the paired English sentences.\n"
    "STRICT RULES:\n"
    "1. Preserve the EXACT logical structure: same quantifiers (∀, ∃), same variables, "
    "same logical operators (¬, ∧, ∨, →, ↔, ⊕), same arity, and same constants. "
    "NEVER add new predicates (like Student(x)) or change ∀x into ForAll.\n"
    "2. Use the EXACT SAME renamed predicate consistently across all formulas in the record.\n"
    "3. Follow the requested naming style (CamelCase or snake_case). Never use dots '.' or spaces in names.\n"
    "4. Return valid JSON ONLY: {\"expanded_fols\": [\"...\", ...]} with the EXACT same length as input.\n\n"
    "Example 1 (snake_case):\n"
    "  Input:  1. NL: If a Python code is well-tested, then it is optimized. | FOL: ∀x (WT(x) → O(x))\n"
    "          2. NL: All Python code is well-tested. | FOL: ∀x (WT(x))\n"
    "  Output: {\"expanded_fols\": [\"∀x (well_tested(x) → optimized(x))\", \"∀x (well_tested(x))\"]}\n\n"
    "Example 2 (CamelCase):\n"
    "  Input:  1. NL: Every school has a principal. | FOL: ∀x (P(x))\n"
    "          2. NL: If a school has teachers, it has students. | FOL: ∀x (T(x) → S(x))\n"
    "  Output: {\"expanded_fols\": [\"∀x (HasPrincipal(x))\", \"∀x (HasTeachers(x) → HasStudents(x))\"]}"
)


def run_task1(api_url: str, api_key: str, model: str, workers: int, limit: Optional[int], dry_run: bool) -> None:
    src_path = PROCESSED_DIR / "train_tier3_to_rewrite.json"
    out_path = AUG_DIR / "t1_tier3_verified.jsonl"
    recs = json.loads(src_path.read_text(encoding="utf-8"))
    if limit is not None:
        recs = recs[:limit]

    done_ids = load_done_ids(out_path)
    jobs = []
    for idx, r in enumerate(recs):
        jid = f"t1_{idx:03d}"
        if jid in done_ids:
            continue
        style = "snake_case" if idx % 2 == 0 else "CamelCase"
        jobs.append((jid, style, r["premises-NL"], r["premises-FOL"]))

    print(f"\n=== TASK 1 (Tier 3 Predicate Expansion) | model={model} | pending={len(jobs)}/{len(recs)} ===")
    if dry_run:
        if jobs:
            print("  Sample job:", jobs[0][0], jobs[0][1], f"({len(jobs[0][2])} premises)")
        return

    guard = DevLeakageGuard(jaccard_thresh=0.75)
    totals = Counter()

    def _process(job):
        jid, style, nls, fols = job
        items_txt = "\n".join(f"{i+1}. NL: {nl}\n   FOL: {f}" for i, (nl, f) in enumerate(zip(nls, fols)))
        user_prompt = f"Naming style: {style}\nExpand abbreviated predicates consistently across this record:\n\n{items_txt}"
        raw, usage = call_llm_api(api_url, api_key, model, T1_SYSTEM, user_prompt, temperature=0.1)
        if not raw:
            return jid, None, usage
        try:
            obj = extract_json_block(raw)
            exp_fols = obj.get("expanded_fols", [])
            if len(exp_fols) != len(fols):
                return jid, None, usage
            kept_nl, kept_fol = [], []
            for nl, orig_f, new_f in zip(nls, fols, exp_fols):
                a = parse_and_canonicalize(new_f)
                if not a.valid or a.unbound_vars or not a.predicates:
                    continue
                if ast_skeleton(orig_f) != ast_skeleton(a.canonical or new_f):
                    continue
                if sum(len(p) for p, _ in a.predicates) / len(a.predicates) < 5.0:
                    continue
                ok, _ = guard.check_pair(nl, a.canonical or new_f)
                if ok:
                    kept_nl.append(nl)
                    kept_fol.append(a.canonical or new_f)
            return jid, {"id": jid, "style": style, "premises-NL": kept_nl, "premises-FOL": kept_fol}, usage
        except Exception:
            return jid, None, usage

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex, out_path.open("a", encoding="utf-8") as f:
        for jid, res, usage in ex.map(_process, jobs):
            totals["prompt_tokens"] += usage["prompt_tokens"]
            totals["completion_tokens"] += usage["completion_tokens"]
            if res and res["premises-NL"]:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                f.flush()
                totals["saved_recs"] += 1
                totals["saved_pairs"] += len(res["premises-NL"])
            else:
                totals["failed_recs"] += 1

    print(f"  Done T1 -> saved_recs={totals['saved_recs']}, saved_pairs={totals['saved_pairs']}, failed={totals['failed_recs']}, tokens={totals['prompt_tokens']}in/{totals['completion_tokens']}out")


# ---------------------------------------------------------------------------
# Task 2: Back-Translation (Clean FOL -> 2 Diverse Natural NL Paraphrases)
# ---------------------------------------------------------------------------

T2_SYSTEM = (
    "You are an expert linguist specializing in First-Order Logic (FOL) to English translation.\n"
    "Given a batch of (Original NL, Canonical FOL) pairs, generate 2 distinct, natural English paraphrases "
    "for each pair that preserve the EXACT logical meaning of the FOL formula.\n"
    "RULES:\n"
    "1. Vary phrasing naturally: conditional ('If ..., then ...'), relative clause ('Anyone/Every ... who ...'), "
    "passive voice, varied negation ('lacks', 'does not have', 'has no'), and natural phrasing for counts/thresholds "
    "(e.g. 'has published three or more papers' / 'at least 3 papers have been published by ...').\n"
    "2. Keep all proper entity names (e.g. Sophia, John, CourseA) and numeric values EXACTLY unchanged.\n"
    "3. Do NOT change polarity, quantifiers, or add extra conditions. Do NOT include FOL symbols (∀, ∃, →, ¬) in NL.\n"
    "4. Return valid JSON ONLY: {\"items\": [{\"idx\": 0, \"paraphrases\": [\"...\", \"...\"]}, ...]}"
)


def run_task2(api_url: str, api_key: str, model: str, workers: int, limit: Optional[int], dry_run: bool) -> None:
    out_path = AUG_DIR / "t2_backtrans_verified.jsonl"
    recs = load_clean_exact_train_records()
    guard = DevLeakageGuard(jaccard_thresh=0.75)

    # Collect prioritized pairs with their record's running lexicon context
    candidates = []
    for r_idx, pairs in enumerate(recs):
        running_preds: Dict[str, int] = {}
        running_consts: Set[str] = set()
        for p_idx, (nl, fol) in enumerate(pairs):
            ok, _ = guard.check_pair(nl, fol)
            a = parse_and_canonicalize(fol)
            if ok and a.valid and a.predicates:
                # Score priority: non-student, snake_case, ground fact, negation, numeric/cmp
                prio = 0
                if "student" not in nl.lower():
                    prio += 3
                if any("_" in p for p, _ in a.predicates):
                    prio += 2
                if a.quantifier_count == 0:
                    prio += 3
                if a.has_not or a.has_cmp or a.has_or or a.max_arity >= 2:
                    prio += 2
                candidates.append({
                    "prio": prio,
                    "nl": nl,
                    "fol": a.canonical or fol,
                    "preds": dict(running_preds),
                    "consts": sorted(running_consts),
                })
            if a.valid:
                for p, ar in a.predicates:
                    running_preds[p] = ar
                for c in a.constants:
                    running_consts.add(c)

    # Prioritize high-value pairs first (top 900 pairs -> 90 batches of 10 -> ~1,800 paraphrases)
    rng = random.Random(42)
    rng.shuffle(candidates)
    candidates.sort(key=lambda x: -x["prio"])
    selected = candidates[:900]

    batches = [selected[i : i + 10] for i in range(0, len(selected), 10)]
    if limit is not None:
        batches = batches[:limit]

    done_ids = load_done_ids(out_path)
    jobs = [(f"t2_{i:03d}", b) for i, b in enumerate(batches) if f"t2_{i:03d}" not in done_ids]

    print(f"\n=== TASK 2 (Back-Translation FOL->NL) | model={model} | pending={len(jobs)}/{len(batches)} batches ({len(selected)} base pairs) ===")
    if dry_run:
        if jobs:
            print("  Sample batch:", jobs[0][0], "first item:", jobs[0][1][0]["nl"])
        return

    totals = Counter()
    nl_fol_leak = re.compile(r"[∀∃→↔∧∨¬⊕]|ForAll\(|Exists\(|[A-Za-z]_[A-Za-z]")

    def _process(job):
        jid, batch = job
        lines = [f"{i}. NL: {it['nl']}\n   FOL: {it['fol']}" for i, it in enumerate(batch)]
        user_prompt = "Generate 2 distinct, natural English paraphrases for each pair:\n\n" + "\n".join(lines)
        raw, usage = call_llm_api(api_url, api_key, model, T2_SYSTEM, user_prompt, temperature=0.5, max_tokens=1800)
        if not raw:
            return jid, None, usage
        try:
            obj = extract_json_block(raw)
            out_pairs = []
            for item in obj.get("items", []):
                bi = int(item.get("idx", -1))
                if not (0 <= bi < len(batch)):
                    continue
                src = batch[bi]
                orig_toks = token_set(src["nl"])
                for para in item.get("paraphrases", []):
                    para = str(para).strip()
                    if len(para) < 12 or nl_fol_leak.search(para):
                        continue
                    # Reject near-identical copy of original NL
                    pt = token_set(para)
                    if orig_toks and pt and len(orig_toks & pt) / max(1, len(orig_toks | pt)) > 0.85:
                        continue
                    ok, _ = guard.check_pair(para, src["fol"])
                    if ok:
                        out_pairs.append({
                            "nl": para,
                            "fol": src["fol"],
                            "preds": src["preds"],
                            "consts": src["consts"],
                        })
            return jid, {"id": jid, "pairs": out_pairs}, usage
        except Exception:
            return jid, None, usage

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex, out_path.open("a", encoding="utf-8") as f:
        for jid, res, usage in ex.map(_process, jobs):
            totals["prompt_tokens"] += usage["prompt_tokens"]
            totals["completion_tokens"] += usage["completion_tokens"]
            if res and res["pairs"]:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                f.flush()
                totals["saved_batches"] += 1
                totals["saved_pairs"] += len(res["pairs"])
            else:
                totals["failed_batches"] += 1

    print(f"  Done T2 -> saved_batches={totals['saved_batches']}, saved_pairs={totals['saved_pairs']}, failed={totals['failed_batches']}, tokens={totals['prompt_tokens']}in/{totals['completion_tokens']}out")


# ---------------------------------------------------------------------------
# Task 3: Multi-Domain Forward Generation (EXACT Z3-Friendly Convention)
# ---------------------------------------------------------------------------

T3_SYSTEM = (
    "You are an expert dataset creator for First-Order Logic (FOL) semantic parsing.\n"
    "Generate a realistic, coherent 8-premise logical scenario in the requested domain.\n"
    "STRICT FOL CONVENTIONS (EXACT / Z3-friendly):\n"
    "1. Use Unicode FOL ONLY: ∀x (...), ∃x (...), ¬, ∧, ∨, →, ↔, and simple threshold comparisons (≥, ≤, <, >, =).\n"
    "2. IMPLICIT SINGLE DOMAIN: Do NOT add a redundant type predicate like Student(x), Artifact(x), "
    "Patient(x), or FacultyMember(x) at the start of rules when all premises are about that single entity type.\n"
    "   Example GOOD: ∀x (has_humidity_log(x) ∧ ¬has_pest_damage(x) → storage_ready(x))\n"
    "   Example BAD : ∀x (Artifact(x) ∧ has_humidity_log(x) ∧ ¬has_pest_damage(x) → storage_ready(x))\n"
    "3. PREFER UNARY PREDICATES for properties/thresholds (e.g., has_at_least_three_publications(John), "
    "gpa_above_3_5(Sophia), ¬has_weight_verification(RobotKappa)). Never put '.' or spaces inside predicate names.\n"
    "4. Include: 4-5 multi-hop rules (some with negation, disjunction ∨, or passive/implicit subject clauses) "
    "AND 3-4 ground facts about a specific named entity (including at least 1 negated fact using 'lacks' / 'does not have' / 'no ... recorded', "
    "and optionally 1 numeric/count threshold).\n"
    "5. Reuse the EXACT SAME predicate names consistently between rules and ground facts!\n"
    "6. Follow the requested predicate naming style (snake_case or CamelCase) strictly in `fol` ONLY.\n"
    "   In `nl`, write 100% natural English prose — NEVER put underscores (_) or code identifiers in `nl` (e.g., write 'fragile materials', NOT 'fragile_materials').\n"
    "7. Return valid JSON ONLY: {\"premises\": [{\"nl\": \"...\", \"fol\": \"...\"}, ...]} with 8 items.\n\n"
    "Mini-Example (snake_case):\n"
    "{\"premises\": [\n"
    "  {\"nl\": \"If a faculty member has at least 3 publications and holds a PhD, they can serve on curriculum committees.\", "
    "\"fol\": \"∀x (has_at_least_three_publications(x) ∧ holds_phd(x) → can_serve_curriculum_committees(x))\"},\n"
    "  {\"nl\": \"If privacy review is complete and redaction is approved, the file is cleared for release.\", "
    "\"fol\": \"∀x (privacy_review_complete(x) ∧ redaction_approved(x) → cleared_for_release(x))\"},\n"
    "  {\"nl\": \"Professor Lin has published at least 3 peer-reviewed papers.\", \"fol\": \"has_at_least_three_publications(Lin)\"},\n"
    "  {\"nl\": \"Professor Lin lacks a PhD.\", \"fol\": \"¬holds_phd(Lin)\"}\n"
    "]}"
)


def run_task3(api_url: str, api_key: str, model: str, workers: int, num_scenarios: int, limit: Optional[int], dry_run: bool) -> None:
    out_path = AUG_DIR / "t3_forward_verified.jsonl"
    total_jobs = num_scenarios if limit is None else min(num_scenarios, limit)

    done_ids = load_done_ids(out_path)
    jobs = []
    for i in range(total_jobs):
        jid = f"t3_{i:03d}"
        if jid in done_ids:
            continue
        domain = DOMAINS[i % len(DOMAINS)]
        style = "snake_case" if i % 2 == 0 else "CamelCase"
        variant = (i // len(DOMAINS)) + 1
        jobs.append((jid, domain, style, variant))

    print(f"\n=== TASK 3 (Multi-Domain Forward-Gen) | model={model} | pending={len(jobs)}/{total_jobs} scenarios ===")
    if dry_run:
        if jobs:
            print("  Sample job:", jobs[0])
        return

    guard = DevLeakageGuard(jaccard_thresh=0.75)
    totals = Counter()
    nl_fol_leak = re.compile(r"[∀∃→↔∧∨¬⊕]|ForAll\(|Exists\(|[A-Za-z]_[A-Za-z]")

    def _process(job):
        jid, domain, style, variant = job
        user_prompt = (
            f"Domain: {domain} (unique scenario #{variant})\n"
            f"Predicate naming style: {style}\n"
            f"Generate 8 coherent (nl, fol) premises (4-5 rules + 3-4 ground facts about a fresh named entity). "
            f"Ensure 100% consistent predicate names between rules and ground facts."
        )
        raw, usage = call_llm_api(api_url, api_key, model, T3_SYSTEM, user_prompt, temperature=0.7, max_tokens=1600)
        if not raw:
            return jid, None, usage
        try:
            obj = extract_json_block(raw)
            items = obj.get("premises", [])
            kept_nl, kept_fol = [], []
            arities: Dict[str, Set[int]] = {}

            for it in items:
                nl = str(it.get("nl", "")).strip()
                fol = str(it.get("fol", "")).strip()
                if len(nl) < 12 or nl_fol_leak.search(nl):
                    continue
                a = parse_and_canonicalize(fol)
                if not a.valid or a.unbound_vars or not a.predicates:
                    continue
                ok, _ = guard.check_pair(nl, a.canonical or fol)
                if not ok:
                    continue
                for p, ar in a.predicates:
                    arities.setdefault(p, set()).add(ar)
                kept_nl.append(nl)
                kept_fol.append(a.canonical or fol)

            # Reject scenario if any predicate has inconsistent arity or too few valid premises
            if len(kept_nl) < 5 or any(len(ars) > 1 for ars in arities.values()):
                return jid, None, usage

            return jid, {
                "id": jid,
                "domain": domain,
                "style": style,
                "premises-NL": kept_nl,
                "premises-FOL": kept_fol,
            }, usage
        except Exception:
            return jid, None, usage

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex, out_path.open("a", encoding="utf-8") as f:
        for jid, res, usage in ex.map(_process, jobs):
            totals["prompt_tokens"] += usage["prompt_tokens"]
            totals["completion_tokens"] += usage["completion_tokens"]
            if res:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                f.flush()
                totals["saved_scenarios"] += 1
                totals["saved_pairs"] += len(res["premises-NL"])
            else:
                totals["failed_scenarios"] += 1

    print(f"  Done T3 -> saved_scenarios={totals['saved_scenarios']}, saved_pairs={totals['saved_pairs']}, failed={totals['failed_scenarios']}, tokens={totals['prompt_tokens']}in/{totals['completion_tokens']}out")


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 2 Full Augmentation via NanoGPT (default) or OpenRouter API.")
    p.add_argument("--provider", type=str, default="nanogpt", choices=["nanogpt", "openrouter"])
    p.add_argument("--api_url", type=str, default=None, help="Optional custom OpenAI-compatible chat/completions URL")
    p.add_argument("--list_models", action="store_true", help="Fetch and print matching NanoGPT model IDs")
    p.add_argument("--task", type=str, default="all", choices=["all", "t1_tier3", "t2_backtrans", "t3_forward"])
    p.add_argument("--model_t1_t2", type=str, default="openai/gpt-4o-mini", help="Model ID for T1 & T2")
    p.add_argument("--model_t3", type=str, default="openai/gpt-4.1-mini", help="Model ID for T3 Forward-Gen")
    p.add_argument("--num_t3_scenarios", type=int, default=200, help="Number of 8-premise scenarios for T3")
    p.add_argument("--workers", type=int, default=6, help="Parallel API worker threads")
    p.add_argument("--limit", type=int, default=None, help="Optional cap per task for quick smoke test")
    p.add_argument("--dry_run", action="store_true", help="Print plan & counts without calling API")
    args = p.parse_args()

    if args.list_models:
        r = requests.get(NANOGPT_MODELS_URL, timeout=20)
        r.raise_for_status()
        models = [m.get("id", "") for m in r.json().get("data", [])]
        filt = [m for m in models if any(k in m.lower() for k in ("gpt-4o-mini", "gpt-4.1-mini", "gemini-2.5-flash", "deepseek"))]
        print(f"NanoGPT total models: {len(models)} | Matching recommended IDs:")
        for m in sorted(filt)[:30]:
            print(" ", m)
        return

    AUG_DIR.mkdir(parents=True, exist_ok=True)
    api_url = args.api_url or (NANOGPT_URL if args.provider == "nanogpt" else OPENROUTER_URL)
    env_var = "NANOGPT_API_KEY" if args.provider == "nanogpt" else "OPENROUTER_API_KEY"
    api_key = os.environ.get(env_var, "").strip()
    if not args.dry_run and not api_key:
        raise SystemExit(f"Missing {env_var} environment variable! Set it before running.")

    print(f"Provider: {args.provider} | Endpoint: {api_url}")
    if args.task in ("all", "t1_tier3"):
        run_task1(api_url, api_key, args.model_t1_t2, args.workers, args.limit, args.dry_run)
    if args.task in ("all", "t2_backtrans"):
        run_task2(api_url, api_key, args.model_t1_t2, args.workers, args.limit, args.dry_run)
    if args.task in ("all", "t3_forward"):
        run_task3(api_url, api_key, args.model_t3, args.workers, args.num_t3_scenarios, args.limit, args.dry_run)


if __name__ == "__main__":
    main()
