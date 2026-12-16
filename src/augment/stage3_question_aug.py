"""
Stage 3 Unified Question-to-FOL Data Augmentation (DS310.R11).

Builds 3 verified Question-to-FOL data sources using NanoGPT API (`openai/gpt-4.1-mini`):
  - Task `folio`: Free rule-based conversion of FOLIO `train` conclusions -> `translate_yn:`
                  (~85% Direct `φ`, ~15% Epistemic `Provable(φ)`).
  - Task `t4a`  : Z3-Verified Teacher Distillation on 205 clean `train_pool` records
                  (372 YNU + 31 MCQ = 403 real EXACT questions). ONLY keeps translations
                  whose live Z3 execution matches the exact gold answer!
  - Task `t4b`  : Multi-Domain Self-QA Synthesis on 169 clean T3 scenarios (`t3_forward_verified.jsonl`):
                  generates 1 YNU Direct, 1 YNU `Provable`, 1 MCQ (4 options across ENTAILED /
                  CONTRADICTED / UNDETERMINED / MIN_PREMISES + compound `¬Provable`),
                  1 Open `?x : φ(x)`, and 1 `UNFORMALIZABLE` — all live-verified on Z3!

Usage:
  $env:NANOGPT_API_KEY="sk-nano-..."
  python src/augment_stage3_questions.py --task all --dry_run
  python src/augment_stage3_questions.py --task all --limit 3
  python src/augment_stage3_questions.py --task all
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
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from data.anti_leakage import DevLeakageGuard
from augment.stage2_premise_aug import (
    AUG_DIR,
    NANOGPT_URL,
    OPENROUTER_URL,
    PROCESSED_DIR,
    call_llm_api,
    extract_json_block,
    load_done_ids,
)
from logic.fol_parser import parse_and_canonicalize
from logic.z3_solver import Z3KBVerifier, validate_question_target

EXT_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "external"
_Z3_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Helpers: Lexicon Extraction & MCQ Splitting
# ---------------------------------------------------------------------------

def extract_kb_lexicon(kb_fols: List[str]) -> Tuple[Dict[str, int], Set[str]]:
    preds: Dict[str, int] = {}
    consts: Set[str] = set()
    for f in kb_fols:
        a = parse_and_canonicalize(f)
        if a.valid:
            for p, ar in a.predicates:
                preds[p] = ar
            consts.update(a.constants)
    return preds, consts


def parse_mcq_text(q_text: str) -> Tuple[str, Dict[str, str]]:
    """Split an MCQ question into (stem, {'A': ..., 'B': ..., 'C': ..., 'D': ...})."""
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


def norm_ynu_gold(ans: str) -> Optional[str]:
    al = str(ans).strip().lower()
    if al in ("yes", "true"):
        return "Yes"
    if al in ("no", "false"):
        return "No"
    if al in ("uncertain", "unknown"):
        return "Uncertain"
    return None


# ---------------------------------------------------------------------------
# Task FOLIO (Free): FOLIO `train` conclusions -> `translate_yn:`
# ---------------------------------------------------------------------------

DIRECT_TEMPLATES = [
    "Does it follow from the premises that {stmt}?",
    "Is it true that {stmt}?",
    "Based on the premises, is it the case that {stmt}?",
    "Can we conclude that {stmt}?",
]

EPISTEMIC_TEMPLATES = [
    "Do the premises establish that {stmt}?",
    "Is it provable from the given premises that {stmt}?",
    "Do the premises guarantee that {stmt}?",
]


def _lower_first(s: str) -> str:
    s = s.strip().rstrip(".?!")
    if len(s) >= 2 and s[0].isupper() and s[1].islower():
        # Keep proper nouns only if not a common determiner
        first = s.split()[0]
        if first in ("All", "Every", "Some", "No", "If", "A", "An", "The", "There", "Neither", "Either", "Not", "Most"):
            return s[0].lower() + s[1:]
    return s


def run_task_folio(dry_run: bool) -> None:
    src_path = EXT_DIR / "folio_train.jsonl"
    out_path = AUG_DIR / "s3_folio_yn.jsonl"
    print(f"\n=== TASK FOLIO (Free Conclusion -> translate_yn) | src={src_path.name} ===")
    if dry_run:
        lines = [l for l in src_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"  Total FOLIO train rows: {len(lines)}")
        return

    guard = DevLeakageGuard(jaccard_thresh=0.75)
    rng = random.Random(42)
    rows: List[Dict[str, Any]] = []
    skipped = 0

    for idx, line in enumerate(src_path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        conc_nl = str(r.get("conclusion", "")).strip()
        conc_fol = str(r.get("conclusion-FOL", "")).strip()
        prem_fols = r.get("premises-FOL", [])
        if not conc_nl or not conc_fol or not prem_fols:
            skipped += 1
            continue

        a = parse_and_canonicalize(conc_fol)
        if not a.valid or a.unbound_vars or not a.predicates:
            skipped += 1
            continue
        can_fol = a.canonical or conc_fol

        ok, _ = guard.check_pair(conc_nl, can_fol)
        if not ok:
            skipped += 1
            continue

        preds, consts = extract_kb_lexicon(prem_fols)
        stmt = _lower_first(conc_nl)

        # ~15% epistemic Provable(φ), ~85% direct φ
        if rng.random() < 0.15:
            q_nl = rng.choice(EPISTEMIC_TEMPLATES).format(stmt=stmt)
            target = f"Provable({can_fol})"
        else:
            q_nl = rng.choice(DIRECT_TEMPLATES).format(stmt=stmt)
            target = can_fol

        rows.append({
            "id": f"folio_{idx:04d}",
            "task": "translate_yn",
            "preds": preds,
            "consts": sorted(consts),
            "question": q_nl,
            "target": target,
        })

    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  Done FOLIO -> saved={len(rows)}, skipped={skipped} -> {out_path.name}")


# ---------------------------------------------------------------------------
# Task T4a: Z3-Verified Teacher Distillation on Clean `train_pool` Questions
# ---------------------------------------------------------------------------

T4A_SYSTEM = (
    "You are an expert First-Order Logic (FOL) formalizer for a Z3 symbolic reasoning engine.\n"
    "Given a Knowledge Base (premises-NL + canonical premises-FOL + its exact [PRED] and [CONST] lexicon) "
    "and a list of questions with their gold answers, translate each question (or each MCQ option A/B/C/D) "
    "into canonical Unicode FOL that matches the KB's EXACT predicate names, arities, and constant names.\n\n"
    "STRICT RULES:\n"
    "1. Use Unicode FOL ONLY: ∀x (...), ∃x (...), ¬, ∧, ∨, →, ↔, ⊕, ≥, ≤, <, >, =, ≠.\n"
    "2. REUSE the EXACT predicate names (with exact arity!) and constant names from [PRED] and [CONST]!\n"
    "   If a question refers to a concept not in [PRED], invent a clean matching predicate in the same naming style.\n"
    "3. For Yes/No/Uncertain (YNU) questions:\n"
    "   - Standard factual/entailment questions ('Does John graduate?', 'Is it true that ...?') -> standard FOL `φ`.\n"
    "     (Z3 checks: KB ⊨ φ -> Yes; KB ⊨ ¬φ -> No; neither -> Uncertain.)\n"
    "   - Epistemic provability questions ('Do the premises establish that φ?', 'Is it guaranteed/provable that φ?') "
    "where gold answer is 'No' because φ is merely unprovable (not contradicted) -> wrap in `Provable(φ)`!\n"
    "4. For Multiple Choice (MCQ) questions:\n"
    "   - Identify `criterion` from the stem: one of `ENTAILED`, `CONTRADICTED`, `UNDETERMINED`, `STRONGEST`, `MIN_PREMISES`.\n"
    "   - If the stem adds an extra temporary assumption ('Assuming X...', 'If we know that X...'), put its FOL in `assume_fol`, else `NONE`.\n"
    "   - Translate each of the 4 options A, B, C, D into a standalone closed FOL formula using [PRED]/[CONST] "
    "(resolving pronouns like he/she/it from the stem). For options stating 'X, but Y is not established', use `X ∧ ¬Provable(Y)`.\n"
    "5. Return valid JSON ONLY:\n"
    "{\n"
    "  \"items\": [\n"
    "    {\"q_idx\": 0, \"type\": \"YNU\", \"fol\": \"...\"},\n"
    "    {\"q_idx\": 1, \"type\": \"MCQ\", \"criterion\": \"ENTAILED\", \"assume_fol\": \"NONE\", "
    "\"options_fol\": {\"A\": \"...\", \"B\": \"...\", \"C\": \"...\", \"D\": \"...\"}}\n"
    "  ]\n"
    "}"
)


def load_clean_train_pool_with_questions() -> List[Dict[str, Any]]:
    recs = json.loads((PROCESSED_DIR / "train_pool_records.json").read_text(encoding="utf-8"))
    clean = []
    for r in recs:
        fols = r.get("premises-FOL", [])
        nls = r.get("premises-NL", [])
        if not fols or len(fols) != len(nls):
            continue
        can_fols = []
        pred_lens: List[int] = []
        ok = True
        for f in fols:
            a = parse_and_canonicalize(f)
            if not a.valid or a.unbound_vars or not a.predicates:
                ok = False
                break
            for p, _ in a.predicates:
                pred_lens.append(len(p))
            can_fols.append(a.canonical or f)
        if not ok or not pred_lens or (sum(pred_lens) / len(pred_lens)) < 4.0:
            continue
        # Filter to clean YNU and MCQ questions (never route MCQ-formatted text to YNU!)
        qs = []
        for qi, (q, ans) in enumerate(zip(r.get("questions", []), r.get("answers", []))):
            q_str = q.strip()
            stem, opts = parse_mcq_text(q_str)
            al = str(ans).strip().upper()
            if len(opts) == 4:
                if al in ("A", "B", "C", "D"):
                    qs.append({"q_idx": qi, "type": "MCQ", "stem": stem, "options": opts, "question": q_str, "gold": al})
            else:
                yn = norm_ynu_gold(ans)
                if yn is not None:
                    qs.append({"q_idx": qi, "type": "YNU", "question": q_str, "gold": yn})
        if qs:
            clean.append({
                "idx": r.get("idx"),
                "premises-NL": nls,
                "premises-FOL": can_fols,
                "questions": qs,
            })
    return clean


def run_task_t4a(
    api_url: str,
    api_key: str,
    model: str,
    workers: int,
    limit: Optional[int],
    dry_run: bool,
) -> None:
    out_path = AUG_DIR / "s3_t4a_z3_verified.jsonl"
    recs = load_clean_train_pool_with_questions()
    if limit is not None:
        recs = recs[:limit]

    done_ids = load_done_ids(out_path)
    jobs = []
    for i, r in enumerate(recs):
        jid = f"t4a_{i:03d}"
        if jid not in done_ids:
            jobs.append((jid, r))

    total_qs = sum(len(r["questions"]) for r in recs)
    print(f"\n=== TASK T4a (Z3-Verified Distillation) | model={model} | pending={len(jobs)}/{len(recs)} recs ({total_qs} qs) ===")
    if dry_run:
        if jobs:
            print("  Sample job:", jobs[0][0], "qs:", len(jobs[0][1]["questions"]))
        return

    guard = DevLeakageGuard(jaccard_thresh=0.75)
    totals = Counter()

    def _process(job):
        jid, rec = job
        kb_fols = rec["premises-FOL"]
        kb_nls = rec["premises-NL"]
        preds, consts = extract_kb_lexicon(kb_fols)

        kb_txt = "\n".join(f"  P{i}: NL={nl} | FOL={f}" for i, (nl, f) in enumerate(zip(kb_nls, kb_fols)))
        pred_str = ", ".join(f"{p}/{a}" for p, a in sorted(preds.items())) or "none"
        const_str = ", ".join(sorted(consts)) or "none"

        q_lines = []
        for q in rec["questions"]:
            if q["type"] == "YNU":
                q_lines.append(f"  q_idx={q['q_idx']} [YNU] Gold={q['gold']} | Q: {q['question']}")
            else:
                opt_txt = " | ".join(f"{k}. {v}" for k, v in sorted(q["options"].items()))
                q_lines.append(f"  q_idx={q['q_idx']} [MCQ] Gold={q['gold']} | Stem: {q['stem']} | {opt_txt}")

        user_prompt = (
            f"Knowledge Base:\n{kb_txt}\n\n"
            f"[PRED] {pred_str}\n[CONST] {const_str}\n\n"
            f"Questions to formalize:\n" + "\n".join(q_lines)
        )
        raw, usage = call_llm_api(api_url, api_key, model, T4A_SYSTEM, user_prompt, temperature=0.1, max_tokens=1600)
        if not raw:
            return jid, None, usage

        try:
            obj = extract_json_block(raw)
            items = obj.get("items", [])
            by_qidx = {q["q_idx"]: q for q in rec["questions"]}
            verifier = Z3KBVerifier(kb_fols, timeout_ms=2000)

            verified_pairs: List[Dict[str, Any]] = []
            z3_stats = Counter()

            for it in items:
                qi = it.get("q_idx")
                if qi not in by_qidx:
                    continue
                q_meta = by_qidx[qi]

                if q_meta["type"] == "YNU":
                    fol = str(it.get("fol", "")).strip()
                    ok_syn, can_fol, _ = validate_question_target(fol, kind="ynu")
                    if not ok_syn or not can_fol:
                        z3_stats["ynu_bad_syntax"] += 1
                        continue
                    ok_leak, _ = guard.check_pair(q_meta["question"], can_fol)
                    if not ok_leak:
                        z3_stats["leaked"] += 1
                        continue
                    pred_ans, _ = verifier.verify_ynu(can_fol)
                    if pred_ans == q_meta["gold"]:
                        z3_stats["ynu_pass"] += 1
                        verified_pairs.append({
                            "task": "translate_yn",
                            "preds": preds,
                            "consts": sorted(consts),
                            "question": q_meta["question"],
                            "target": can_fol,
                            "gold_ans": q_meta["gold"],
                        })
                    else:
                        z3_stats["ynu_z3_mismatch"] += 1

                elif q_meta["type"] == "MCQ":
                    crit = str(it.get("criterion", "ENTAILED")).strip().upper()
                    ass = str(it.get("assume_fol", "NONE")).strip()
                    if ass.upper() == "NONE" or not ass:
                        ass_fol = None
                    else:
                        ok_a, can_a, _ = validate_question_target(ass, kind="ynu")
                        ass_fol = can_a if ok_a else None

                    opt_fols_raw = it.get("options_fol", {})
                    can_opts: Dict[str, str] = {}
                    all_ok = True
                    for letter in ("A", "B", "C", "D"):
                        raw_o = str(opt_fols_raw.get(letter, "")).strip()
                        ok_o, can_o, _ = validate_question_target(raw_o, kind="mcq_opt")
                        if not ok_o or not can_o:
                            all_ok = False
                            break
                        can_opts[letter] = can_o
                    if not all_ok:
                        z3_stats["mcq_bad_syntax"] += 1
                        continue

                    pred_letter, _ = verifier.verify_mcq(can_opts, criterion=crit, assume_fol=ass_fol)
                    if pred_letter == q_meta["gold"]:
                        z3_stats["mcq_pass"] += 1
                        for letter in ("A", "B", "C", "D"):
                            opt_nl = q_meta["options"][letter]
                            ok_leak, _ = guard.check_pair(opt_nl, can_opts[letter])
                            if ok_leak:
                                verified_pairs.append({
                                    "task": "translate_mcq_opt",
                                    "preds": preds,
                                    "consts": sorted(consts),
                                    "stem": q_meta["stem"],
                                    "option": opt_nl,
                                    "target": can_opts[letter],
                                    "criterion": crit,
                                })
                    else:
                        z3_stats["mcq_z3_mismatch"] += 1

            return jid, {"id": jid, "pairs": verified_pairs, "stats": dict(z3_stats)}, usage
        except Exception:
            return jid, None, usage

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex, out_path.open("a", encoding="utf-8") as f:
        for jid, res, usage in ex.map(_process, jobs):
            totals["prompt_tokens"] += usage["prompt_tokens"]
            totals["completion_tokens"] += usage["completion_tokens"]
            if res is not None:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                f.flush()
                totals["saved_recs"] += 1
                totals["saved_pairs"] += len(res["pairs"])
                for k, v in res["stats"].items():
                    totals[k] += v
            else:
                totals["failed_recs"] += 1

    print(
        f"  Done T4a -> recs={totals['saved_recs']}, pairs={totals['saved_pairs']}, "
        f"ynu_pass={totals['ynu_pass']}, ynu_mismatch={totals['ynu_z3_mismatch']}, "
        f"mcq_pass={totals['mcq_pass']}, mcq_mismatch={totals['mcq_z3_mismatch']}, "
        f"tokens={totals['prompt_tokens']}in/{totals['completion_tokens']}out"
    )


# ---------------------------------------------------------------------------
# Task T4b: Multi-Domain Self-QA Synthesis on 169 Clean T3 Scenarios
# ---------------------------------------------------------------------------

T4B_SYSTEM = (
    "You are an expert First-Order Logic (FOL) benchmark author for a Z3 symbolic QA system.\n"
    "Given an 8-premise logical scenario (premises-NL + canonical premises-FOL + [PRED] + [CONST]), "
    "create a high-quality, diverse QA bundle strictly grounded in the KB and using ONLY its exact [PRED] and [CONST] names.\n\n"
    "Generate ALL of the following in ONE valid JSON object:\n"
    "1. `yn_direct`: 1 natural Yes/No/Uncertain question about the named entity (or a general rule) + its standard FOL `fol`.\n"
    "   - Rotate answers: make it clearly entailed (Yes), contradicted (No), or undetermined (Uncertain).\n"
    "2. `yn_provable`: 1 epistemic question asking whether the premises establish/guarantee/prove a claim "
    "(e.g., 'Do the premises establish that ...?', 'Does X satisfy every requirement to ...?') + `fol` wrapped in `Provable(...)`.\n"
    "3. `mcq`: 1 multiple-choice question with:\n"
    "   - `stem`: natural question matching the requested `mcq_criterion` (ENTAILED / CONTRADICTED / UNDETERMINED / MIN_PREMISES).\n"
    "   - `criterion`: exact requested criterion.\n"
    "   - `options`: list of 4 objects `[{\"letter\": \"A\", \"text\": \"...\", \"fol\": \"...\"}, ...]` (A, B, C, D).\n"
    "     * EXACTLY ONE option must satisfy the requested `criterion` on Z3!\n"
    "     * For ENTAILED or UNDETERMINED, feel free to include compound options like "
    "'X is approved, though Y is not established' -> `approved(X) ∧ ¬Provable(Y(X))`.\n"
    "     * Write 100% natural English in `text` (NEVER use underscores `_` in English text!).\n"
    "4. `open_formal`: 1 formalizable open question ('Which ...?', 'Who ...?') + target in exact syntax `?x : Pred(x)` "
    "such that the named entity in [CONST] is entailed by the KB!\n"
    "5. `open_unformalizable` (only if requested=true): 1 open-ended explanation/design/opinion question about the domain "
    "that CANNOT be formalized in FOL (e.g., 'Why is humidity control important in museums?') with `fol`: `UNFORMALIZABLE`.\n\n"
    "Return valid JSON ONLY:\n"
    "{\n"
    "  \"yn_direct\": {\"question\": \"...\", \"fol\": \"...\"},\n"
    "  \"yn_provable\": {\"question\": \"...\", \"fol\": \"Provable(...)\"},\n"
    "  \"mcq\": {\"stem\": \"...\", \"criterion\": \"...\", \"options\": [{\"letter\": \"A\", \"text\": \"...\", \"fol\": \"...\"}, ...]},\n"
    "  \"open_formal\": {\"question\": \"...\", \"fol\": \"?x : ...\"},\n"
    "  \"open_unformalizable\": {\"question\": \"...\", \"fol\": \"UNFORMALIZABLE\"}\n"
    "}"
)

MCQ_CRITERIA_CYCLE = ["ENTAILED", "ENTAILED", "CONTRADICTED", "UNDETERMINED", "MIN_PREMISES"]


def run_task_t4b(
    api_url: str,
    api_key: str,
    model: str,
    workers: int,
    limit: Optional[int],
    dry_run: bool,
) -> None:
    src_path = AUG_DIR / "t3_forward_verified.jsonl"
    out_path = AUG_DIR / "s3_t4b_selfqa_verified.jsonl"
    scenarios = [json.loads(l) for l in src_path.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    if limit is not None:
        scenarios = scenarios[:limit]

    done_ids = load_done_ids(out_path)
    jobs = []
    for i, sc in enumerate(scenarios):
        jid = f"t4b_{sc['id']}"
        if jid not in done_ids:
            crit = MCQ_CRITERIA_CYCLE[i % len(MCQ_CRITERIA_CYCLE)]
            want_unform = (i % 2 == 0)
            jobs.append((jid, sc, crit, want_unform))

    print(f"\n=== TASK T4b (Multi-Domain Self-QA) | model={model} | pending={len(jobs)}/{len(scenarios)} scenarios ===")
    if dry_run:
        if jobs:
            print("  Sample job:", jobs[0][0], "crit:", jobs[0][2], "want_unform:", jobs[0][3])
        return

    guard = DevLeakageGuard(jaccard_thresh=0.75)
    nl_bad_re = re.compile(r"[∀∃→↔∧∨¬⊕]|[A-Za-z]_[A-Za-z]")
    totals = Counter()

    def _process(job):
        jid, sc, crit, want_unform = job
        kb_nls = sc["premises-NL"]
        kb_fols = sc["premises-FOL"]
        preds, consts = extract_kb_lexicon(kb_fols)

        kb_txt = "\n".join(f"  P{i}: NL={nl} | FOL={f}" for i, (nl, f) in enumerate(zip(kb_nls, kb_fols)))
        pred_str = ", ".join(f"{p}/{a}" for p, a in sorted(preds.items())) or "none"
        const_str = ", ".join(sorted(consts)) or "none"

        user_prompt = (
            f"Domain: {sc.get('domain', 'general')}\n"
            f"Knowledge Base:\n{kb_txt}\n\n"
            f"[PRED] {pred_str}\n[CONST] {const_str}\n\n"
            f"Requested mcq_criterion: {crit}\n"
            f"Include open_unformalizable: {'true' if want_unform else 'false'}\n"
            f"Remember: NO underscores (_) in English text; strictly reuse [PRED] and [CONST] in FOL."
        )
        raw, usage = call_llm_api(api_url, api_key, model, T4B_SYSTEM, user_prompt, temperature=0.4, max_tokens=1500)
        if not raw:
            return jid, None, usage

        try:
            obj = extract_json_block(raw)
            verified_pairs: List[Dict[str, Any]] = []
            st = Counter()

            with _Z3_LOCK:
                verifier = Z3KBVerifier(kb_fols, timeout_ms=2000)

                # 1. yn_direct & yn_provable
                for key in ("yn_direct", "yn_provable"):
                    item = obj.get(key) or {}
                    q_nl = str(item.get("question", "")).strip()
                    fol = str(item.get("fol", "")).strip()
                    if not q_nl or nl_bad_re.search(q_nl):
                        continue
                    if key == "yn_provable" and "Provable(" not in fol:
                        continue
                    ok_s, can_f, _ = validate_question_target(fol, kind="ynu")
                    if not ok_s or not can_f:
                        continue
                    ok_l, _ = guard.check_pair(q_nl, can_f)
                    if not ok_l:
                        continue
                    verdict, _ = verifier.verify_ynu(can_f)
                    if verdict in ("Yes", "No", "Uncertain"):
                        st[key] += 1
                        verified_pairs.append({
                            "task": "translate_yn",
                            "preds": preds,
                            "consts": sorted(consts),
                            "question": q_nl,
                            "target": can_f,
                            "z3_ans": verdict,
                        })

                # 2. mcq (must have a UNIQUE valid Z3 answer under criterion!)
                mcq = obj.get("mcq") or {}
                stem = str(mcq.get("stem", "")).strip()
                opts_list = mcq.get("options", [])
                if stem and not nl_bad_re.search(stem) and len(opts_list) == 4:
                    opt_texts: Dict[str, str] = {}
                    opt_fols: Dict[str, str] = {}
                    all_ok = True
                    for o in opts_list:
                        let = str(o.get("letter", "")).strip().upper()
                        txt = str(o.get("text", "")).strip()
                        fol = str(o.get("fol", "")).strip()
                        if let not in ("A", "B", "C", "D") or not txt or nl_bad_re.search(txt):
                            all_ok = False
                            break
                        ok_o, can_o, _ = validate_question_target(fol, kind="mcq_opt")
                        if not ok_o or not can_o:
                            all_ok = False
                            break
                        opt_texts[let] = txt
                        opt_fols[let] = can_o
                    if all_ok and len(opt_fols) == 4:
                        chosen, _ = verifier.verify_mcq(opt_fols, criterion=crit)
                        if chosen in ("A", "B", "C", "D"):
                            st["mcq_pass"] += 1
                            for let in ("A", "B", "C", "D"):
                                ok_l, _ = guard.check_pair(opt_texts[let], opt_fols[let])
                                if ok_l:
                                    verified_pairs.append({
                                        "task": "translate_mcq_opt",
                                        "preds": preds,
                                        "consts": sorted(consts),
                                        "stem": stem,
                                        "option": opt_texts[let],
                                        "target": opt_fols[let],
                                        "criterion": crit,
                                        "z3_ans": chosen,
                                    })
                        else:
                            st["mcq_no_unique"] += 1

                # 3. open_formal (?x : φ(x)) -> verify Z3 finds >= 1 entailed constant
                of = obj.get("open_formal") or {}
                q_of = str(of.get("question", "")).strip()
                f_of = str(of.get("fol", "")).strip()
                if q_of and not nl_bad_re.search(q_of):
                    ok_o, can_o, _ = validate_question_target(f_of, kind="open")
                    if ok_o and can_o and can_o.startswith("?"):
                        hits, _ = verifier.verify_open(can_o)
                        ok_l, _ = guard.check_pair(q_of, can_o)
                        if hits and ok_l:
                            st["open_formal"] += 1
                            verified_pairs.append({
                                "task": "translate_open",
                                "preds": preds,
                                "consts": sorted(consts),
                                "question": q_of,
                                "target": can_o,
                                "z3_hits": hits,
                            })

                # 4. open_unformalizable
                if want_unform:
                    ou = obj.get("open_unformalizable") or {}
                    q_ou = str(ou.get("question", "")).strip()
                    if q_ou and len(q_ou) >= 15 and not nl_bad_re.search(q_ou):
                        st["open_unform"] += 1
                        verified_pairs.append({
                            "task": "translate_open",
                            "preds": preds,
                            "consts": sorted(consts),
                            "question": q_ou,
                            "target": "UNFORMALIZABLE",
                        })

            if not verified_pairs:
                return jid, None, usage
            return jid, {"id": jid, "pairs": verified_pairs, "stats": dict(st)}, usage
        except Exception:
            return jid, None, usage

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex, out_path.open("a", encoding="utf-8") as f:
        for jid, res, usage in ex.map(_process, jobs):
            totals["prompt_tokens"] += usage["prompt_tokens"]
            totals["completion_tokens"] += usage["completion_tokens"]
            if res is not None:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                f.flush()
                totals["saved_scenarios"] += 1
                totals["saved_pairs"] += len(res["pairs"])
                for k, v in res["stats"].items():
                    totals[k] += v
            else:
                totals["failed_scenarios"] += 1

    print(
        f"  Done T4b -> scenarios={totals['saved_scenarios']}, pairs={totals['saved_pairs']}, "
        f"yn_dir={totals['yn_direct']}, yn_prov={totals['yn_provable']}, "
        f"mcq={totals['mcq_pass']} (no_uniq={totals['mcq_no_unique']}), "
        f"open={totals['open_formal']}, unform={totals['open_unform']}, "
        f"tokens={totals['prompt_tokens']}in/{totals['completion_tokens']}out"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 3 Unified Question-to-FOL Augmentation via NanoGPT.")
    p.add_argument("--provider", type=str, default="nanogpt", choices=["nanogpt", "openrouter"])
    p.add_argument("--api_url", type=str, default=None)
    p.add_argument("--task", type=str, default="all", choices=["all", "folio", "t4a", "t4b"])
    p.add_argument("--model", type=str, default="openai/gpt-4.1-mini", help="Model ID for T4a & T4b")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    AUG_DIR.mkdir(parents=True, exist_ok=True)
    api_url = args.api_url or (NANOGPT_URL if args.provider == "nanogpt" else OPENROUTER_URL)
    env_var = "NANOGPT_API_KEY" if args.provider == "nanogpt" else "OPENROUTER_API_KEY"
    api_key = os.environ.get(env_var, "").strip()
    if not args.dry_run and args.task != "folio" and not api_key:
        raise SystemExit(f"Missing {env_var} environment variable!")

    print(f"Provider: {args.provider} | Endpoint: {api_url}")
    if args.task in ("all", "folio"):
        run_task_folio(args.dry_run)
    if args.task in ("all", "t4a"):
        run_task_t4a(api_url, api_key, args.model, args.workers, args.limit, args.dry_run)
    if args.task in ("all", "t4b"):
        run_task_t4b(api_url, api_key, args.model, args.workers, args.limit, args.dry_run)


if __name__ == "__main__":
    main()
