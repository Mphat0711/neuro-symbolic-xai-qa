"""
Stage 3 End-to-End Question-to-FOL + Z3 QA Evaluator on `dev_100_questions_eval.json` (DS310.R11).

Evaluates a fine-tuned Stage 3 Flan-T5 checkpoint on:
  - 169 Yes/No/Uncertain (YNU) questions (`translate_yn:`)
  - 30 Multiple-Choice (MCQ) questions (`translate_mcq_opt:`, 4 options A/B/C/D + Lazy Activation)
  - Computes Question SVR (%) and Live Z3 Execution Accuracy (%) against gold answers.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_SRC_ROOT = str(_Path(__file__).resolve().parent.parent)
if _SRC_ROOT not in _sys.path:
    _sys.path.insert(0, _SRC_ROOT)

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from data.build_stage3_full import format_q_input
from logic.z3_solver import Z3KBVerifier, validate_question_target


def detect_mcq_criterion(stem: str) -> str:
    """
    Lightweight general criterion classifier on the MCQ stem ONLY (never sees options A-D).
    Works in tandem with Z3 Lazy Activation (when 1 option is ENTAILED, ENTAILED/STRONGEST/MIN_PREMISES
    all converge identically).
    """
    s = stem.lower()
    if any(k in s for k in ("fewest premises", "minimum premises", "least premises", "smallest number of premises")):
        return "MIN_PREMISES"
    if any(k in s for k in ("strongest", "most specific", "most comprehensive")):
        return "STRONGEST"
    if any(k in s for k in ("contradict", "must be false", "cannot be true", "inconsistent with", "false according")):
        return "CONTRADICTED"
    if any(k in s for k in ("undetermined", "cannot be determined", "neither", "not established", "uncertain")):
        return "UNDETERMINED"
    return "ENTAILED"


@torch.no_grad()
def batch_generate(
    model,
    tokenizer,
    inputs: List[str],
    batch_size: int = 32,
    max_source_length: int = 320,
    max_target_length: int = 192,
    num_beams: int = 4,
) -> List[str]:
    device = next(model.parameters()).device
    preds: List[str] = []
    for i in range(0, len(inputs), batch_size):
        batch = inputs[i : i + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_source_length,
        ).to(device)
        out = model.generate(
            **enc,
            max_new_tokens=max_target_length,
            num_beams=num_beams,
            early_stopping=True,
        )
        preds.extend(tokenizer.batch_decode(out, skip_special_tokens=True))
    return [p.strip() for p in preds]


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate Stage 3 Question-to-FOL + Z3 QA Accuracy.")
    p.add_argument("--model_dir", type=str, required=True)
    p.add_argument("--eval_json", type=str, required=True)
    p.add_argument("--output_json", type=str, required=True)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_beams", type=int, default=4)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(args.model_dir)
    if hasattr(mdl, "encoder") and hasattr(mdl, "shared"):
        mdl.encoder.embed_tokens.weight = mdl.shared.weight
        mdl.decoder.embed_tokens.weight = mdl.shared.weight
    mdl = mdl.to(device)
    mdl.eval()
    mdl.config.use_cache = True

    items = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
    ynu_items = [x for x in items if x["type"] == "YNU"]
    mcq_items = [x for x in items if x["type"] == "MCQ"]

    # 1. Translate all YNU questions in batch
    ynu_inputs = [
        format_q_input("translate_yn", x["preds"], x["consts"], question=x["question"])
        for x in ynu_items
    ]
    ynu_preds = batch_generate(mdl, tok, ynu_inputs, batch_size=args.batch_size, num_beams=args.num_beams)

    # 2. Translate all MCQ options (4 per MCQ) in batch
    mcq_inputs: List[str] = []
    for x in mcq_items:
        for let in ("A", "B", "C", "D"):
            mcq_inputs.append(
                format_q_input("translate_mcq_opt", x["preds"], x["consts"], stem=x["stem"], option=x["options"][let])
            )
    mcq_preds_flat = batch_generate(mdl, tok, mcq_inputs, batch_size=args.batch_size, num_beams=args.num_beams)

    # 3. Execute on Z3 Solver
    stats = Counter()
    samples_log = []

    for x, pred_fol in zip(ynu_items, ynu_preds):
        ok_syn, can_f, _ = validate_question_target(pred_fol, kind="ynu")
        if ok_syn and can_f:
            stats["ynu_svr_ok"] += 1
            verdict, _ = Z3KBVerifier(x["kb_fols"], timeout_ms=2000).verify_ynu(can_f)
        else:
            verdict = "SYNTAX_ERROR"
        correct = (verdict == x["gold"])
        if correct:
            stats["ynu_correct"] += 1
        stats[f"ynu_verdict_{verdict}"] += 1
        samples_log.append({
            "id": x["id"],
            "type": "YNU",
            "question": x["question"],
            "pred_fol": pred_fol,
            "z3_verdict": verdict,
            "gold": x["gold"],
            "correct": correct,
        })

    for idx, x in enumerate(mcq_items):
        chunk = mcq_preds_flat[idx * 4 : (idx + 1) * 4]
        opt_fols: Dict[str, str] = {}
        all_ok = True
        for let, raw_f in zip(("A", "B", "C", "D"), chunk):
            ok_o, can_o, _ = validate_question_target(raw_f, kind="mcq_opt")
            if ok_o and can_o:
                stats["mcq_opt_svr_ok"] += 1
                opt_fols[let] = can_o
            else:
                all_ok = False
        crit = detect_mcq_criterion(x["stem"])
        if all_ok and len(opt_fols) == 4:
            stats["mcq_full_svr_ok"] += 1
            chosen, _ = Z3KBVerifier(x["kb_fols"], timeout_ms=2000).verify_mcq(opt_fols, criterion=crit)
        else:
            chosen = None
        correct = (chosen == x["gold"])
        if correct:
            stats["mcq_correct"] += 1
        samples_log.append({
            "id": x["id"],
            "type": "MCQ",
            "stem": x["stem"],
            "criterion": crit,
            "opt_fols": dict(zip(("A", "B", "C", "D"), chunk)),
            "z3_choice": chosen,
            "gold": x["gold"],
            "correct": correct,
        })

    n_ynu = len(ynu_items)
    n_mcq = len(mcq_items)
    n_all = n_ynu + n_mcq
    report = {
        "YNU": {
            "total": n_ynu,
            "SVR_pct": round(100.0 * stats["ynu_svr_ok"] / max(1, n_ynu), 2),
            "Z3_Acc_pct": round(100.0 * stats["ynu_correct"] / max(1, n_ynu), 2),
            "correct": stats["ynu_correct"],
        },
        "MCQ": {
            "total": n_mcq,
            "Opt_SVR_pct": round(100.0 * stats["mcq_opt_svr_ok"] / max(1, n_mcq * 4), 2),
            "Full4_SVR_pct": round(100.0 * stats["mcq_full_svr_ok"] / max(1, n_mcq), 2),
            "Z3_Acc_pct": round(100.0 * stats["mcq_correct"] / max(1, n_mcq), 2),
            "correct": stats["mcq_correct"],
        },
        "Overall": {
            "total": n_all,
            "Z3_Acc_pct": round(100.0 * (stats["ynu_correct"] + stats["mcq_correct"]) / max(1, n_all), 2),
            "correct": stats["ynu_correct"] + stats["mcq_correct"],
        },
        "details": dict(stats),
    }

    out_path = Path(args.output_json)
    out_path.write_text(json.dumps({"metrics": report, "samples": samples_log}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== STAGE 3 END-TO-END QUESTION-TO-FOL + Z3 QA EVALUATION ===")
    print(json.dumps(report, indent=2))
    print("\n=== SAMPLE PREDICTIONS (first 6) ===")
    for s in samples_log[:6]:
        print(f"  [{s['id']}] {s['type']} | gold={s['gold']} | z3={s.get('z3_verdict', s.get('z3_choice'))} | ok={s['correct']}")
        if s["type"] == "YNU":
            print(f"     Q   : {s['question']}")
            print(f"     FOL : {s['pred_fol']}")


if __name__ == "__main__":
    main()
