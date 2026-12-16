"""
QLoRA 4-bit Fine-Tuning Script for Qwen3-4B Whole-Problem NL-to-FOL (DS310.R11).

Designed for Kaggle T4x2 DDP (`torchrun --nproc_per_node=2 src/train_qwen_fol.py ...`):
  - 4-bit NF4 quantization (`bitsandbytes`) pinned to local rank (`device_map={'': local_rank}`)
  - Rank-Stabilized LoRA (`rsLoRA`, r=16, alpha=32) across all 7 attention + MLP linear layers
  - Assistant-only loss masking (prompt tokens masked with -100, matching CoTu Appendix A)
  - `enable_thinking=False` for fast, clean, deterministic JSON FOL output on T4
  - Full Experiment 1 evaluation (`BLEU-4, EM, LE, SVR`) on all 802 `dev_100` premises on Rank 0
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_SRC_ROOT = str(_Path(__file__).resolve().parent.parent)
if _SRC_ROOT not in _sys.path:
    _sys.path.insert(0, _SRC_ROOT)

import argparse
import inspect
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    set_seed,
)

from data.build_whole_problem_fol import WHOLE_SYSTEM_PROMPT
from evaluation.eval_nl2fol import evaluate_predictions
from logic.fol_parser import parse_and_canonicalize


def render_prompt_ids(tokenizer, messages: List[Dict[str, str]]) -> List[int]:
    """Render system+user chat prompt with `enable_thinking=False` (fallback safe)."""
    try:
        txt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        txt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return tokenizer(txt, add_special_tokens=False)["input_ids"]


class WholeProblemSFTDataset(Dataset):
    def __init__(self, path: Path, tokenizer, max_length: int = 2048):
        self.samples: List[Dict[str, List[int]]] = []
        eos_id = tokenizer.eos_token_id
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            msgs = row["messages"]
            prompt_ids = render_prompt_ids(tokenizer, msgs[:-1])
            ans_ids = tokenizer(msgs[-1]["content"], add_special_tokens=False)["input_ids"]
            if eos_id is not None and (not ans_ids or ans_ids[-1] != eos_id):
                ans_ids = ans_ids + [eos_id]

            input_ids = prompt_ids + ans_ids
            labels = [-100] * len(prompt_ids) + ans_ids
            if len(input_ids) > max_length:
                input_ids = input_ids[:max_length]
                labels = labels[:max_length]
            # Skip if assistant part was completely truncated
            if any(x != -100 for x in labels):
                self.samples.append({
                    "input_ids": input_ids,
                    "attention_mask": [1] * len(input_ids),
                    "labels": labels,
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        return self.samples[idx]


class CausalPadCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        b_ids, b_mask, b_lbl = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            b_ids.append(f["input_ids"] + [self.pad_token_id] * pad)
            b_mask.append(f["attention_mask"] + [0] * pad)
            b_lbl.append(f["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(b_ids, dtype=torch.long),
            "attention_mask": torch.tensor(b_mask, dtype=torch.long),
            "labels": torch.tensor(b_lbl, dtype=torch.long),
        }


def extract_json_obj(text: str) -> Optional[Dict[str, Any]]:
    t = text.strip()
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()
    if "```" in t:
        m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", t, flags=re.S)
        if m:
            t = m.group(1).strip()
    start, end = t.find("{"), t.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(t[start : end + 1])
        except Exception:
            return None
    return None


@torch.no_grad()
def generate_whole_json(
    model,
    tokenizer,
    user_prompt: str,
    max_new_tokens: int = 768,
) -> Tuple[Optional[Dict[str, Any]], str]:
    device = next(model.parameters()).device
    msgs = [
        {"role": "system", "content": WHOLE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    prompt_ids = render_prompt_ids(tokenizer, msgs)
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = model.generate(
        input_ids=inp,
        attention_mask=torch.ones_like(inp),
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    gen_ids = out[0][len(prompt_ids) :]
    raw = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return extract_json_obj(raw), raw


def evaluate_dev100_whole(model, tokenizer, dev_whole_path: Path, out_dir: Path) -> Dict[str, Any]:
    """Run whole-problem translation on all 100 dev_100 records (802 premises) and score Experiment 1."""
    model.eval()
    model.config.use_cache = True
    recs = [json.loads(l) for l in dev_whole_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    all_preds: List[str] = []
    all_golds: List[str] = []
    pred_rows: List[Dict[str, Any]] = []
    json_ok = 0

    for i, r in enumerate(recs, 1):
        obj, raw = generate_whole_json(model, tokenizer, r["user"], max_new_tokens=768)
        golds = r["premises_fol"]
        p_fols = obj.get("premises_fol", []) if isinstance(obj, dict) else []
        if isinstance(p_fols, list) and len(p_fols) == len(golds):
            json_ok += 1
        # Pad or trim to exact length so every gold premise is scored fairly
        aligned = [str(p_fols[j]).strip() if j < len(p_fols) else "" for j in range(len(golds))]
        for nl, g, pr in zip(r["premises_nl"], golds, aligned):
            all_golds.append(g)
            all_preds.append(pr)
            pred_rows.append({"rec_id": r["id"], "nl": nl, "gold": g, "pred": pr})
        if i % 20 == 0 or i == len(recs):
            print(f"  [Eval dev_100] {i}/{len(recs)} records (exact JSON len match: {json_ok}/{i})")

    metrics = evaluate_predictions(all_preds, all_golds)
    metrics["whole_record_json_exact_len_pct"] = round(100.0 * json_ok / max(1, len(recs)), 2)

    (out_dir / "eval_metrics_dev100.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (out_dir / "dev100_predictions.jsonl").open("w", encoding="utf-8") as f:
        for row in pred_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return metrics


def main() -> None:
    p = argparse.ArgumentParser(description="QLoRA 4-bit Fine-Tuning for Qwen3-4B Whole-Problem FOL.")
    p.add_argument("--model_name", type=str, default="Qwen/Qwen3.5-4B")
    p.add_argument("--train_file", type=str, required=True)
    p.add_argument("--val_file", type=str, required=True)
    p.add_argument("--dev_whole_file", type=str, default="")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--num_train_epochs", type=float, default=2.0)
    p.add_argument("--per_device_train_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=4)
    p.add_argument("--learning_rate", type=float, default=2e-4)
    p.add_argument("--max_length", type=int, default=2048)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = local_rank == 0

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if is_main:
        print(f"=== Qwen3-4B QLoRA Fine-Tuning | Model: {args.model_name} | GPUs: {world_size} ===")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            quantization_config=bnb_config,
            device_map={"": local_rank} if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
    except Exception:
        from transformers import Qwen3_5ForCausalLM

        model = Qwen3_5ForCausalLM.from_pretrained(
            args.model_name,
            quantization_config=bnb_config,
            device_map={"": local_rank} if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        use_rslora=True,
        target_modules="all-linear",
    )
    model = get_peft_model(model, lora_cfg)
    if is_main:
        model.print_trainable_parameters()

    train_ds = WholeProblemSFTDataset(Path(args.train_file), tokenizer, max_length=args.max_length)
    val_ds = WholeProblemSFTDataset(Path(args.val_file), tokenizer, max_length=args.max_length)
    if is_main:
        print(f"Train whole-problem samples: {len(train_ds)} | Val samples: {len(val_ds)}")

    eff_batch = max(1, args.per_device_train_batch_size * args.gradient_accumulation_steps * world_size)
    total_steps = max(1, int((len(train_ds) / eff_batch) * args.num_train_epochs))
    warmup_steps = max(1, int(total_steps * 0.05))

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    train_kwargs: Dict[str, Any] = {
        "output_dir": str(out_dir),
        "num_train_epochs": args.num_train_epochs,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_steps": warmup_steps,
        "weight_decay": 0.01,
        "optim": "paged_adamw_8bit",
        "fp16": torch.cuda.is_available(),
        "bf16": False,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": 25,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "ddp_find_unused_parameters": False,
        "report_to": "none",
        "dataloader_num_workers": 2,
        "remove_unused_columns": False,
    }
    if "eval_strategy" in ta_params:
        train_kwargs["eval_strategy"] = "epoch"
    else:
        train_kwargs["evaluation_strategy"] = "epoch"
    train_kwargs = {k: v for k, v in train_kwargs.items() if k in ta_params}

    trainer = Trainer(
        model=model,
        args=TrainingArguments(**train_kwargs),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=CausalPadCollator(tokenizer.pad_token_id),
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    trainer.train()

    if is_main:
        best_dir = out_dir / "best_adapter"
        trainer.model.save_pretrained(str(best_dir))
        tokenizer.save_pretrained(str(best_dir))
        peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
        print(f"\nSaved best QLoRA adapter & tokenizer to: {best_dir} (Peak VRAM: {peak_mb} MB)")

        if args.dev_whole_file and Path(args.dev_whole_file).exists():
            print("\n=== Running Full Experiment 1 Evaluation on dev_100 (100 records / 802 premises) ===")
            unwrapped = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
            metrics = evaluate_dev100_whole(unwrapped, tokenizer, Path(args.dev_whole_file), out_dir)
            print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
