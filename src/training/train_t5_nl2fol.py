"""
Multi-Stage Fine-Tuning Script for T5 / Flan-T5 NL-to-FOL (DS310.R11).

Designed for Kaggle T4x2 DDP (`torchrun --nproc_per_node=2 src/train_t5_nl2fol.py ...`)
and single-GPU / local runs. Supports Stage 1, Stage 2 (Sequential Lexicon), and Stage 3 (Question-to-FOL).

Key T4 + Flan-T5 Stability Protections:
  - Pure FP32 (`fp16=False`, `bf16=False`) to eliminate Flan-T5 FP16 NaN loss on T4
  - Adafactor optimizer + gradient checkpointing (low VRAM, fits flan-t5-base & flan-t5-large on 15GB T4)
  - Automatic Unicode FOL special token registration + embedding resize (idempotent across stages)
  - Zero dependency on HuggingFace `datasets` library (pure PyTorch Dataset reading JSONL directly)
  - Full Experiment 1 evaluation (BLEU-4, EM, LE via Z3, SVR) + resource profiling on Rank 0 after training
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
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoConfig,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

from evaluation.eval_nl2fol import check_logical_equivalence, evaluate_predictions, profile_model_resources

FOL_SPECIAL_TOKENS = [
    "∀", "∃", "¬", "∧", "∨", "→", "↔", "⊕",
    "≥", "≤", "≠",
    "Provable", "UNSTATED", "UNFORMALIZABLE",
]


def load_jsonl_pairs(path: Path, task_prefix: str = "translate_nl_to_fol: ") -> List[Tuple[str, str]]:
    """Load either {'nl','fol'} or {'input','target'} JSONL records uniformly."""
    pairs: List[Tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if "input" in row and "target" in row:
                inp = str(row["input"]).strip()
                tgt = str(row["target"]).strip()
            else:
                nl = str(row.get("nl") or row.get("NL") or "").strip()
                tgt = str(row.get("fol") or row.get("FOL") or "").strip()
                inp = f"{task_prefix}{nl}" if task_prefix else nl
            if inp and tgt:
                pairs.append((inp, tgt))
    return pairs


class Seq2SeqJSONLDataset(Dataset):
    def __init__(
        self,
        pairs: List[Tuple[str, str]],
        tokenizer,
        max_source_length: int = 256,
        max_target_length: int = 256,
    ):
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        src, tgt = self.pairs[idx]
        model_inputs = self.tokenizer(
            src,
            max_length=self.max_source_length,
            truncation=True,
        )
        labels = self.tokenizer(
            text_target=tgt,
            max_length=self.max_target_length,
            truncation=True,
        )["input_ids"]
        model_inputs["labels"] = labels
        return model_inputs


def ensure_fol_tokens(tokenizer, model) -> int:
    """Add missing Unicode FOL symbols and resize embeddings idempotently."""
    existing = set(tokenizer.get_vocab().keys())
    to_add = [tok for tok in FOL_SPECIAL_TOKENS if tok not in existing]
    added = 0
    if to_add:
        added = tokenizer.add_tokens(to_add)
    if len(tokenizer) != model.get_input_embeddings().weight.shape[0]:
        model.resize_token_embeddings(len(tokenizer))
    return added


@torch.inference_mode()
def generate_predictions(
    model,
    tokenizer,
    eval_pairs: List[Tuple[str, str]],
    batch_size: int = 32,
    max_source_length: int = 256,
    max_target_length: int = 256,
    num_beams: int = 4,
) -> List[str]:
    model.eval()
    device = next(model.parameters()).device
    preds: List[str] = []

    for i in range(0, len(eval_pairs), batch_size):
        batch_inputs = [p[0] for p in eval_pairs[i : i + batch_size]]
        enc = tokenizer(
            batch_inputs,
            max_length=max_source_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to(device)
        out_ids = model.generate(
            **enc,
            max_new_tokens=max_target_length,
            num_beams=num_beams,
            early_stopping=True,
        )
        decoded = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
        preds.extend([d.strip() for d in decoded])
    return preds


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune T5/Flan-T5 for NL-to-FOL (Kaggle T4x2 ready).")
    p.add_argument("--stage", type=str, default="stage1", choices=["stage1", "stage2", "stage3"])
    p.add_argument("--model_name_or_path", type=str, default="google/flan-t5-base")
    p.add_argument("--train_file", type=str, required=True)
    p.add_argument("--eval_file", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--task_prefix", type=str, default="translate_nl_to_fol: ")

    p.add_argument("--num_train_epochs", type=float, default=3.0)
    p.add_argument("--per_device_train_batch_size", type=int, default=16)
    p.add_argument("--per_device_eval_batch_size", type=int, default=32)
    p.add_argument("--gradient_accumulation_steps", type=int, default=2)
    p.add_argument("--learning_rate", type=float, default=3e-4)
    p.add_argument("--warmup_ratio", type=float, default=0.06)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--max_source_length", type=int, default=256)
    p.add_argument("--max_target_length", type=int, default=256)
    p.add_argument("--num_beams", type=int, default=4)
    p.add_argument("--optim", type=str, default="adamw_torch", choices=["adafactor", "adamw_torch"])
    p.add_argument("--gradient_checkpointing", action="store_true", default=True)
    p.add_argument("--no_gradient_checkpointing", action="store_false", dest="gradient_checkpointing")
    p.add_argument("--logging_steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_train_samples", type=int, default=None, help="Optional cap for quick smoke test")
    p.add_argument("--max_eval_samples", type=int, default=None, help="Optional cap for quick smoke test")
    p.add_argument("--skip_final_eval", action="store_true", help="Skip beam generation & Z3 eval after training")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    is_main_process = local_rank in (-1, 0)

    out_dir = Path(args.output_dir)
    if is_main_process:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"=== Starting {args.stage.upper()} | Model: {args.model_name_or_path} | Optim: {args.optim} ===")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    config = AutoConfig.from_pretrained(args.model_name_or_path)
    # CRITICAL FIX for Flan-T5 + transformers v5:
    # Flan-T5 stores untied shared.weight & lm_head.weight even though its legacy config sets
    # tie_word_embeddings=True. Leaving it True causes resize_token_embeddings() to overwrite
    # lm_head.weight with shared.weight (exploding initial loss to >600) and drops lm_head on save!
    if getattr(config, "model_type", "") == "t5" and (
        "flan" in args.model_name_or_path.lower() or not getattr(config, "scale_decoder_outputs", True)
    ):
        config.tie_word_embeddings = False

    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name_or_path, config=config)
    # In T5, encoder.embed_tokens & decoder.embed_tokens MUST share model.shared.weight
    # (only lm_head.weight is untied in Flan-T5). In transformers v5, setting tie_word_embeddings=False
    # leaves encoder/decoder embed_tokens untied & randomly initialized, making shared.weight unused in DDP!
    if hasattr(model, "shared"):
        if hasattr(model, "encoder") and hasattr(model.encoder, "embed_tokens"):
            model.encoder.embed_tokens.weight = model.shared.weight
        if hasattr(model, "decoder") and hasattr(model.decoder, "embed_tokens"):
            model.decoder.embed_tokens.weight = model.shared.weight
    if hasattr(model, "lm_head") and hasattr(model, "shared"):
        if model.lm_head.weight.data_ptr() != model.shared.weight.data_ptr():
            model.config.tie_word_embeddings = False

    added_toks = ensure_fol_tokens(tokenizer, model)

    if is_main_process and hasattr(model, "lm_head") and hasattr(model, "shared"):
        tied = model.lm_head.weight.data_ptr() == model.shared.weight.data_ptr()
        print(
            f"Weight check -> tie_word_embeddings={model.config.tie_word_embeddings} | "
            f"actually_tied={tied} | shared_rms={model.shared.weight.detach().pow(2).mean().sqrt().item():.4f} | "
            f"lm_head_rms={model.lm_head.weight.detach().pow(2).mean().sqrt().item():.4f}"
        )

    if args.gradient_checkpointing:
        model.config.use_cache = False

    train_pairs = load_jsonl_pairs(Path(args.train_file), task_prefix=args.task_prefix)
    eval_pairs = load_jsonl_pairs(Path(args.eval_file), task_prefix=args.task_prefix)

    if args.max_train_samples:
        train_pairs = train_pairs[: args.max_train_samples]
    if args.max_eval_samples:
        eval_pairs = eval_pairs[: args.max_eval_samples]

    if is_main_process:
        print(f"Added FOL tokens: {added_toks} | Vocab size: {len(tokenizer)}")
        print(f"Train samples: {len(train_pairs)} | Eval samples: {len(eval_pairs)}")

    train_ds = Seq2SeqJSONLDataset(train_pairs, tokenizer, args.max_source_length, args.max_target_length)
    eval_ds = Seq2SeqJSONLDataset(eval_pairs, tokenizer, args.max_source_length, args.max_target_length)
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, pad_to_multiple_of=8)

    # Compatibility across transformers v4.x and v5.x
    ta_params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"

    world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
    eff_batch = max(1, args.per_device_train_batch_size * args.gradient_accumulation_steps * world_size)
    total_steps = max(1, int((len(train_pairs) / eff_batch) * args.num_train_epochs))
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    train_kwargs = {
        "output_dir": str(out_dir),
        eval_key: "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "num_train_epochs": args.num_train_epochs,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "warmup_steps": warmup_steps,
        "weight_decay": args.weight_decay,
        "max_grad_norm": 1.0,
        "optim": args.optim,
        # Pure FP32 for 100% NaN-free stability on Flan-T5 + Kaggle T4
        "fp16": False,
        "bf16": False,
        "gradient_checkpointing": args.gradient_checkpointing,
        "gradient_checkpointing_kwargs": {"use_reentrant": False} if args.gradient_checkpointing else None,
        "ddp_find_unused_parameters": True,
        "logging_steps": args.logging_steps,
        "report_to": "none",
        "seed": args.seed,
        "dataloader_num_workers": 2,
    }
    # Keep only arguments accepted by the installed transformers version (drop None optional kwargs)
    train_kwargs = {k: v for k, v in train_kwargs.items() if k in ta_params and v is not None}
    training_args = Seq2SeqTrainingArguments(**train_kwargs)

    trainer_params = inspect.signature(Seq2SeqTrainer.__init__).parameters
    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_ds,
        "eval_dataset": eval_ds,
        "data_collator": collator,
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Seq2SeqTrainer(**trainer_kwargs)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    trainer.train()

    best_dir = out_dir / "best_model"
    if is_main_process:
        trainer.save_model(str(best_dir))
        tokenizer.save_pretrained(str(best_dir))
        print(f"Saved best model & tokenizer to: {best_dir}")

        if not args.skip_final_eval:
            print("\n=== Running Full Experiment 1 Evaluation (BLEU-4, EM, LE, SVR) on Eval Set ===")
            # Re-enable cache for faster beam generation
            unwrapped = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
            unwrapped.config.use_cache = True
            preds = generate_predictions(
                unwrapped,
                tokenizer,
                eval_pairs,
                batch_size=args.per_device_eval_batch_size,
                max_source_length=args.max_source_length,
                max_target_length=args.max_target_length,
                num_beams=args.num_beams,
            )
            golds = [p[1] for p in eval_pairs]
            metrics = evaluate_predictions(preds, golds)
            resources = profile_model_resources(unwrapped, precision_str="fp32")

            # Save predictions with per-sample LE status for error analysis
            pred_path = out_dir / "dev_predictions.jsonl"
            with pred_path.open("w", encoding="utf-8") as f:
                for (inp, gold), pred in zip(eval_pairs, preds):
                    le_st = check_logical_equivalence(pred, gold)
                    f.write(
                        json.dumps(
                            {"input": inp, "gold": gold, "pred": pred, "le_status": le_st},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

            full_report = {
                "stage": args.stage,
                "base_model": args.model_name_or_path,
                "train_samples": len(train_pairs),
                "eval_samples": len(eval_pairs),
                "metrics": metrics,
                "resources": resources,
                "hyperparams": {
                    "epochs": args.num_train_epochs,
                    "per_device_batch_size": args.per_device_train_batch_size,
                    "grad_accum": args.gradient_accumulation_steps,
                    "learning_rate": args.learning_rate,
                    "optim": args.optim,
                    "num_beams": args.num_beams,
                },
            }
            (out_dir / "eval_metrics.json").write_text(
                json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(json.dumps(full_report, ensure_ascii=False, indent=2))

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
