#!/usr/bin/env python3
"""Standalone 4-bit QLoRA fine-tuning script for Latent IR consortium members.

Supports Unsloth (FastLanguageModel) or standard Hugging Face transformers +
bitsandbytes NF4 + PEFT LoRA + TRL SFTTrainer. The resulting adapter directory
plugs directly into configs/hf_consortium.json or '--provider hf-local --adapter-path'.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def load_chat_jsonl(path: Path) -> list[dict]:
    records = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        obj = json.loads(raw)
        msgs = obj.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            raise ValueError(f"{path}:{line_no} missing valid 'messages' list")
        for m in msgs:
            if "role" not in m or "content" not in m:
                raise ValueError(f"{path}:{line_no} message missing role/content")
        records.append(obj)
    return records


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="4-bit QLoRA SFT trainer for Latent IR synthesis.")
    parser.add_argument("--model-id", required=True, help="Hugging Face model ID (e.g. Qwen/Qwen2.5-7B-Instruct).")
    parser.add_argument("--train-jsonl", required=True, help="Path to exported train.jsonl.")
    parser.add_argument("--eval-jsonl", default=None, help="Path to exported eval.jsonl.")
    parser.add_argument("--output-dir", required=True, help="Directory to save the LoRA adapter.")
    parser.add_argument("--backend", choices=["auto", "unsloth", "peft-trl"], default="auto")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Validate corpus and config without loading weights.")
    args = parser.parse_args(argv)

    train_records = load_chat_jsonl(Path(args.train_jsonl))
    eval_records = load_chat_jsonl(Path(args.eval_jsonl)) if args.eval_jsonl and Path(args.eval_jsonl).exists() else []
    if not train_records:
        raise SystemExit(f"No training records found in {args.train_jsonl}")

    resolved_config = {
        "model_id": args.model_id,
        "train_records": len(train_records),
        "eval_records": len(eval_records),
        "output_dir": args.output_dir,
        "backend": args.backend,
        "epochs": args.epochs,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": LORA_TARGET_MODULES,
        "max_seq_len": args.max_seq_len,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "seed": args.seed,
    }
    if args.dry_run:
        print(json.dumps({"dry_run": True, "config": resolved_config}, indent=2))
        return 0

    backend = args.backend
    if backend == "auto":
        try:
            import unsloth  # noqa: F401
            backend = "unsloth"
        except ImportError:
            backend = "peft-trl"

    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    if backend == "unsloth":
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model_id,
            max_seq_length=args.max_seq_len,
            load_in_4bit=True,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=LORA_TARGET_MODULES,
            bias="none",
            random_state=args.seed,
        )
    else:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            quantization_config=bnb_config,
            device_map="auto",
        )
        model = prepare_model_for_kbit_training(model)
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=LORA_TARGET_MODULES,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)

    def _format_example(example):
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            text = tokenizer.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=False)
        else:
            text = "\n\n".join(f"{m['role'].upper()}:\n{m['content']}" for m in example["messages"])
        return {"text": text}

    train_ds = Dataset.from_list([{"messages": r["messages"]} for r in train_records]).map(_format_example)
    eval_ds = (
        Dataset.from_list([{"messages": r["messages"]} for r in eval_records]).map(_format_example)
        if eval_records
        else None
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_cfg = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        logging_steps=5,
        save_strategy="epoch",
        seed=args.seed,
        max_length=args.max_seq_len,
        dataset_text_field="text",
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=sft_cfg,
    )
    trainer.train()
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    (out_dir / "training_config.json").write_text(json.dumps(resolved_config, indent=2) + "\n", encoding="utf-8")
    print(f"Saved QLoRA adapter to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
