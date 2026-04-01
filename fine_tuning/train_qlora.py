"""
QLoRA fine-tuning for Phi-3.5-mini-instruct on NUST Bank data.

Uses 4-bit quantization + LoRA adapters for memory-efficient
fine-tuning on Colab A100 (or T4 with smaller batch size).

Usage:
    python train_qlora.py --data ../data/synthetic/training_data.json
"""

import os
import sys
import json
import argparse
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.settings import LLM_MODEL_ID


DEFAULT_LORA_CONFIG = {
    "r": 16,
    "lora_alpha": 32,
    "target_modules": [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": "CAUSAL_LM",
}


def format_example(example: dict, tokenizer) -> str:
    """Format a single training example into the chat template."""
    messages = [
        {"role": "system", "content": example["instruction"]},
        {"role": "user", "content": example["input"]},
        {"role": "assistant", "content": example["output"]},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False)


def load_training_data(data_path: str) -> list:
    """Load training data from JSON file."""
    with open(data_path, "r", encoding="utf-8") as f:
        return json.load(f)


def train(
    data_path: str,
    output_dir: str = "./checkpoints/qlora_adapter",
    epochs: int = 5,
    batch_size: int = 4,
    grad_accum: int = 4,
    learning_rate: float = 2e-4,
):
    """Run QLoRA fine-tuning."""
    print(f"📥 Loading model: {LLM_MODEL_ID}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_ID, quantization_config=bnb_config, device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(**DEFAULT_LORA_CONFIG))

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"   Trainable: {trainable/1e6:.1f}M / {total/1e9:.2f}B ({trainable/total*100:.2f}%)")

    print(f"📊 Loading training data from {data_path}")
    raw_data = load_training_data(data_path)
    print(f"   {len(raw_data)} examples loaded")

    formatted = [format_example(ex, tokenizer) for ex in raw_data]
    dataset = Dataset.from_dict({"text": formatted})
    split = dataset.train_test_split(test_size=0.1, seed=42)
    print(f"   Train: {len(split['train'])}, Eval: {len(split['test'])}")

    # Auto-detect: bf16 for A100, fp16 for T4
    use_bf16 = torch.cuda.is_bf16_supported()
    print(f"   Precision: {'bf16' if use_bf16 else 'fp16'}")

    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        warmup_steps=20,
        bf16=use_bf16,
        fp16=not use_bf16,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        report_to="none",
        optim="paged_adamw_8bit",
    )

    trainer = SFTTrainer(
        model=model, args=training_args,
        train_dataset=split["train"], eval_dataset=split["test"],
        processing_class=tokenizer,
    )

    print("\n🚀 Starting QLoRA fine-tuning...")
    trainer.train()

    print(f"\n💾 Saving adapter to {output_dir}")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("✅ Fine-tuning complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--output", type=str, default="./checkpoints/qlora_adapter")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()
    train(data_path=args.data, output_dir=args.output, epochs=args.epochs,
          batch_size=args.batch_size, learning_rate=args.lr)
