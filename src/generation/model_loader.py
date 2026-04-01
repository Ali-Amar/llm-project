"""
LLM model loader for Phi-3.5-mini-instruct.

Supports loading:
- Base model (FP16)
- QLoRA fine-tuned model (merged adapter)
- 4-bit quantized model (for low-VRAM environments)
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config.settings import LLM_MODEL_ID


def load_model(
    model_id: str = LLM_MODEL_ID,
    adapter_path: str = None,
    quantize_4bit: bool = False,
):
    """
    Load the LLM and tokenizer.

    Args:
        model_id: HuggingFace model identifier.
        adapter_path: Path to QLoRA adapter (if fine-tuned).
        quantize_4bit: Whether to use 4-bit quantization.

    Returns:
        Tuple of (model, tokenizer).
    """
    print(f"📥 Loading {model_id}...")

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    load_kwargs = {
        "torch_dtype": torch.float16,
        "device_map": "auto",
    }

    if quantize_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

    # Load QLoRA adapter if provided
    if adapter_path:
        from peft import PeftModel
        print(f"   Loading adapter from {adapter_path}...")
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
        print("   ✅ Adapter merged")

    param_count = sum(p.numel() for p in model.parameters()) / 1e9
    device = next(model.parameters()).device
    print(f"✅ Loaded! {param_count:.2f}B params on {device}")

    return model, tokenizer
