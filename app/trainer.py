"""
app/trainer.py
──────────────────────────────────────────────────────────────
GPU QLoRA Fine-Tuning Pipeline  (Windows Compatible)
──────────────────────────────────────────────────────────────
Uses HuggingFace transformers + PEFT (no Unsloth dependency).
Trains Phi-3-mini or Mistral-7B on your corpus articles using
4-bit QLoRA so it fits in 4 GB VRAM (GTX 1650).

After training, the model lives at ./fine_tuned_model/
and is used automatically by the Rewriter Studio.

Dependencies (already installed via requirements):
  pip install transformers peft accelerate bitsandbytes trl datasets torch
  # torch must be CUDA build: --index-url https://download.pytorch.org/whl/cu121
"""

import json
from pathlib import Path

CORPUS_DATA_DIR  = "corpus_data"
MODEL_OUTPUT_DIR = "fine_tuned_model"

# Default base model — fits comfortably in 4 GB with 4-bit QLoRA
DEFAULT_BASE_MODEL = "microsoft/Phi-3-mini-4k-instruct"


# ─────────────────────────────────────────────────────────────
# 1. Build training dataset from corpus articles
# ─────────────────────────────────────────────────────────────

def build_training_examples(limit: int = None) -> list:
    """
    Convert scanned article JSON files into instruction-tuning examples.
    Each paragraph of ≥50 words becomes one training example.
    The model learns to produce text IN THE STYLE of your human authors.
    """
    examples = []
    corpus_dir = Path(CORPUS_DATA_DIR)
    json_files = list(corpus_dir.glob("*.json"))
    if limit:
        json_files = json_files[:limit]

    for fpath in json_files:
        with open(fpath, encoding="utf-8") as f:
            data = json.load(f)
        full_text = data.get("full_text", "")
        if not full_text:
            continue
        paras = [p.strip() for p in full_text.split("\n") if len(p.split()) >= 50]
        for para in paras[:20]:   # max 20 per article
            examples.append({
                "instruction": (
                    "Rewrite the following academic paragraph in natural, clear, "
                    "human-authored scientific writing. Preserve all technical terms, "
                    "numbers, and in-text citations exactly."
                ),
                "input": para,
                "output": para,  # self-supervised: teach style, not content
            })
    return examples


def format_alpaca(ex: dict, eos_token: str = "") -> str:
    return (
        f"### Instruction:\n{ex['instruction']}\n\n"
        f"### Input:\n{ex['input']}\n\n"
        f"### Response:\n{ex['output']}{eos_token}"
    )


# ─────────────────────────────────────────────────────────────
# 2. Training loop (HuggingFace PEFT / QLoRA, Windows-compatible)
# ─────────────────────────────────────────────────────────────

def run_fine_tuning(
    base_model: str = DEFAULT_BASE_MODEL,
    limit: int = None,
    epochs: int = 1,
    progress_callback=None,
) -> str:
    """
    Fine-tune the base model on the corpus using QLoRA.

    Returns the path to the saved model directory.
    """
    def log(msg):
        print(f"[TRAINER] {msg}")
        if progress_callback:
            progress_callback(msg)

    # ── Check GPU ─────────────────────────────────────────────
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected.\n\n"
            "Fix: Install the CUDA build of PyTorch for Python 3.11:\n"
            "  python -m pip install torch --index-url https://download.pytorch.org/whl/cu121\n\n"
            "Then restart the Streamlit app."
        )
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1024**3
    log(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)")
    log(f"Base model: {base_model}")

    # ── Load model in 4-bit ───────────────────────────────────
    from transformers import (
        AutoTokenizer, AutoModelForCausalLM,
        TrainingArguments, BitsAndBytesConfig,
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from datasets import Dataset
    from trl import SFTTrainer

    log("Loading tokenizer…")
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    log("Loading model in 4-bit QLoRA…")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    # ── LoRA adapters ─────────────────────────────────────────
    log("Applying LoRA adapters…")
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ── Dataset ───────────────────────────────────────────────
    log("Building training dataset…")
    raw = build_training_examples(limit)
    log(f"Training examples: {len(raw)}")
    texts = [format_alpaca(e, tokenizer.eos_token) for e in raw]
    dataset = Dataset.from_dict({"text": texts})

    # ── Train ─────────────────────────────────────────────────
    log("Starting training…")
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=1024,
        args=TrainingArguments(
            output_dir=MODEL_OUTPUT_DIR,
            num_train_epochs=epochs,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            fp16=True,
            logging_steps=10,
            save_strategy="no",
            report_to="none",
            warmup_ratio=0.05,
            lr_scheduler_type="cosine",
        ),
    )
    trainer.train()

    # ── Save ─────────────────────────────────────────────────
    log(f"Saving model to ./{MODEL_OUTPUT_DIR}/…")
    model.save_pretrained(MODEL_OUTPUT_DIR)
    tokenizer.save_pretrained(MODEL_OUTPUT_DIR)
    log("✅ Fine-tuning complete!")
    return MODEL_OUTPUT_DIR


# ─────────────────────────────────────────────────────────────
# 3. Inference with the fine-tuned model
# ─────────────────────────────────────────────────────────────

def generate_with_finetuned(prompt: str) -> str:
    """Use the locally trained model for inference."""
    model_dir = Path(MODEL_OUTPUT_DIR)
    if not model_dir.exists():
        return ""
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        from peft import PeftModel

        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        base = AutoModelForCausalLM.from_pretrained(
            model_dir,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True,
                                                   bnb_4bit_compute_dtype=torch.float16),
            device_map="auto",
        )
        model = PeftModel.from_pretrained(base, model_dir)
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        out = model.generate(**inputs, max_new_tokens=512, do_sample=True, temperature=0.7)
        decoded = tokenizer.decode(out[0], skip_special_tokens=True)
        if "### Response:" in decoded:
            decoded = decoded.split("### Response:")[-1].strip()
        return decoded
    except Exception as e:
        print(f"[TRAINER] Inference error: {e}")
        return ""
