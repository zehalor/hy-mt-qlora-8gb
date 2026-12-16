"""Shared local model loading and assistant-only training examples."""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from translator import make_prompt

BASE = ROOT / "models" / "Hy-MT2-1.8B-HF"


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load_base():
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, local_files_only=True, dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16),
        device_map={"": 0}, attn_implementation="sdpa")
    return model, tokenizer


def prompt_ids(tokenizer, row):
    prompt = make_prompt(row["text"], row["source"], row["target"], [])
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                         add_generation_prompt=True, tokenize=True,
                                         return_dict=False)


def encode(tokenizer, row, max_length=256, pad=False):
    prompt = prompt_ids(tokenizer, row)
    answer = tokenizer.encode(row["reference"], add_special_tokens=False) + [tokenizer.eos_token_id]
    ids = prompt + answer
    if len(ids) > max_length:
        raise ValueError(f"{row['id']}: {len(ids)} tokens exceeds {max_length}; do not truncate translations")
    labels = [-100] * len(prompt) + answer
    mask = [1] * len(ids)
    if pad:
        extra = max_length - len(ids)
        ids += [tokenizer.pad_token_id] * extra
        labels += [-100] * extra
        mask += [0] * extra
    return {key: torch.tensor([value], device="cuda") for key, value in
            {"input_ids": ids, "attention_mask": mask, "labels": labels}.items()}


def generate(model, tokenizer, row):
    ids = torch.tensor([prompt_ids(tokenizer, row)], device="cuda")
    with torch.inference_mode():
        output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                max_new_tokens=192, do_sample=False, use_cache=True,
                                pad_token_id=tokenizer.pad_token_id,
                                eos_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(output[0, ids.shape[1]:], skip_special_tokens=True).strip()
