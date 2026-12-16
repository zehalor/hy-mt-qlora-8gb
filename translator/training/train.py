"""QLoRA on an 8 GB GPU. Logs actual optimizer updates and measured memory."""
import argparse
import csv
import hashlib
import json
import math
import random
import threading
import time
from contextlib import nullcontext
from pathlib import Path

import bitsandbytes as bnb
import pynvml
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from common import ROOT, encode, load_base, read_jsonl


class MemoryLog:
    """100 ms NVML samples include Windows and other GPU applications."""
    def __init__(self, directory):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.total = pynvml.nvmlDeviceGetMemoryInfo(self.handle).total / 2**20
        self.directory = directory
        self.phase = "loading"
        self.samples = []
        self.start = time.perf_counter()
        self.finished = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()

    def sample(self):
        while not self.finished.is_set():
            info = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
            self.samples.append([round(time.perf_counter()-self.start, 3), self.phase,
                                 round(info.used / 2**20, 1)])
            self.finished.wait(.1)

    def close(self):
        self.finished.set()
        self.thread.join()
        with (self.directory / "gpu_memory.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["seconds", "phase", "device_used_mib"])
            writer.writerows(self.samples)
        return {"gpu": torch.cuda.get_device_name(), "total_mib": self.total,
                "device_baseline_mib": self.samples[0][2],
                "device_peak_mib": max(s[2] for s in self.samples),
                "device_training_peak_mib": max((s[2] for s in self.samples if s[1] == "training"), default=0),
                "torch_peak_allocated_mib": round(torch.cuda.max_memory_allocated()/2**20, 1),
                "torch_peak_reserved_mib": round(torch.cuda.max_memory_reserved()/2**20, 1),
                "sampling_interval_seconds": .1}


def digest(parameters):
    h = hashlib.sha256()
    for p in parameters:
        h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def validation_loss(model, tokenizer, rows, maximum):
    model.eval()
    total, count = 0., 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for row in rows:
            batch = encode(tokenizer, row, maximum)
            tokens = (batch["labels"][:, 1:] != -100).sum().item()
            total += model(**batch).loss.item() * tokens
            count += tokens
    model.train()
    return total / count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output", default="training/runs/domain")
    args = parser.parse_args()
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    config = dict(vars(args), seed=20261111, rank=8, alpha=16, dropout=.05,
                  quantization="NF4 + double quantization", compute_dtype="bfloat16",
                  attention="sdpa", gradient_checkpointing=True, micro_batch=1,
                  base_revision="9a341cd1b679d3efd23b46e847b01745a71ed792")
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    torch.set_num_threads(4)
    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    torch.cuda.reset_peak_memory_stats()
    memory = MemoryLog(out)
    started = time.perf_counter()
    result = {"success": False}
    history = []
    try:
        print("Loading NF4 base model", flush=True)
        model, tokenizer = load_base()
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                       gradient_checkpointing_kwargs={"use_reentrant": False})
        model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                      bias="none", task_type="CAUSAL_LM"))
        parameters = [p for p in model.parameters() if p.requires_grad]
        trainable, total = model.get_nb_trainable_parameters()
        devices = sorted({str(p.device) for p in model.parameters()})
        quantized = sum(isinstance(m, bnb.nn.Linear4bit) for m in model.modules())
        print(json.dumps({"trainable": trainable, "total": total, "devices": devices,
                          "linear4bit_modules": quantized}), flush=True)
        assert devices == ["cuda:0"] and quantized > 0
        before = digest(parameters)
        rows = read_jsonl(ROOT / "training/data/train.jsonl")
        if args.smoke:
            rows = rows[:16]
        for row in rows:
            # Verify all complete reference translations fit before updating weights.
            encode(tokenizer, row, args.max_length)
        validation = read_jsonl(ROOT / "training/data/validation.jsonl")
        model.train()
        optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=.01)
        optimizer.zero_grad(set_to_none=True)
        order = list(range(len(rows)))
        random.shuffle(order)
        cursor = 0
        best = float("inf")
        if not args.smoke:
            memory.phase = "validation"
            initial = validation_loss(model, tokenizer, validation, args.max_length)
            history.append({"step": 0, "validation_loss": initial})
            best = initial
            model.save_pretrained(out / "best_adapter", safe_serialization=True)
            print(f"Initial validation loss {initial:.4f}", flush=True)
        memory.phase = "training"
        for step in range(1, args.steps+1):
            step_started = time.perf_counter()
            loss_sum = 0.
            # Warm up briefly, then linearly reduce the learning rate.
            warmup = max(1, args.steps // 10)
            rate = min(step/warmup, max(.1, (args.steps-step)/(args.steps-warmup)))
            for group in optimizer.param_groups:
                group["lr"] = args.lr * rate
            for _ in range(args.accumulation):
                if cursor == len(order):
                    random.shuffle(order)
                    cursor = 0
                row = rows[order[cursor]]
                cursor += 1
                batch = encode(tokenizer, row, args.max_length, pad=args.smoke)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(**batch).loss
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                loss_sum += loss.item()
                (loss / args.accumulation).backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.)
            if not torch.isfinite(norm):
                raise RuntimeError("Nonfinite gradient norm")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            entry = {"step": step, "train_loss": loss_sum/args.accumulation,
                     "gradient_norm": norm.item(), "lr": args.lr * rate,
                     "step_seconds": round(time.perf_counter()-step_started, 3)}
            if not args.smoke and (step % 20 == 0 or step == args.steps):
                memory.phase = "validation"
                score = validation_loss(model, tokenizer, validation, args.max_length)
                entry["validation_loss"] = score
                if score < best:
                    best = score
                    model.save_pretrained(out / "best_adapter", safe_serialization=True)
                    (out / "best_step.json").write_text(json.dumps({"step": step, "validation_loss": score}), encoding="utf-8")
                memory.phase = "training"
            history.append(entry)
            print(json.dumps(entry), flush=True)
            (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        memory.phase = "saving"
        model.save_pretrained(out / "adapter", safe_serialization=True)
        tokenizer.save_pretrained(out / "tokenizer")
        after = digest(parameters)
        assert before != after, "No adapter parameter update took place"
        result.update(success=True, trainable_parameters=trainable, total_parameters=total,
                      parameter_devices=devices, linear4bit_modules=quantized,
                      optimizer_steps=args.steps, samples_processed=args.steps*args.accumulation,
                      adapter_hash_before=before, adapter_hash_after=after)
    except Exception as error:
        result["error"] = repr(error)
        raise
    finally:
        result.update(memory.close())
        result["elapsed_seconds"] = round(time.perf_counter()-started, 2)
        (out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
