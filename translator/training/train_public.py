"""Batched QLoRA on real parallel text, with memory measurements and checkpoints."""
import argparse
import json
import math
import random
import time

import bitsandbytes as bnb
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from common import ROOT, load_base, prompt_ids, read_jsonl
from train import MemoryLog, digest


def tokenize(tokenizer, rows, maximum):
    encoded = []
    for row in rows:
        prompt = prompt_ids(tokenizer, row)
        answer = tokenizer.encode(row["reference"], add_special_tokens=False) + [tokenizer.eos_token_id]
        ids = prompt + answer
        assert len(ids) <= maximum, (row["id"], len(ids))
        encoded.append({"input_ids": ids, "labels": [-100]*len(prompt) + answer})
    return encoded


def batch_on_gpu(rows, pad_id, fixed_length=0):
    length = fixed_length or max(len(r["input_ids"]) for r in rows)
    values = {"input_ids": [], "labels": [], "attention_mask": []}
    for row in rows:
        n = len(row["input_ids"])
        values["input_ids"].append(row["input_ids"] + [pad_id]*(length-n))
        values["labels"].append(row["labels"] + [-100]*(length-n))
        values["attention_mask"].append([1]*n + [0]*(length-n))
    return {key: torch.tensor(value, device="cuda") for key, value in values.items()}


def validation(model, rows, batch_size, pad_id):
    model.eval()
    total, tokens = 0., 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for offset in range(0, len(rows), batch_size):
            batch = batch_on_gpu(rows[offset:offset+batch_size], pad_id)
            count = (batch["labels"][:, 1:] != -100).sum().item()
            total += model(**batch).loss.item() * count
            tokens += count
    model.train()
    return total/tokens


def shuffled_batches(rows, batch_size, rng):
    order = list(range(len(rows)))
    rng.shuffle(order)
    batches = []
    for offset in range(0, len(order), 128):
        bucket = sorted(order[offset:offset+128], key=lambda i: len(rows[i]["input_ids"]))
        batches.extend(bucket[j:j+batch_size] for j in range(0, len(bucket), batch_size))
    rng.shuffle(batches)
    return batches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1250)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--output", default="training/runs/public_v1")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    config = dict(vars(args), seed=20261112, rank=8, alpha=16, dropout=.05,
                  quantization="NF4 + double quantization", compute_dtype="bfloat16",
                  maximum_device_mib=7800, torch_memory_fraction=.75,
                  base_revision="9a341cd1b679d3efd23b46e847b01745a71ed792",
                  data_manifest="training/data_public/manifest.json")
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    torch.set_num_threads(4)
    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    torch.cuda.set_per_process_memory_fraction(.75)
    torch.cuda.reset_peak_memory_stats()
    memory = MemoryLog(out)
    started = time.perf_counter()
    result = {"success": False, "samples_processed": 0, "optimizer_steps": 0}
    history = []
    try:
        model, tokenizer = load_base()
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                       gradient_checkpointing_kwargs={"use_reentrant": False})
        model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=.05,
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], bias="none", task_type="CAUSAL_LM"))
        parameters = [p for p in model.parameters() if p.requires_grad]
        trainable, total = model.get_nb_trainable_parameters()
        devices = sorted({str(p.device) for p in model.parameters()})
        assert devices == ["cuda:0"]
        result.update(trainable_parameters=trainable, total_parameters=total, parameter_devices=devices,
                      linear4bit_modules=sum(isinstance(m, bnb.nn.Linear4bit) for m in model.modules()),
                      adapter_hash_before=digest(parameters))
        source = read_jsonl(ROOT / "training/data_public/train.jsonl")
        if args.smoke:
            source = sorted(source, key=lambda r: r["token_length"], reverse=True)[:32]
        rows = tokenize(tokenizer, source, args.max_length)
        val_rows = tokenize(tokenizer, read_jsonl(ROOT / "training/data_public/validation.jsonl"), args.max_length)
        optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=.01)
        rng = random.Random(config["seed"])
        batches = shuffled_batches(rows, args.micro_batch, rng)
        cursor, first_step, best = 0, 1, float("inf")
        checkpoint = out / "checkpoint"
        if args.resume:
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            set_peft_model_state_dict(model, load_file(str(checkpoint / "adapter_model.safetensors")))
            state = torch.load(checkpoint / "training_state.pt", map_location="cpu", weights_only=False)
            optimizer.load_state_dict(state["optimizer"])
            cursor, batches, first_step, best = state["cursor"], state["batches"], state["step"]+1, state["best"]
            history = state["history"]
            rng.setstate(state["rng"])
            torch.set_rng_state(state["torch_rng"])
            torch.cuda.set_rng_state(state["cuda_rng"])
            result["samples_processed"] = state["samples_processed"]
        elif not args.smoke:
            memory.phase = "validation"
            best = validation(model, val_rows, args.micro_batch, tokenizer.pad_token_id)
            history.append({"step": 0, "validation_loss": best})
            model.save_pretrained(out / "best_adapter", safe_serialization=True)
            (out / "best_step.json").write_text(json.dumps({"step": 0, "validation_loss": best}), encoding="utf-8")
            print(f"Initial validation loss {best:.6f}", flush=True)
        optimizer.zero_grad(set_to_none=True)
        model.train()
        for step in range(first_step, args.steps+1):
            memory.phase = "training"
            step_start = time.perf_counter()
            warmup = max(1, args.steps//20)
            rate = min(step/warmup, max(.1, (args.steps-step)/max(1,args.steps-warmup)))
            for group in optimizer.param_groups:
                group["lr"] = args.lr * rate
            loss_sum = 0.
            for _ in range(args.accumulation):
                if cursor == len(batches):
                    batches, cursor = shuffled_batches(rows, args.micro_batch, rng), 0
                indices = batches[cursor]
                cursor += 1
                batch = batch_on_gpu([rows[i] for i in indices], tokenizer.pad_token_id,
                                     args.max_length if args.smoke else 0)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(**batch).loss
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                loss_sum += loss.item()
                (loss/args.accumulation).backward()
                result["samples_processed"] += len(indices)
                if memory.samples[-1][2] > config["maximum_device_mib"]:
                    raise RuntimeError("Measured whole-GPU use exceeded the 7800 MiB training budget")
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.)
            if not torch.isfinite(norm):
                raise RuntimeError("Nonfinite gradient norm")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            entry = {"step": step, "train_loss": loss_sum/args.accumulation, "gradient_norm": norm.item(),
                     "lr": args.lr*rate, "step_seconds": round(time.perf_counter()-step_start, 3),
                     "samples_processed": result["samples_processed"], "device_used_mib": memory.samples[-1][2]}
            result["optimizer_steps"] = step
            if not args.smoke and (step % args.eval_every == 0 or step == args.steps):
                memory.phase = "validation"
                score = validation(model, val_rows, args.micro_batch, tokenizer.pad_token_id)
                entry["validation_loss"] = score
                if score < best:
                    best = score
                    model.save_pretrained(out / "best_adapter", safe_serialization=True)
                    (out / "best_step.json").write_text(json.dumps({"step": step, "validation_loss": score}), encoding="utf-8")
            history.append(entry)
            print(json.dumps(entry), flush=True)
            (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            if not args.smoke and (step % args.eval_every == 0 or step == args.steps):
                model.save_pretrained(checkpoint, safe_serialization=True)
                torch.save({"optimizer": optimizer.state_dict(), "step": step, "cursor": cursor, "batches": batches,
                            "best": best, "history": history, "rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state(), "samples_processed": result["samples_processed"]},
                           checkpoint / "training_state.pt")
        model.save_pretrained(out / "adapter", safe_serialization=True)
        result.update(success=True, adapter_hash_after=digest(parameters))
        assert result["adapter_hash_before"] != result["adapter_hash_after"]
    except BaseException as error:
        result["error"] = repr(error)
        raise
    finally:
        result.update(memory.close())
        result["elapsed_seconds"] = round(time.perf_counter()-started, 2)
        (out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
