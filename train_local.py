"""Train the local PEFT control on the original Kisko corpus."""
import argparse
import random
import time

import torch
from peft import LoraConfig, get_peft_model

from evaluate import load_train
from kisko import prompt
from model import load_model

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("output")
    parser.add_argument("--steps", type=int, default=260)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    torch.manual_seed(2912)
    base, tokenizer, device = load_model(args.base)
    model = get_peft_model(base, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )).train()
    model.print_trainable_parameters()
    coded = {name: tokenizer.encode(name, add_special_tokens=False) for name in ("A", "B", "H", "Q")}
    if any(len(value) != 1 for value in coded.values()):
        raise ValueError("Expected four single-token labels.")
    train = load_train()
    rng = random.Random(2912)
    rng.shuffle(train)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4, foreach=False)
    started = time.monotonic()
    for step in range(args.steps):
        batch_rows = [train[(step * args.batch_size + offset) % len(train)] for offset in range(args.batch_size)]
        texts = [tokenizer.apply_chat_template([{"role": "user", "content": prompt(row)}],
                                                tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False) for row in batch_rows]
        tokens = tokenizer(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
        targets = torch.tensor([coded[row["label"]][0] for row in batch_rows], device=device)
        result = model(**tokens, use_cache=False, logits_to_keep=1)
        loss = torch.nn.functional.cross_entropy(result.logits[:, -1, :].float(), targets)
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss at step {step+1}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % 20 == 0:
            print(f"{step + 1}/{args.steps} loss={loss.item():.3f} elapsed={time.monotonic()-started:.1f}s", flush=True)
    model.save_pretrained(args.output)
    print(f"Local contingency adapter saved to {args.output}", flush=True)

if __name__ == "__main__":
    main()
