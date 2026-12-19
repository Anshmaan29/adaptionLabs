"""Deterministic text inference for the original and adapted Qwen checkpoint."""
import time

from kisko import prompt

def load_model(checkpoint, adapter=None):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.bfloat16 if device == "cuda" else torch.float32
    config = AutoConfig.from_pretrained(checkpoint)
    cls = AutoModelForImageTextToText if hasattr(config, "vision_config") else AutoModelForCausalLM
    model = cls.from_pretrained(checkpoint, dtype=dtype).to(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, padding_side="left")
    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.eos_token
    return model.eval(), tokenizer, device

def infer(rows, checkpoint, adapter=None, batch_size=8):
    import torch

    model, tokenizer, device = load_model(checkpoint, adapter)
    results = []
    timings = {"device": device, "dtype": str(model.dtype), "batch_size": batch_size, "seconds": []}
    with torch.inference_mode():
        for reverse in (False, True):
            responses = []
            start = time.perf_counter()
            for cursor in range(0, len(rows), batch_size):
                messages = [[{"role": "user", "content": prompt(row, reverse)}]
                            for row in rows[cursor:cursor + batch_size]]
                texts = [tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True,
                                                       enable_thinking=False) for chat in messages]
                batch = tokenizer(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
                outputs = model.generate(**batch, do_sample=False, max_new_tokens=8,
                                         pad_token_id=tokenizer.pad_token_id)
                responses.extend(tokenizer.batch_decode(outputs[:, batch["input_ids"].shape[-1]:],
                                                        skip_special_tokens=True))
            timings["seconds"].append(round(time.perf_counter() - start, 3))
            results.append(responses)
    return results, timings
