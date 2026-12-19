"""Merge a scored Kisko PEFT adapter with its pinned upstream model."""
import argparse
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="Path to a pinned Qwen snapshot")
    parser.add_argument("adapter", help="Directory containing the trained adapter")
    parser.add_argument("output", type=Path, help="New directory for complete weights")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory.")
    base = Path(args.base)
    weight_bytes = sum(p.stat().st_size for p in base.glob("*.safetensors"))
    if not weight_bytes:
        parser.error("The base directory has no safetensors weights.")
    if shutil.disk_usage(args.output.parent).free < weight_bytes * 1.15:
        parser.error("The output drive does not have room for a second full checkpoint.")

    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    config = AutoConfig.from_pretrained(base)
    loader = AutoModelForImageTextToText if hasattr(config, "vision_config") else AutoModelForCausalLM
    model = loader.from_pretrained(base, dtype=torch.float16)
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    merged = model.merge_and_unload(safe_merge=True)
    merged.save_pretrained(args.output, max_shard_size="400MB")
    AutoTokenizer.from_pretrained(base).save_pretrained(args.output)
    for name in ("preprocessor_config.json", "video_preprocessor_config.json", "LICENSE", "NOTICE"):
        path = base / name
        if path.is_file():
            shutil.copyfile(path, args.output / name)
    print(f"Merged model saved to {args.output}. Re-evaluate it before publishing.")


if __name__ == "__main__":
    main()
