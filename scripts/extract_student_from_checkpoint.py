"""
Salvage a distilled student from a Trainer checkpoint that still has the
distillation wrapper's `_bypass_teacher.*` keys baked in.

Use case: the mid-training save under `<output_dir>/checkpoint-<step>/`
contains the full distillation wrapper (student + teacher) in safetensors
shards. The final export via `mtd.export(model).save_pretrained(...)` is
what would normally strip the teacher prefix and write a clean student to
`<output_dir>/final/`. When that final save dies (e.g. disk full mid-write)
the only surviving complete copy of the trained student is inside
`checkpoint-<step>/`, but prefixed with `_bypass_teacher.*` keys.

This script reads the shards, drops every `_bypass_teacher.*` weight, and
writes the remaining student-only weights to a clean target dir as a single
safetensors file, alongside the tokenizer/config/modeling files the model
needs to load.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


TEACHER_PREFIX = "_bypass_teacher."


SUPPORT_FILES = (
    "config.json",
    "configuration_emo.py",
    "modeling_emo.py",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "chat_template.jinja",
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path,
                    help="checkpoint dir containing model.safetensors.index.json "
                         "and N model-NNNNN-of-MMMMM.safetensors shards.")
    ap.add_argument("dst", type=Path,
                    help="output dir; will be created if missing.")
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would be written, but don't write.")
    args = ap.parse_args()

    src: Path = args.src.resolve()
    dst: Path = args.dst.resolve()
    if not src.is_dir():
        raise SystemExit(f"src not a directory: {src}")
    idx_path = src / "model.safetensors.index.json"
    if not idx_path.exists():
        raise SystemExit(f"missing index: {idx_path}")

    with open(idx_path) as f:
        idx = json.load(f)
    weight_map: dict[str, str] = idx["weight_map"]

    student_keys = [k for k in weight_map if not k.startswith(TEACHER_PREFIX)]
    teacher_keys = [k for k in weight_map if k.startswith(TEACHER_PREFIX)]
    print(f"[extract] total weights: {len(weight_map)}")
    print(f"[extract]   student-only: {len(student_keys)}")
    print(f"[extract]   teacher (drop): {len(teacher_keys)}")
    if not student_keys:
        raise SystemExit("no student keys found; nothing to extract.")

    # Collect every student tensor from whichever shard holds it.
    shards_needed = sorted({weight_map[k] for k in student_keys})
    print(f"[extract] reading from {len(shards_needed)} shard(s): {shards_needed}")
    tensors: dict[str, torch.Tensor] = {}
    for shard_name in shards_needed:
        shard_path = src / shard_name
        if not shard_path.exists():
            raise SystemExit(f"missing shard referenced by index: {shard_path}")
        with safe_open(shard_path, framework="pt") as h:
            for k in h.keys():
                if k.startswith(TEACHER_PREFIX):
                    continue
                tensors[k] = h.get_tensor(k)

    missing = [k for k in student_keys if k not in tensors]
    if missing:
        raise SystemExit(f"{len(missing)} student keys absent from shards: {missing[:5]}...")

    total_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
    print(f"[extract] payload: {total_bytes/1e9:.2f} GB across {len(tensors)} tensors")
    dtypes = {str(t.dtype) for t in tensors.values()}
    print(f"[extract] dtypes: {dtypes}")

    if args.dry_run:
        print("[extract] --dry-run set, exiting before write.")
        return 0

    dst.mkdir(parents=True, exist_ok=True)
    out_shard = dst / "model.safetensors"
    save_file(tensors, str(out_shard), metadata={"format": "pt"})
    print(f"[extract] wrote {out_shard} ({out_shard.stat().st_size/1e9:.2f} GB)")

    # Copy tokenizer/config/modeling sidecars
    copied = []
    for name in SUPPORT_FILES:
        src_f = src / name
        if src_f.exists():
            shutil.copy(src_f, dst / name)
            copied.append(name)
    print(f"[extract] copied {len(copied)} sidecar(s): {copied}")

    # Fix architectures field if the saved config still says DistillEmoForCausalLM
    cfg_path = dst / "config.json"
    if cfg_path.exists():
        with open(cfg_path) as f:
            cfg = json.load(f)
        archs = cfg.get("architectures", [])
        changed = False
        for i, a in enumerate(archs):
            if a.startswith("Distill"):
                archs[i] = a.replace("Distill", "", 1)
                changed = True
        if changed:
            cfg["architectures"] = archs
            with open(cfg_path, "w") as f:
                json.dump(cfg, f, indent=2)
            print(f"[extract] rewrote architectures -> {archs}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
