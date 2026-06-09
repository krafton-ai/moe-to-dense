#!/usr/bin/env python3
"""Evaluate WikiText-2 CE loss and PPL for saved checkpoints.

Usage:
  # Single checkpoint on auto device:
  python eval_checkpoint_ppl.py checkpoints/scaleup/do_awp_rr_k8/checkpoint-1000

  # Multiple checkpoints sequentially:
  python eval_checkpoint_ppl.py ckpt1 ckpt2 ckpt3

  # Parallel mode — distribute across GPUs (1 model per GPU):
  python eval_checkpoint_ppl.py --parallel ckpt1 ckpt2 ... ckptN

  # Save results to JSON:
  python eval_checkpoint_ppl.py --output results.json ckpt1 ckpt2
"""
import argparse
import json
import os
import subprocess
import sys
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset


def eval_ppl(model_path, device="cuda", max_length=4096, num_chunks=50):
    print(f"\nLoading {model_path} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16,
        trust_remote_code=True, attn_implementation="sdpa",
    ).to(device)
    model.eval()

    # Prepare WikiText-2 test set
    test_ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    full_text = "\n\n".join([t for t in test_ds["text"] if t.strip()])
    enc = tokenizer(full_text, return_tensors="pt", truncation=False)
    input_ids = enc["input_ids"][0]

    chunks = []
    for i in range(0, len(input_ids) - max_length, max_length):
        chunks.append(input_ids[i:i + max_length])
        if len(chunks) >= num_chunks:
            break

    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for i, chunk in enumerate(chunks):
            ids = chunk.unsqueeze(0).to(device)
            out = model(input_ids=ids)
            logits = out.logits
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = ids[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction='sum',
            )
            n_tokens = shift_labels.numel()
            total_loss += loss.item()
            total_tokens += n_tokens
            if (i + 1) % 10 == 0:
                print(f"  [{device}] chunk {i+1}/{len(chunks)}")

    avg_loss = total_loss / total_tokens
    ppl = torch.exp(torch.tensor(avg_loss)).item()
    print(f"  [{device}] {model_path}: CE loss={avg_loss:.4f}  PPL={ppl:.2f}  ({total_tokens} tokens)")
    return avg_loss, ppl


def run_parallel(checkpoints, num_gpus=8, max_length=4096, num_chunks=50, output=None):
    """Launch one subprocess per checkpoint, each pinned to a different GPU."""
    processes = []
    pending = list(enumerate(checkpoints))
    results = {}

    while pending or processes:
        # Launch up to num_gpus concurrent jobs
        while pending and len(processes) < num_gpus:
            idx, ckpt = pending.pop(0)
            gpu_id = idx % num_gpus
            # Find a free GPU (simple: use idx mod num_gpus for first batch,
            # then reuse as processes finish)
            if len(processes) < num_gpus:
                gpu_id = len(processes)
            else:
                gpu_id = idx % num_gpus

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            cmd = [
                sys.executable, __file__,
                ckpt,
                "--max-length", str(max_length),
                "--num-chunks", str(num_chunks),
                "--output", f"/tmp/ppl_eval_gpu{gpu_id}_{idx}.json",
            ]
            print(f"[GPU {gpu_id}] Launching: {'/'.join(Path(ckpt).parts[-2:])}")
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            processes.append((proc, gpu_id, idx, ckpt))

        # Wait for any process to finish
        if processes:
            import time
            time.sleep(2)
            still_running = []
            for proc, gpu_id, idx, ckpt in processes:
                ret = proc.poll()
                if ret is not None:
                    stdout = proc.stdout.read().decode()
                    stderr = proc.stderr.read().decode()
                    if stdout:
                        print(stdout, end="")
                    json_path = f"/tmp/ppl_eval_gpu{gpu_id}_{idx}.json"
                    if os.path.exists(json_path):
                        with open(json_path) as f:
                            data = json.load(f)
                        results.update(data)
                    else:
                        print(f"  [GPU {gpu_id}] FAILED: {ckpt}")
                        if stderr:
                            print(stderr[-500:])
                else:
                    still_running.append((proc, gpu_id, idx, ckpt))
            processes = still_running

    # Print summary table
    print("\n" + "=" * 80)
    print(f"{'Checkpoint':<50} {'CE Loss':>10} {'PPL':>10}")
    print("-" * 80)
    for ckpt in checkpoints:
        if ckpt in results:
            r = results[ckpt]
            name = "/".join(Path(ckpt).parts[-2:])
            print(f"{name:<50} {r['ce_loss']:>10.4f} {r['ppl']:>10.2f}")

    if output:
        with open(output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {output}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+", help="Checkpoint paths")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--num-chunks", type=int, default=50)
    parser.add_argument("--parallel", action="store_true", help="Run in parallel across GPUs")
    parser.add_argument("--num-gpus", type=int, default=8, help="Number of GPUs for parallel mode")
    parser.add_argument("--output", type=str, default=None, help="Save results to JSON file")
    args = parser.parse_args()

    if args.parallel:
        run_parallel(args.checkpoints, args.num_gpus, args.max_length, args.num_chunks, args.output)
    else:
        results = {}
        for ckpt in args.checkpoints:
            loss, ppl = eval_ppl(ckpt, max_length=args.max_length, num_chunks=args.num_chunks)
            results[ckpt] = {"ce_loss": loss, "ppl": ppl}

        print("\n" + "=" * 80)
        print(f"{'Checkpoint':<50} {'CE Loss':>10} {'PPL':>10}")
        print("-" * 80)
        for ckpt, r in results.items():
            name = "/".join(Path(ckpt).parts[-2:])
            print(f"{name:<50} {r['ce_loss']:>10.4f} {r['ppl']:>10.2f}")

        if args.output:
            with open(args.output, "w") as f:
                json.dump(results, f, indent=2)
            print(f"\nResults saved to {args.output}")
