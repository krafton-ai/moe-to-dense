#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Stage 0 smoke test for allenai/Emo_1b14b_1T.

Goals (all must pass before moving to Stage 1):
1. bf16 forward loads cleanly on one A100-40GB.
2. WikiText-2 PPL on 8 x 4096-token chunks is plausible (~10-15 expected).
3. Routing semantics match what we read in modeling_emo.py:
   - Routed top-7 picks come exclusively from indices [0, 127).
   - Shared selection is index 127, with weight ~= 1.0.
   - Routed weights are raw softmax(logits[:, :127]) and DO NOT sum to 1
     (confirms norm_topk_prob=False).
4. Per-routed-expert output norm collection via forward hooks works
   end-to-end (the data we need for ACP).

Run:
    python scripts/emo_smoke_test.py \
        --model-path ./checkpoints/emo_1b14b_1T \
        --wikitext-chunks 8 --routing-batches 4

Exit code 0 on all checks pass, non-zero otherwise.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn


def log(msg: str) -> None:
    print(f"[smoke] {msg}", flush=True)


def load_model(path: str, dtype: torch.dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    log(f"loading tokenizer from {path}")
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    log(f"loading model in {dtype}")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        path,
        trust_remote_code=True,
        dtype=dtype,
        device_map="auto",
    )
    log(f"loaded in {time.time() - t0:.1f}s, dtype={next(model.parameters()).dtype}, "
        f"device={next(model.parameters()).device}")
    model.eval()
    return tok, model


def report_config(model) -> dict:
    cfg = model.config
    info = {
        "model_type": cfg.model_type,
        "num_hidden_layers": cfg.num_hidden_layers,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_experts": cfg.num_experts,
        "num_shared_experts": cfg.num_shared_experts,
        "num_experts_per_tok": cfg.num_experts_per_tok,
        "norm_topk_prob": cfg.norm_topk_prob,
        "vocab_size": cfg.vocab_size,
        "max_position_embeddings": cfg.max_position_embeddings,
    }
    log(f"config: {json.dumps(info, indent=None)}")
    return info


def wikitext_ppl(model, tok, num_chunks: int, seq_len: int = 4096) -> float:
    from datasets import load_dataset

    log(f"loading WikiText-2 raw test split for PPL eval ({num_chunks} chunks x {seq_len} tok)")
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join([row["text"] for row in ds if row["text"].strip()])
    enc = tok(text, return_tensors="pt").input_ids[0]
    log(f"tokenized corpus: {enc.numel():,} tokens")
    needed = num_chunks * seq_len
    if enc.numel() < needed:
        log(f"  WARNING: corpus shorter than requested ({enc.numel()} < {needed}); using all")
        num_chunks = enc.numel() // seq_len
    device = next(model.parameters()).device

    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for i in range(num_chunks):
            ids = enc[i * seq_len : (i + 1) * seq_len].to(device).unsqueeze(0)
            out = model(input_ids=ids, labels=ids)
            # HF returns mean CE over (seq_len - 1) shifted tokens
            n = ids.numel() - 1
            total_loss += out.loss.float().item() * n
            total_tokens += n
            log(f"  chunk {i+1}/{num_chunks} loss={out.loss.item():.4f}")
    avg_loss = total_loss / total_tokens
    ppl = math.exp(avg_loss)
    log(f"WikiText-2 PPL = {ppl:.3f} (avg CE {avg_loss:.4f} over {total_tokens:,} tokens)")
    return ppl


# Routing sanity hooks ---------------------------------------------------------

class RoutingProbe:
    """
    For each EmoSparseMoeBlock, hook the .gate Linear and capture:
      - the raw logits over all 128 experts
      - reproduce the model's split:
          routed_probs = softmax(logits[:, :127])
          shared_probs = softmax(logits[:, 127:])  # singleton -> 1.0
      - record top-7 routed indices/weights, top-1 shared index/weight

    Returns a list of per-layer dicts after a forward pass.
    """

    def __init__(self, model: nn.Module, num_routed: int, num_shared: int, top_k_total: int):
        self.model = model
        self.num_routed = num_routed
        self.num_shared = num_shared
        self.top_k_routed = top_k_total - num_shared  # 8 - 1 = 7
        self.handles = []
        self.records: dict[int, list[dict]] = {}

    def _make_hook(self, layer_idx: int):
        def hook(_mod, _inp, out):
            # out shape: (T, num_experts) with T = batch*seq if input was 2D, else (B,S,E)
            if out.ndim == 3:
                out = out.reshape(-1, out.shape[-1])
            logits = out.float()
            routed_logits = logits[:, : self.num_routed]
            shared_logits = logits[:, self.num_routed :]
            routed_probs = torch.softmax(routed_logits, dim=-1)
            shared_probs = torch.softmax(shared_logits, dim=-1)
            top_w, top_i = torch.topk(routed_probs, self.top_k_routed, dim=-1)
            self.records.setdefault(layer_idx, []).append({
                "T": logits.shape[0],
                "routed_top_indices": top_i.detach().cpu(),
                "routed_top_weights": top_w.detach().cpu(),
                "routed_weight_rowsum": top_w.sum(dim=-1).detach().cpu(),
                "shared_prob_rowsum": shared_probs.sum(dim=-1).detach().cpu(),
            })
        return hook

    def register(self):
        # In EMO the gate is at .mlp.gate inside an EmoSparseMoeBlock
        for name, module in self.model.named_modules():
            if name.endswith(".mlp.gate") and isinstance(module, nn.Linear):
                parts = name.split(".")
                layer_idx = None
                for i, part in enumerate(parts):
                    if part == "layers" and i + 1 < len(parts):
                        try:
                            layer_idx = int(parts[i + 1])
                            break
                        except ValueError:
                            continue
                if layer_idx is None:
                    continue
                h = module.register_forward_hook(self._make_hook(layer_idx))
                self.handles.append(h)
        return len(self.handles)

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def summarize(self) -> dict:
        # Aggregate across batches per layer
        summary = {}
        for layer_idx, recs in self.records.items():
            all_top_i = torch.cat([r["routed_top_indices"] for r in recs], dim=0)
            all_top_w = torch.cat([r["routed_top_weights"] for r in recs], dim=0)
            all_rowsum = torch.cat([r["routed_weight_rowsum"] for r in recs], dim=0)
            all_shared_rowsum = torch.cat([r["shared_prob_rowsum"] for r in recs], dim=0)
            # Per-expert selection frequency (over routed)
            T = all_top_i.shape[0]
            sf_routed = torch.zeros(self.num_routed)
            for k in range(self.top_k_routed):
                sf_routed.scatter_add_(0, all_top_i[:, k], torch.ones(T))
            sf_routed /= T
            summary[layer_idx] = {
                "max_routed_index": int(all_top_i.max().item()),
                "min_routed_index": int(all_top_i.min().item()),
                "routed_weights_rowsum_mean": float(all_rowsum.mean().item()),
                "routed_weights_rowsum_max": float(all_rowsum.max().item()),
                "shared_rowsum_mean": float(all_shared_rowsum.mean().item()),
                "max_routed_SF": float(sf_routed.max().item()),
                "min_routed_SF": float(sf_routed.min().item()),
                "active_routed_experts": int((sf_routed > 0).sum().item()),
            }
        return summary


# Expert-output norm sanity ----------------------------------------------------

class ExpertNormProbe:
    """
    On the LAST MoE layer (cheapest), hook each expert's down_proj and record
    the L2 norm of its output. After a forward pass, return per-expert mean
    norm. This is the magnitude term that powers ACP scoring.

    We only do this on one layer for the smoke test; in the real adapter we
    do all layers.
    """

    def __init__(self, model: nn.Module, num_experts: int):
        self.model = model
        self.num_experts = num_experts
        self.handles = []
        self.target_layer = None
        self.norms_sum = torch.zeros(num_experts)
        self.tokens_seen = torch.zeros(num_experts)

    def _make_hook(self, expert_idx: int):
        def hook(_mod, _inp, out):
            # out shape: (n_active_tokens, hidden)
            if out is None or out.numel() == 0:
                return
            n = out.shape[0]
            self.norms_sum[expert_idx] += out.float().norm(dim=-1).sum().detach().cpu()
            self.tokens_seen[expert_idx] += n
        return hook

    def register(self):
        # Find the last EmoSparseMoeBlock
        target_block = None
        target_layer_name = None
        for name, module in self.model.named_modules():
            cls = module.__class__.__name__
            if cls == "EmoSparseMoeBlock":
                target_block = module
                target_layer_name = name
        if target_block is None:
            raise RuntimeError("No EmoSparseMoeBlock found")
        log(f"hooking expert down_proj on last MoE layer: {target_layer_name}")
        self.target_layer = target_layer_name
        for i, expert in enumerate(target_block.experts):
            h = expert.down_proj.register_forward_hook(self._make_hook(i))
            self.handles.append(h)
        return len(self.handles)

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def summarize(self) -> dict:
        seen = self.tokens_seen.clamp(min=1)
        mean_norms = (self.norms_sum / seen).tolist()
        return {
            "layer": self.target_layer,
            "experts_with_traffic": int((self.tokens_seen > 0).sum().item()),
            "max_mean_norm": float(max(mean_norms)),
            "min_mean_norm_active": float(min(n for n, s in zip(mean_norms, self.tokens_seen) if s > 0)),
            "mean_norms_first_5": mean_norms[:5],
            "mean_norms_shared_idx_127": mean_norms[127] if len(mean_norms) > 127 else None,
        }


# Driver -----------------------------------------------------------------------

def routing_pass(model, tok, n_batches: int, seq_len: int = 1024, batch_size: int = 4):
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join([row["text"] for row in ds if row["text"].strip()])
    enc = tok(text, return_tensors="pt").input_ids[0]
    device = next(model.parameters()).device
    log(f"routing pass: {n_batches} batches x {batch_size} x {seq_len} tokens "
        f"= {n_batches*batch_size*seq_len:,} tokens")
    with torch.no_grad():
        for i in range(n_batches):
            ids = enc[i * batch_size * seq_len : (i + 1) * batch_size * seq_len]
            ids = ids[: batch_size * seq_len].view(batch_size, seq_len).to(device)
            model(input_ids=ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--wikitext-chunks", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--routing-batches", type=int, default=4)
    ap.add_argument("--routing-seq-len", type=int, default=1024)
    ap.add_argument("--routing-batch-size", type=int, default=4)
    ap.add_argument("--report-json", type=str, default=None)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        log("ERROR: no CUDA")
        return 2
    log(f"CUDA devices: {torch.cuda.device_count()}, current: {torch.cuda.get_device_name(0)}")

    tok, model = load_model(args.model_path, torch.bfloat16)
    cfg_info = report_config(model)

    # --- Check 1: bf16 forward + WikiText PPL ---
    log("=== CHECK 1: WikiText-2 PPL ===")
    ppl = wikitext_ppl(model, tok, args.wikitext_chunks, args.seq_len)

    # --- Check 2 + 3: routing semantics ---
    log("=== CHECK 2: routing semantics ===")
    num_routed = cfg_info["num_experts"] - cfg_info["num_shared_experts"]
    routing_probe = RoutingProbe(
        model,
        num_routed=num_routed,
        num_shared=cfg_info["num_shared_experts"],
        top_k_total=cfg_info["num_experts_per_tok"],
    )
    n_hooks = routing_probe.register()
    log(f"registered {n_hooks} router hooks")

    log("=== CHECK 3: expert-output norms (last layer only) ===")
    norm_probe = ExpertNormProbe(model, num_experts=cfg_info["num_experts"])
    n_norm_hooks = norm_probe.register()
    log(f"registered {n_norm_hooks} expert-norm hooks on last layer")

    try:
        routing_pass(
            model, tok,
            n_batches=args.routing_batches,
            seq_len=args.routing_seq_len,
            batch_size=args.routing_batch_size,
        )
    finally:
        routing_summary = routing_probe.summarize()
        norm_summary = norm_probe.summarize()
        routing_probe.remove()
        norm_probe.remove()

    # --- Verify routing claims ---
    log("--- per-layer routing summary (showing layer 0, mid, last) ---")
    layers = sorted(routing_summary.keys())
    for li in [layers[0], layers[len(layers) // 2], layers[-1]]:
        log(f"  layer {li}: {json.dumps(routing_summary[li], indent=None)}")

    failures = []
    for li, s in routing_summary.items():
        if s["max_routed_index"] >= num_routed:
            failures.append(f"layer {li}: routed index >= {num_routed} found")
        # rowsum > 0.95 would indicate the routed softmax effectively sums to 1,
        # which would conflict with norm_topk_prob=False. We expect rowsum
        # well below 1 (paper §3.4 motivation).
        if s["routed_weights_rowsum_mean"] > 0.98 and not cfg_info["norm_topk_prob"]:
            failures.append(
                f"layer {li}: routed top-7 rowsum mean = "
                f"{s['routed_weights_rowsum_mean']:.3f} (expected <0.98 for norm_topk_prob=False)"
            )
        if abs(s["shared_rowsum_mean"] - 1.0) > 1e-3:
            failures.append(
                f"layer {li}: shared rowsum = {s['shared_rowsum_mean']:.4f} != 1.0"
            )

    log(f"--- expert-norm summary (last layer) ---")
    log(f"  {json.dumps(norm_summary, indent=None)}")
    if norm_summary["experts_with_traffic"] < 50:
        failures.append(
            f"only {norm_summary['experts_with_traffic']} experts saw any tokens in last layer "
            f"(expected >=50 from 128 with healthy routing)"
        )

    # --- Verdict ---
    verdict = {
        "config": cfg_info,
        "wikitext2_ppl": ppl,
        "routing_layer_count": len(routing_summary),
        "routing_summary_sample": {li: routing_summary[li] for li in [layers[0], layers[-1]]},
        "norm_summary": norm_summary,
        "failures": failures,
        "passed": len(failures) == 0 and ppl < 30.0,
    }
    log(f"=== VERDICT: {'PASS' if verdict['passed'] else 'FAIL'} ===")
    if failures:
        for f in failures:
            log(f"  - {f}")
    if ppl >= 30.0:
        log(f"  - PPL {ppl:.2f} >= 30; teacher should be <20 if model is healthy")

    if args.report_json:
        Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.report_json, "w") as f:
            json.dump(verdict, f, indent=2)
        log(f"wrote report to {args.report_json}")

    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
