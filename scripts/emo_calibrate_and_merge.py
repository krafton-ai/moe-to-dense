#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
EMO calibration + MoE-to-dense merger in a single end-to-end script.

Implements the paper's strongest configuration for EMO-family teachers:
DO-ACP scoring with pure pruning (K = k_routed = 7), the only EMO setting
reported in the paper (Section "Compatibility with modularity-aware
pretraining", Table 11).

What it does:
  1. Loads the EMO teacher (allenai/Emo_1b14b_1T or matched StdMoE) in bf16.
  2. Hooks each EmoSparseMoeBlock to capture, per layer:
       - per-expert conditional prob (CP) and activation-weighted CP (ACP)
         over ROUTED experts only (softmax denominator = routed-127; the
         shared expert at idx 127 is excluded)
       - the output Gram matrix G[i,j] = E_t[<f_i(t), f_j(t)>] over routed
         experts (needed for the DO-ACP D-optimal selection criterion)
  3. Selects the top-K = k_routed routed experts via DO-ACP: greedy D-optimal
     (log-determinant) selection on the ACP-weighted output Gram matrix.
  4. Pure pruning: each selected expert is its own group (no merging), so
     down-projections are scaled uniformly by 1/k_routed.
  5. Concatenates the k_routed selected experts + 1 shared expert (copied with
     scale=1.0) into a dense FFN per layer.
  6. Saves the dense student via EMO's native num_experts_per_layer=[0]*L
     mechanism. Output dir is loadable with trust_remote_code=True.

Run on a single A100-40GB (teacher fits in bf16 ~ 27 GB).

Usage:
  python scripts/emo_calibrate_and_merge.py \
      --teacher ./checkpoints/emo_1b14b_1T \
      --output ./checkpoints/emo_merged/do_acp_k7 \
      --calib-sequences 512 --calib-seq-len 2048 \
      --eval-ppl
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn


# --- Logging -----------------------------------------------------------------

def log(msg: str) -> None:
    print(f"[emo-merge] {msg}", flush=True)


# --- Calibration -------------------------------------------------------------

class EmoRoutingCalibrator:
    """Per-layer expert stats + (optional) Gram matrix over routed experts.

    EMO routing semantics:
      - gate output is over num_experts (= routed + shared); we slice [:num_routed]
        before softmax, matching what EmoSparseMoeBlock.forward does.
      - routed top-k is k = num_experts_per_tok - num_shared_experts (= 7).
    """

    def __init__(
        self,
        model: nn.Module,
        num_routed: int,
        num_shared: int,
        top_k_routed: int,
        collect_gram: bool = False,
        gram_max_tokens: int = 200_000,
    ):
        self.model = model
        self.num_routed = num_routed
        self.num_shared = num_shared
        self.top_k_routed = top_k_routed
        self.collect_gram = collect_gram
        self.gram_max_tokens = gram_max_tokens
        self.handles: list[torch.utils.hooks.RemovableHandle] = []

        # Per-layer accumulators
        # selection_count[layer][e] -- how often routed expert e in top-k
        # routing_prob_sum[layer][e] -- sum of routed-softmax prob over tokens where e was selected
        # output_norm_sum_sq[layer][e] -- sum of ||f_e(t)||^2 over tokens routed to e
        # output_norm_count[layer][e] -- token count for that expert
        # total_tokens[layer] -- total tokens seen by the layer
        # gram_sum[layer][i,j] -- sum_t <f_i(t), f_j(t)> if collect_gram
        # (gram_sum is symmetric; we store full E x E in float32 on CPU)
        self.stats: dict[int, dict] = {}

        # During a forward pass on each EmoSparseMoeBlock we need both the
        # routing decision (top-k per token) and the per-expert output. We
        # capture the routing in a forward-pre hook on the gate Linear, then
        # capture per-expert outputs via hooks on each expert.down_proj, and
        # at end of the block use what's been recorded for this layer.
        #
        # Simpler design: hook only the gate linear + each down_proj. The
        # gate linear runs before the experts, so by the time down_proj
        # hooks fire we know which token belongs to which expert from the
        # block-level routing (which we computed ourselves).
        #
        # We use _routing_buffer per layer to pass routing info across hooks.
        self._routing_buffer: dict[int, dict] = {}

    # ---- registration --------------------------------------------------------

    def register(self) -> int:
        n_hooks = 0
        for name, module in self.model.named_modules():
            cls = module.__class__.__name__
            if cls != "EmoSparseMoeBlock":
                continue
            layer_idx = self._extract_layer_idx(name)
            if layer_idx is None:
                continue
            # Hook the gate Linear to capture routing
            n_hooks += self._hook_layer(layer_idx, module)
        return n_hooks

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    @staticmethod
    def _extract_layer_idx(name: str) -> int | None:
        parts = name.split(".")
        for i, p in enumerate(parts):
            if p == "layers" and i + 1 < len(parts):
                try:
                    return int(parts[i + 1])
                except ValueError:
                    return None
        return None

    def _ensure_layer(self, layer_idx: int):
        if layer_idx in self.stats:
            return
        E = self.num_routed
        self.stats[layer_idx] = {
            "selection_count": torch.zeros(E, dtype=torch.float64),
            "routing_prob_sum": torch.zeros(E, dtype=torch.float64),
            "output_norm_sum_sq": torch.zeros(E, dtype=torch.float64),
            "output_norm_count": torch.zeros(E, dtype=torch.float64),
            "total_tokens": 0,
            "gram_sum": (
                torch.zeros((E, E), dtype=torch.float64)
                if self.collect_gram else None
            ),
            "gram_tokens": 0,
            # Per-forward transient buffers (reset by gate_hook each forward):
            "_per_expert_outputs": {},     # {expert_idx: (out_gpu, ks, ts)}
            "_selected_per_token": None,    # CPU copy
            "_selected_per_token_gpu": None,  # GPU tensor for vectorized scatter
            "_routed_probs": None,
        }

    def _hook_layer(self, layer_idx: int, block: nn.Module) -> int:
        self._ensure_layer(layer_idx)

        # Gate hook: capture routed probs + top-k indices.
        def gate_hook(_m, _inp, out):
            if out.ndim == 3:
                out = out.reshape(-1, out.shape[-1])
            logits = out.float()
            # Slice to routed-only and softmax
            routed_logits = logits[:, : self.num_routed]
            routed_probs = torch.softmax(routed_logits, dim=-1)
            top_w, top_i = torch.topk(routed_probs, self.top_k_routed, dim=-1)
            T = routed_probs.shape[0]

            # Update stats
            st = self.stats[layer_idx]
            st["total_tokens"] += T
            # Selection-conditioned: scatter top-w into per-expert accumulators
            for k_idx in range(self.top_k_routed):
                idx = top_i[:, k_idx].cpu()
                w = top_w[:, k_idx].double().cpu()
                st["selection_count"].scatter_add_(0, idx, torch.ones_like(w))
                st["routing_prob_sum"].scatter_add_(0, idx, w)

            # Stash routing buffer for this forward (used by down_proj hooks
            # and for vectorized Gram accumulation at block end).
            st["_selected_per_token"] = top_i.detach().cpu()
            st["_selected_per_token_gpu"] = top_i.detach()  # stays on GPU
            st["_routed_probs"] = routed_probs.detach().cpu() if self.collect_gram else None
            st["_per_expert_outputs"] = {}  # reset

        self.handles.append(block.gate.register_forward_hook(gate_hook))

        # Per-expert down_proj hook: capture each routed expert's per-token output.
        # The token order is non-trivial because experts process tokens in a
        # gather/scatter pattern. We need a way to know which token each row of
        # down_proj's output corresponds to. We capture the EXPERT input (top_x)
        # via a forward-pre hook on the expert MLP, then capture the down_proj
        # output paired with that top_x.
        #
        # In EmoSparseMoeBlock.forward (modeling_emo.py:380-394), each expert
        # is called as: current_state = hidden_states[None, top_x].reshape(-1, hidden)
        # and the result is added back at indices top_x in final_hidden_states.
        # The argument passed to expert(current_state) has shape (n_active, hidden);
        # the order matches torch.where(expert_mask[expert_idx]) which gives
        # (idx, top_x).
        #
        # To keep this simple and correct, we hook the EXPERT module itself
        # (which encapsulates gate_proj + up_proj + down_proj). The forward-pre
        # hook gives us no token-index info on its own.
        #
        # Instead, we use a *post-hook on the parent block* AFTER the routing
        # buffer is set. Inside the block-post hook we re-run a forward over
        # each routed expert using the captured top_x for that expert
        # (computed from selected_per_token). This is O(E_routed × n_tokens_per_expert)
        # FLOPs which is bounded by 2 × num_routed × hidden × intermediate × k/E
        # per token. Total ~ same as one MoE forward — acceptable for calibration.
        #
        # Actually simpler & matches what the block does: we attach hooks to each
        # expert.down_proj that record the OUTPUT and the n_active count. To pair
        # outputs with token indices we use the order: for expert e, top_x =
        # torch.where(expert_mask[e]) on the captured selected_per_token. The
        # outputs come back in that same order. Let's do that.

        def make_expert_hook(expert_idx: int):
            """Capture this expert's output tensor + the ordered token indices
            (from torch.where(expert_mask[e]) inside EmoSparseMoeBlock.forward).
            Stash both into the layer buffer; the block post-hook does the rest."""
            def hook(_m, _inp, out):
                if expert_idx >= self.num_routed:
                    return  # shared expert -- skip
                if out is None or out.numel() == 0:
                    return
                st = self.stats[layer_idx]
                out_f = out.float()  # (n_active, hidden), stays on GPU
                # Accumulate ||f_e(t)||^2 for ACP (cheap, do here)
                norms_sq = (out_f * out_f).sum(dim=-1)
                st["output_norm_sum_sq"][expert_idx] += norms_sq.sum().double().cpu()
                st["output_norm_count"][expert_idx] += float(out_f.shape[0])
                # For Gram: stash the output tensor itself (on GPU) and the
                # ordered token indices. The block post-hook will combine.
                if self.collect_gram and st["gram_tokens"] < self.gram_max_tokens:
                    sel = st.get("_selected_per_token_gpu")  # (T, top_k) on same device
                    if sel is None:
                        return
                    # expert_mask[e] shape (top_k, T) = (sel == e).T
                    # torch.where in row-major returns (k_indices, t_indices)
                    mask_eT = (sel == expert_idx).T  # (top_k, T)
                    ks, ts = torch.where(mask_eT)
                    if ks.numel() != out_f.shape[0]:
                        return
                    st["_per_expert_outputs"][expert_idx] = (out_f, ks, ts)
            return hook

        for e_idx, expert in enumerate(block.experts):
            self.handles.append(expert.down_proj.register_forward_hook(make_expert_hook(e_idx)))

        # Block post-hook: vectorized Gram accumulation
        if self.collect_gram:
            def block_post_hook(_m, _inp, _out):
                st = self.stats[layer_idx]
                if st["gram_tokens"] >= self.gram_max_tokens:
                    st["_per_expert_outputs"] = {}
                    st["_selected_per_token_gpu"] = None
                    st["_selected_per_token"] = None
                    return
                per_expert = st["_per_expert_outputs"]
                if not per_expert:
                    return
                sel = st.get("_selected_per_token_gpu")
                if sel is None:
                    return
                T = sel.shape[0]
                top_k = sel.shape[1]
                # Build per_token_outputs: (T, top_k, hidden) on GPU. For each
                # routed expert e, we have (out, ks, ts) where out[i] goes to
                # position (ts[i], ks[i]) in per_token_outputs.
                # Get hidden dim from any expert's output:
                any_out = next(iter(per_expert.values()))[0]
                hidden = any_out.shape[-1]
                device = any_out.device
                per_token_outs = torch.zeros(
                    (T, top_k, hidden), dtype=any_out.dtype, device=device,
                )
                for e_idx, (out, ks, ts) in per_expert.items():
                    per_token_outs[ts, ks] = out
                # Batched outer products: (T, top_k, top_k)
                outer = torch.bmm(per_token_outs, per_token_outs.transpose(1, 2))
                # Scatter into the layer's gram[E, E] (CPU float64)
                # gram[selected[t, k1], selected[t, k2]] += outer[t, k1, k2]
                i_idx = sel.unsqueeze(2).expand(-1, -1, top_k).reshape(-1)  # (T*K*K,)
                j_idx = sel.unsqueeze(1).expand(-1, top_k, -1).reshape(-1)
                flat = (i_idx.long() * self.num_routed + j_idx.long())
                # We need to drop entries where either index is >= num_routed
                # (shouldn't happen since sel is routed-only, but be safe)
                valid = (i_idx < self.num_routed) & (j_idx < self.num_routed)
                flat = flat[valid].cpu()
                vals = outer.reshape(-1)[valid].double().cpu()
                gram = st["gram_sum"]
                gram.view(-1).scatter_add_(0, flat, vals)
                st["gram_tokens"] += T
                # Clear per-forward buffers
                st["_per_expert_outputs"] = {}
                st["_selected_per_token_gpu"] = None
                st["_selected_per_token"] = None
            self.handles.append(block.register_forward_hook(block_post_hook))

        return 1 + len(block.experts) + (1 if self.collect_gram else 0)

    # ---- score computation ---------------------------------------------------

    def compute_scores(self) -> dict[str, dict[int, torch.Tensor]]:
        """Return {"acp": {layer_idx: tensor[E_routed]}}, the DO-ACP base score.

        ACP = CP × sqrt(E_t[||f_e||^2]), where CP is the conditional probability
        (mean routed-softmax weight over tokens that selected expert e).
        """
        acp: dict[int, torch.Tensor] = {}
        for L, st in self.stats.items():
            sel = st["selection_count"]
            rprob = st["routing_prob_sum"]
            # CP: conditional prob (selected-only mean)
            cp = (rprob / sel.clamp(min=1.0)).float()
            # ACP: CP × sqrt(E_t[||f_e||^2])
            norm_denom = st["output_norm_count"].clamp(min=1.0)
            magnitude = (st["output_norm_sum_sq"] / norm_denom).sqrt()
            acp[L] = (cp * magnitude.float()).clone()
        return {"acp": acp}

    def gram_matrices(self) -> dict[int, torch.Tensor]:
        """Return {layer_idx: G[E_routed, E_routed]} in float32."""
        out = {}
        for L, st in self.stats.items():
            if st["gram_sum"] is None:
                continue
            G = st["gram_sum"].clone()
            T = max(1, st["gram_tokens"])
            out[L] = (G / T).float()
        return out


# --- D-Optimal greedy selection ---------------------------------------------

def greedy_d_optimal(importance: torch.Tensor, gram: torch.Tensor, K: int) -> list[int]:
    """Return K indices maximizing log det(K_S + lambda I) greedily.

    K_ij = sqrt(I_i * I_j) * G_ij.
    lambda = (1/(K*E)) * sum_e K_ee.
    """
    E = importance.shape[0]
    I = importance.double().clamp(min=0)
    # Importance-weighted kernel (float64 throughout for numerical stability)
    sqrtI = I.sqrt()
    K_mat = (sqrtI.unsqueeze(1) * sqrtI.unsqueeze(0)) * gram.double()
    diag = K_mat.diagonal().clamp(min=0)
    lam = (1.0 / (K * E)) * float(diag.sum())

    chosen: list[int] = []
    A_inv = None  # inverse of (K_S + lam I), float64
    avail = set(range(E))
    for _ in range(K):
        best_e, best_gain = -1, -float("inf")
        for e in avail:
            kee = float(K_mat[e, e]) + lam
            if A_inv is None:
                gain = math.log(max(kee, 1e-30))
            else:
                k_eS = K_mat[e, chosen]  # float64
                schur = kee - float(k_eS @ A_inv @ k_eS)
                if schur <= 0:
                    continue
                gain = math.log(schur)
            if gain > best_gain:
                best_gain = gain
                best_e = e
        if best_e == -1:
            break
        chosen.append(best_e)
        avail.discard(best_e)
        # Update A_inv via direct re-inversion (K is small, ~7-14)
        S = chosen
        A = K_mat[S][:, S] + lam * torch.eye(len(S), dtype=torch.float64)
        A_inv = torch.linalg.inv(A)
    return chosen


# --- Calibration data --------------------------------------------------------

def get_calibration_text(tokenizer, num_seqs: int, seq_len: int) -> torch.Tensor:
    """Return shape (num_seqs, seq_len) token tensor from WikiText-103-raw train.

    Streams rows and tokenizes only enough text to fill the calibration budget,
    avoiding the multi-minute "tokenize the whole 1.8M-doc corpus" path.
    """
    from datasets import load_dataset
    need = num_seqs * seq_len
    # Heuristic: average ~4 chars/token, ~250 tokens/row on WikiText-103,
    # so we read need / 200 rows and add 50% slack. Cap at 10k rows.
    target_rows = min(10_000, max(200, (need // 200) * 2))
    log(f"streaming WikiText-103-raw train ({num_seqs} x {seq_len} = "
        f"{need:,} tokens; reading up to {target_rows} rows)")
    try:
        ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    except Exception:
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train", streaming=True)
        log("  WikiText-103 unavailable, fell back to WikiText-2 train")

    texts: list[str] = []
    rows_read = 0
    for row in ds:
        if row["text"].strip():
            texts.append(row["text"])
        rows_read += 1
        if rows_read >= target_rows:
            break

    text = "\n\n".join(texts)
    enc = tokenizer(text, return_tensors="pt").input_ids[0]
    while enc.numel() < need and rows_read < 200_000:
        # Not enough tokens — read more rows
        log(f"  only {enc.numel():,} tokens so far, reading more rows...")
        for row in ds:
            if row["text"].strip():
                texts.append(row["text"])
            rows_read += 1
            if rows_read >= target_rows + 5_000:
                break
        target_rows += 5_000
        text = "\n\n".join(texts)
        enc = tokenizer(text, return_tensors="pt").input_ids[0]
    if enc.numel() < need:
        log(f"  WARN: only {enc.numel():,} tokens, requested {need:,}; truncating num_seqs")
        num_seqs = enc.numel() // seq_len
    enc = enc[: num_seqs * seq_len].view(num_seqs, seq_len)
    log(f"  prepared calibration tensor: {tuple(enc.shape)} from {rows_read} rows")
    return enc


# --- Dense student construction ---------------------------------------------

def build_dense_student(
    teacher,
    adapter,
    importance_scores: dict[int, torch.Tensor],  # per-layer routed ACP scores
    gram_matrices: dict[int, torch.Tensor],
    K_routed: int,
    output_dir: str,
    save_dtype: torch.dtype = torch.bfloat16,
):
    """Build and save the dense student (DO-ACP, pure pruning).

    K_routed must equal k_routed = adapter.get_top_k(config): each layer keeps
    the top-k_routed routed experts chosen by DO-ACP (greedy D-optimal selection
    on the ACP-weighted output Gram matrix), one expert per group with no
    merging. The shared expert is appended as an additional group with α=1.0.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cfg = teacher.config
    L = cfg.num_hidden_layers
    num_routed = adapter.get_num_routed_experts(cfg)
    k_routed = adapter.get_top_k(cfg)  # = 7
    num_shared = adapter.get_num_shared_experts(cfg)
    d_expert = adapter.get_expert_intermediate_size(cfg)

    if K_routed != k_routed:
        raise ValueError(
            f"K_routed={K_routed} must equal k_routed={k_routed} (pure pruning)")
    num_groups_total = k_routed + num_shared
    d_dense = num_groups_total * d_expert
    log(f"K_routed={K_routed} -> {k_routed} pruned groups (1 expert each) "
        f"+ {num_shared} shared group(s); d_dense={d_dense}")

    # 1. Build dense student config + empty model
    dense_cfg = adapter.create_dense_config(cfg, num_groups_total)
    log(f"creating dense student via EmoForCausalLM with dense_intermediate_size={d_dense}")
    student = AutoModelForCausalLM.from_config(
        dense_cfg, trust_remote_code=True, torch_dtype=save_dtype,
    )
    student.eval()

    # 2. Copy non-MoE weights (attention, embeddings, all layernorms)
    teacher_state = teacher.state_dict()
    student_state = student.state_dict()
    copied = 0
    moe_keyparts = (".mlp.gate.", ".mlp.experts.", ".mlp.gate_proj.",
                    ".mlp.up_proj.", ".mlp.down_proj.")
    for k in list(student_state.keys()):
        if any(p in k for p in moe_keyparts):
            continue
        if k in teacher_state and teacher_state[k].shape == student_state[k].shape:
            student_state[k] = teacher_state[k].clone()
            copied += 1
    log(f"copied {copied} non-MoE tensors (attention/embed/lm_head/norms)")

    # 3. For each layer: DO-ACP select top-k_routed experts (pure pruning),
    #    concat with the shared expert.
    shared_indices = adapter.get_shared_expert_indices(cfg)
    assert len(shared_indices) == num_shared

    for layer_idx in range(L):
        if layer_idx not in importance_scores:
            log(f"  layer {layer_idx}: NO calibration data, skipping (will be random!)")
            continue
        scores = importance_scores[layer_idx]

        # DO-ACP selection: greedy D-optimal on the ACP-weighted output Gram.
        if gram_matrices is None or layer_idx not in gram_matrices:
            raise RuntimeError(f"DO-ACP requires gram matrices for layer {layer_idx}")
        selected = greedy_d_optimal(scores, gram_matrices[layer_idx], K_routed)

        # Pure pruning: one expert per group, ordered by score desc.
        groups = [[e] for e in sorted(selected, key=lambda e: float(scores[e]), reverse=True)]
        assert len(groups) == k_routed, f"got {len(groups)} groups, want {k_routed}"

        # Each group is a single expert (no merging); uniform DP scaling 1/k.
        group_reps = []  # list of (gate_proj_w, up_proj_w, down_proj_w)
        for g in groups:
            (e,) = g
            gp = teacher_state[f"model.layers.{layer_idx}.mlp.experts.{e}.gate_proj.weight"].float()
            upp = teacher_state[f"model.layers.{layer_idx}.mlp.experts.{e}.up_proj.weight"].float()
            dnp = teacher_state[f"model.layers.{layer_idx}.mlp.experts.{e}.down_proj.weight"].float()
            group_reps.append((gp, upp, dnp))
        alphas_routed = [1.0 / k_routed] * k_routed

        # Concatenate: 7 routed groups + 1 shared group
        gate_proj_blocks = []
        up_proj_blocks = []
        down_proj_blocks = []  # column-concat with alpha scaling

        for (gp, upp, dnp), a in zip(group_reps, alphas_routed):
            gate_proj_blocks.append(gp)
            up_proj_blocks.append(upp)
            down_proj_blocks.append(a * dnp)

        # Shared expert (copy direct, scale=1.0)
        for shared_e in shared_indices:
            gp = teacher_state[f"model.layers.{layer_idx}.mlp.experts.{shared_e}.gate_proj.weight"].float()
            upp = teacher_state[f"model.layers.{layer_idx}.mlp.experts.{shared_e}.up_proj.weight"].float()
            dnp = teacher_state[f"model.layers.{layer_idx}.mlp.experts.{shared_e}.down_proj.weight"].float()
            gate_proj_blocks.append(gp)
            up_proj_blocks.append(upp)
            down_proj_blocks.append(1.0 * dnp)

        # Row-concat gate/up; column-concat down
        gate_concat = torch.cat(gate_proj_blocks, dim=0)  # (d_dense, hidden)
        up_concat = torch.cat(up_proj_blocks, dim=0)
        down_concat = torch.cat(down_proj_blocks, dim=1)  # (hidden, d_dense)

        student_state[f"model.layers.{layer_idx}.mlp.gate_proj.weight"] = gate_concat.to(save_dtype)
        student_state[f"model.layers.{layer_idx}.mlp.up_proj.weight"] = up_concat.to(save_dtype)
        student_state[f"model.layers.{layer_idx}.mlp.down_proj.weight"] = down_concat.to(save_dtype)

    # Load into student
    student.load_state_dict(student_state, strict=False)

    # Save
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(out, safe_serialization=True)
    # Bundle the modeling+configuration files so trust_remote_code can load
    # from this dir without needing internet access. The auto_map in
    # the config points to local relative paths.
    import shutil
    teacher_path = Path(teacher.config._name_or_path) if hasattr(teacher.config, "_name_or_path") else None
    src_dir = teacher_path if teacher_path and teacher_path.exists() else None
    if src_dir is not None:
        for fname in ("modeling_emo.py", "configuration_emo.py"):
            src = src_dir / fname
            if src.exists():
                shutil.copy(src, out / fname)
    # Tokenizer
    tok = AutoTokenizer.from_pretrained(
        teacher.config._name_or_path, trust_remote_code=True,
    )
    tok.save_pretrained(out)
    log(f"saved dense student to {out}")
    return student


# --- PPL eval ---------------------------------------------------------------

def wikitext_ppl(model, tokenizer, num_chunks: int = 50, seq_len: int = 4096) -> float:
    """Compute CE/PPL manually from logits to avoid EmoForCausalLM's loss path
    (which assumes router_logits exist and crashes on dense-only models)."""
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(row["text"] for row in ds if row["text"].strip())
    enc = tokenizer(text, return_tensors="pt").input_ids[0]
    needed = num_chunks * seq_len
    if enc.numel() < needed:
        num_chunks = enc.numel() // seq_len
    device = next(model.parameters()).device
    total_loss = 0.0
    total_tokens = 0
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for i in range(num_chunks):
            ids = enc[i * seq_len : (i + 1) * seq_len].to(device).unsqueeze(0)
            out = model(input_ids=ids, output_router_logits=False)
            logits = out.logits  # (1, seq, vocab)
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = ids[:, 1:].contiguous()
            n = shift_labels.numel()
            loss_sum = loss_fn(shift_logits.view(-1, shift_logits.size(-1)),
                               shift_labels.view(-1))
            total_loss += float(loss_sum.item())
            total_tokens += n
    return math.exp(total_loss / total_tokens)


# --- Driver ------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--k-routed", type=int, default=7,
                    help="Routed experts to keep; must equal the teacher's "
                         "top-k (pure pruning).")
    ap.add_argument("--calib-sequences", type=int, default=512)
    ap.add_argument("--calib-seq-len", type=int, default=2048)
    ap.add_argument("--calib-batch-size", type=int, default=2)
    ap.add_argument("--gram-max-tokens", type=int, default=200_000)
    ap.add_argument("--eval-ppl", action="store_true",
                    help="Eval WikiText-2 PPL of the merged student after save")
    ap.add_argument("--ppl-chunks", type=int, default=50)
    ap.add_argument("--skip-merge", action="store_true",
                    help="Only run calibration, save importance dict, don't merge")
    ap.add_argument("--importance-cache", type=str, default=None,
                    help="Load importance dict from this path (skips calibration)")
    args = ap.parse_args()

    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from modules.model_adapters import EmoAdapter
    from transformers import AutoModelForCausalLM, AutoTokenizer

    log(f"loading teacher {args.teacher} in bf16")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.teacher, trust_remote_code=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher, trust_remote_code=True, dtype=torch.bfloat16, device_map="auto",
    )
    teacher.eval()
    teacher.config._name_or_path = str(Path(args.teacher).resolve())
    log(f"loaded in {time.time()-t0:.1f}s, device={next(teacher.parameters()).device}")

    adapter = EmoAdapter()
    cfg = teacher.config
    num_routed = adapter.get_num_routed_experts(cfg)
    num_shared = adapter.get_num_shared_experts(cfg)
    k_routed = adapter.get_top_k(cfg)
    log(f"adapter: num_routed={num_routed}, num_shared={num_shared}, k_routed={k_routed}")

    # Calibration --------------------------------------------------------------
    importance_path = Path(args.output).parent / "importance.pt"

    if args.importance_cache:
        log(f"loading cached importance from {args.importance_cache}")
        cache = torch.load(args.importance_cache)
        all_scores = cache["scores"]
        gram_mats = cache.get("gram")
    else:
        log("=== calibration ===")
        calibrator = EmoRoutingCalibrator(
            teacher,
            num_routed=num_routed,
            num_shared=num_shared,
            top_k_routed=k_routed,
            collect_gram=True,
            gram_max_tokens=args.gram_max_tokens,
        )
        n_hooks = calibrator.register()
        log(f"registered {n_hooks} hooks")
        calib = get_calibration_text(tok, args.calib_sequences, args.calib_seq_len)
        device = next(teacher.parameters()).device
        n_batches = (calib.shape[0] + args.calib_batch_size - 1) // args.calib_batch_size
        log(f"running calibration: {calib.shape[0]} seqs x {calib.shape[1]} toks "
            f"= {calib.numel():,} tokens, batch size {args.calib_batch_size}")
        try:
            with torch.no_grad():
                for b in range(n_batches):
                    s = b * args.calib_batch_size
                    e = min(calib.shape[0], s + args.calib_batch_size)
                    ids = calib[s:e].to(device)
                    teacher(input_ids=ids)
                    if (b + 1) % 10 == 0:
                        log(f"  batch {b+1}/{n_batches}")
        finally:
            calibrator.remove()
        all_scores = calibrator.compute_scores()
        gram_mats = calibrator.gram_matrices()
        importance_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"scores": all_scores, "gram": gram_mats}, importance_path)
        log(f"saved importance + gram to {importance_path}")

    if args.skip_merge:
        log("--skip-merge set; done.")
        return 0

    # DO-ACP uses the ACP base score + output Gram matrix.
    importance_scores = all_scores["acp"]

    log(f"=== merging with DO-ACP, K_routed={args.k_routed} (pure pruning) ===")
    student = build_dense_student(
        teacher=teacher,
        adapter=adapter,
        importance_scores=importance_scores,
        gram_matrices=gram_mats,
        K_routed=args.k_routed,
        output_dir=args.output,
        save_dtype=torch.bfloat16,
    )

    # Optional PPL eval --------------------------------------------------------
    if args.eval_ppl:
        # Free teacher to make room for student
        del teacher
        torch.cuda.empty_cache()
        log(f"loading student back from {args.output} for PPL eval")
        student = AutoModelForCausalLM.from_pretrained(
            args.output, trust_remote_code=True, dtype=torch.bfloat16, device_map="auto",
        )
        student.eval()
        log(f"=== PPL eval (WikiText-2, {args.ppl_chunks} x 4096 tokens) ===")
        ppl = wikitext_ppl(student, tok, num_chunks=args.ppl_chunks)
        log(f"pre-distill PPL = {ppl:.3f}")
        with open(Path(args.output) / "pre_distill_ppl.json", "w") as f:
            json.dump({"ppl": ppl, "scoring": "do_acp", "k_routed": args.k_routed,
                       "grouping": "none", "dp_scaling": "uniform"}, f, indent=2)

    return 0


if __name__ == "__main__":
    sys.exit(main())
