#!/bin/bash
# ============================================================
# EMO / StdMoE post-distill WikiText-2 PPL
# ============================================================
# Auto-discovers the distilled EMO and StdMoE students and computes WikiText-2
# perplexity (the "Post" column of Table 11). Uses the dense-safe PPL path from
# emo_calibrate_and_merge.wikitext_ppl (output_router_logits=False), since the
# native EmoForCausalLM loss path assumes router logits.
#
# Usage:
#   cd <repo-root>
#   bash scripts/run_emo_wt2_ppl.sh
# ============================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_PROGRESS_BARS=1

timestamp() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(timestamp)] $*"; }

mapfile -t MODELS < <(
  for d in checkpoints/emo_distill/distilled/final checkpoints/stdmoe_distill/distilled/final; do
    [ -f "$d/config.json" ] && echo "$d"
  done
)
if [ "${#MODELS[@]}" -eq 0 ]; then
  log "No distilled students found — run run_emo_pipeline.sh / run_stdmoe_pipeline.sh first"
  exit 0
fi

log "Computing WikiText-2 PPL for ${#MODELS[@]} student(s)"
for model in "${MODELS[@]}"; do
    outdir="$model/eval_results"; mkdir -p "$outdir"
    CUDA_VISIBLE_DEVICES=0 uv run python - "$model" "$outdir/wt2_ppl.json" <<'PYEOF'
import json, sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, "scripts")
from emo_calibrate_and_merge import wikitext_ppl

model_dir, out_path = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_dir, trust_remote_code=True, dtype=torch.bfloat16, device_map="auto",
).eval()
ppl = wikitext_ppl(model, tok, num_chunks=50, seq_len=4096)
Path(out_path).write_text(json.dumps({"wt2_ppl": ppl}, indent=2))
print(f"  {model_dir}: WikiText-2 PPL = {ppl:.3f}")
PYEOF
done
log "DONE"
