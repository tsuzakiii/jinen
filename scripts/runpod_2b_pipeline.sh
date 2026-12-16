#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# DiffLoopLM v2-MoE (~1.970B / PRESET_MIMIMO_2B_24EXP) Turnkey 8xH100 Pipeline
#   Stage 1: 4k Pretraining with TST v2 Sandwich -> s=1 Recovery + Step-300 Warm-Clone
#   Stage 2: 32k Long-Context Mid-Training (RoPE ABF 500k + Grad Ckpt + 6% Tool/Reason)
# Protected by runpod_2b_watchdog_guard.py (hard 11.3h / $245 budget cutoff).
# ==============================================================================

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
WORK_ROOT="${WORK_ROOT:-/workspace/diffloop_2b_run}"
TOKENIZER_PATH="${TOKENIZER_PATH:-$REPO_ROOT/data/ja_showcase_1b/tokenizer.json}"

STAGE1_SHARDS="${WORK_ROOT}/shards_stage1"
STAGE2_SHARDS="${WORK_ROOT}/shards_stage2_midtrain"
STAGE1_OUT="${WORK_ROOT}/ckpt_stage1_4k"
STAGE2_OUT="${WORK_ROOT}/ckpt_stage2_32k"
WATCHDOG_HB="${WORK_ROOT}/status_heartbeat.json"

STAGE1_MAX_TOKENS="${STAGE1_MAX_TOKENS:-50000000000}"   # 50B ceiling (disk bounded by --keep-max-shards 150)
STAGE2_MAX_TOKENS="${STAGE2_MAX_TOKENS:-10000000000}"   # 10B ceiling (disk bounded by --keep-max-shards 60)
SHARD_TOKENS="${SHARD_TOKENS:-50000000}"                # ~100 MB uint16 per shard (~45s startup!)
SHARD_WORKERS="${SHARD_WORKERS:-32}"                    # Leave ample vCPUs for 8 DDP ranks & OS
VAL_MOD="${VAL_MOD:-200}"                               # 0.5% disjoint val bucket -> ~75k-125k val toks at shard_0000
VAL_TOKENS_PER_SPLIT="${VAL_TOKENS_PER_SPLIT:-2000000}" # Target 2M val tokens per split
MAX_WALL_HOURS="${MAX_WALL_HOURS:-11.3}"
MAX_BUDGET_USD="${MAX_BUDGET_USD:-245.0}"

STAGE1_TARGET_HOURS="${STAGE1_TARGET_HOURS:-7.8}"       # Auto-calibrated after step 60
STAGE2_TARGET_HOURS="${STAGE2_TARGET_HOURS:-1.6}"       # Auto-calibrated after step 60 -> ~9.6h total (<$210)
HOURLY_COST_USD="${HOURLY_COST_USD:-21.52}"
POD_BOOT_TS="${POD_BOOT_TS:-$(date +%s)}"
NPROC="${NPROC:-8}"
STAGE1_BATCH_SIZE="${STAGE1_BATCH_SIZE:-4}"
if [[ -z "${STAGE1_GRAD_ACCUM:-}" ]]; then
    if (( NPROC <= 4 )); then STAGE1_GRAD_ACCUM=8; else STAGE1_GRAD_ACCUM=4; fi
fi
STAGE2_BATCH_SIZE="${STAGE2_BATCH_SIZE:-1}"
STAGE2_GRAD_ACCUM="${STAGE2_GRAD_ACCUM:-2}"
STAGE1_STEPS="${STAGE1_STEPS:-28610}"                   # Initial estimate before step-60 wall-clock calibration
STAGE2_STEPS="${STAGE2_STEPS:-5722}"                    # Initial estimate before step-60 wall-clock calibration

mkdir -p "$WORK_ROOT" "$STAGE1_SHARDS" "$STAGE2_SHARDS" "$STAGE1_OUT" "$STAGE2_OUT"

echo "[1/6] Installing streaming dependencies & checking H100 / NVLink / Triton..."
if ! $PYTHON_BIN -c "import datasets, zstandard, tokenizers, numpy" 2>/dev/null; then
    $PYTHON_BIN -m pip install -q --break-system-packages datasets zstandard tokenizers \
        || $PYTHON_BIN -m pip install -q datasets zstandard tokenizers
fi

$PYTHON_BIN - <<'PY'
import sys, torch, triton
sys.path.insert(0, "src")
import diff_loop_llm
assert torch.cuda.is_available(), "CUDA not available"
n_gpu = torch.cuda.device_count()
print(f"Detected GPUs: {n_gpu} x {torch.cuda.get_device_name(0)}, torch={torch.__version__}, triton={triton.__version__}")
for i in range(n_gpu):
    props = torch.cuda.get_device_properties(i)
    print(f"  GPU {i}: {props.name}, VRAM={props.total_memory / 1024**3:.1f} GiB")
if hasattr(torch, "_grouped_mm"):
    x = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(4, 256, 128, device="cuda", dtype=torch.bfloat16)
    offs = torch.tensor([8, 16, 24, 32], device="cuda", dtype=torch.int32)
    y = torch._grouped_mm(x, w.transpose(-2, -1), offs=offs)
    assert y.shape == (32, 256)
    print("torch._grouped_mm SM90/BF16 sanity check: OK")
PY
nvidia-smi topo -m || true

TRAIN_PID_FILE="${WORK_ROOT}/train.pid"
WATCHDOG_PID=""
SHARDER1_PID=""
SHARDER2_PID=""

cleanup() {
    for pid_var in "$SHARDER1_PID" "$SHARDER2_PID"; do
        if [[ -n "$pid_var" ]] && kill -0 "$pid_var" 2>/dev/null; then
            kill "$pid_var" 2>/dev/null || true
        fi
    done
}
trap cleanup EXIT

wait_for_initial_shards() {
    local shards_dir="$1"
    local sharder_pid="$2"
    local log_file="$3"
    local min_val_bytes="$4"
    local max_wait_sec="${5:-900}"
    local waited=0
    echo "Waiting for initial shard_0000.uint16.bin and disjoint val_{ja,en,code_tool}.uint16.bin in $shards_dir ..."
    while true; do
        if ! kill -0 "$sharder_pid" 2>/dev/null; then
            echo "ERROR: Background sharder exited prematurely (PID=$sharder_pid). Tail of $log_file:" >&2
            tail -n 40 "$log_file" >&2 || true
            return 1
        fi
        local s0="${shards_dir}/shard_0000.uint16.bin"
        local vj="${shards_dir}/val_ja.uint16.bin"
        local ve="${shards_dir}/val_en.uint16.bin"
        local vc="${shards_dir}/val_code_tool.uint16.bin"
        if [[ -s "$s0" && -s "$vj" && -s "$ve" && -s "$vc" ]]; then
            local b_j b_e b_c
            b_j=$(wc -c < "$vj")
            b_e=$(wc -c < "$ve")
            b_c=$(wc -c < "$vc")
            if (( b_j >= min_val_bytes && b_e >= min_val_bytes && b_c >= min_val_bytes )); then
                echo "Initial shards + val splits ready after ${waited}s (val bytes: ja=${b_j}, en=${b_e}, code_tool=${b_c})."
                return 0
            fi
        fi
        if (( waited >= max_wait_sec )); then
            echo "ERROR: Timed out after ${max_wait_sec}s waiting for initial shards/val files in $shards_dir" >&2
            tail -n 40 "$log_file" >&2 || true
            return 1
        fi
        sleep 2
        waited=$((waited + 2))
    done
}

echo "[2/6] Launching in-pod financial dead-man's-switch watchdog (${MAX_WALL_HOURS}h / \$${MAX_BUDGET_USD} cap @ \$${HOURLY_COST_USD}/hr)..."
$PYTHON_BIN scripts/runpod_2b_watchdog_guard.py \
    --max-wall-hours "$MAX_WALL_HOURS" \
    --hourly-cost-usd "$HOURLY_COST_USD" \
    --max-budget-usd "$MAX_BUDGET_USD" \
    --post-exit-grace-min 25 \
    --poll-interval-sec 60 \
    --start-timestamp "$POD_BOOT_TS" \
    --train-pid-file "$TRAIN_PID_FILE" \
    --metrics-path "${STAGE1_OUT}/metrics.jsonl,${STAGE2_OUT}/metrics.jsonl" \
    --checkpoint-dir "$WORK_ROOT" \
    --heartbeat-path "$WATCHDOG_HB" \
    --target-total-tokens "$((STAGE1_MAX_TOKENS + STAGE2_MAX_TOKENS))" \
    --on-abort-action auto \
    --has-ckpt-action stop \
    --on-clean-exit stop \
    --clean-exit-grace-min 20 \
    --verify-auth-on-start \
    > "${WORK_ROOT}/watchdog.log" 2>&1 &
WATCHDOG_PID=$!

echo "[3/6] Starting background streaming Stage-1 sharder (45% JA / 25% EN / 27% Code+Math / 3% Tool)..."
$PYTHON_BIN scripts/prepare_2b_stream_shards.py \
    --tokenizer "$TOKENIZER_PATH" \
    --output-dir "$STAGE1_SHARDS" \
    --stage stage1 \
    --max-tokens "$STAGE1_MAX_TOKENS" \
    --shard-tokens "$SHARD_TOKENS" \
    --val-mod "$VAL_MOD" \
    --val-tokens-per-split "$VAL_TOKENS_PER_SPLIT" \
    --keep-max-shards 300 \
    --num-workers "$SHARD_WORKERS" \
    > "${WORK_ROOT}/sharder_stage1.log" 2>&1 &
SHARDER1_PID=$!
wait_for_initial_shards "$STAGE1_SHARDS" "$SHARDER1_PID" "${WORK_ROOT}/sharder_stage1.log" 4100

echo "[4/6] Launching Stage-1 4k Pretraining (torchrun 8xH100, target=${STAGE1_TARGET_HOURS}h, TST v2 Sandwich -> s=1 Recovery)..."
torchrun --standalone --nproc_per_node="${NPROC}" scripts/train.py \
    --preset diffloop_v2_moe_2b \
    --data-shards-dir "$STAGE1_SHARDS" \
    --output-dir "$STAGE1_OUT" \
    --context-length 4096 \
    --batch-size "${STAGE1_BATCH_SIZE}" \
    --grad-accum-steps "${STAGE1_GRAD_ACCUM}" \
    --max-steps "$STAGE1_STEPS" \
    --target-wall-hours "$STAGE1_TARGET_HOURS" \
    --warmup-steps 300 \
    --schedule glide_wsd \
    --cooldown-frac 0.15 \
    --glide-min-mult 0.40 \
    --optimizer muon \
    --turbo-muon \
    --cautious-wd \
    --muon-split-concat \
    --muon-lr 0.008 \
    --muon-wd 0.018 \
    --adamw-lr 2.5e-4 \
    --engram-lr-mult 10.0 \
    --cce-filter-eps 0 \
    --varloop-detached-r1 \
    --varloop-detached-r3-prob 0.35 \
    --varloop-r1-every 4 \
    --varloop-warm-clone-r3-step 300 \
    --tst-sandwich \
    --tst-bag-size 2 \
    --tst-frac 0.25 \
    --tst-decay 0.65 \
    --eval-every 1000 \
    --eval-context-length 2048 \
    --eval-batch-size 4 \
    --eval-batches 32 \
    --log-every 25 \
    --save-every 500 \
    --resume-auto &
MAIN_PID=$!
echo "$MAIN_PID" > "$TRAIN_PID_FILE"
wait "$MAIN_PID"
if [[ -n "$SHARDER1_PID" ]] && kill -0 "$SHARDER1_PID" 2>/dev/null; then
    kill "$SHARDER1_PID" 2>/dev/null || true
    wait "$SHARDER1_PID" 2>/dev/null || true
fi

STAGE1_FINAL=$($PYTHON_BIN - "$STAGE1_OUT" <<'PY'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
comp = d / "completed.json"
if comp.exists():
    fp = json.loads(comp.read_text(encoding="utf-8")).get("final_checkpoint", "")
    if fp and pathlib.Path(fp).exists():
        print(fp)
        sys.exit(0)
cands = sorted(list(d.glob("model-final-step-*.pt")) + [p for p in [d / "ckpt_latest.pt", d / "ckpt_prev_good.pt"] if p.exists()], key=lambda p: p.stat().st_mtime, reverse=True)
if cands:
    print(str(cands[0]))
PY
)
if [[ -z "$STAGE1_FINAL" ]]; then
    echo "ERROR: Stage-1 checkpoint not found under $STAGE1_OUT" >&2
    exit 1
fi
echo "[5/6] Streaming Stage-2 Mid-Training shards (45% JA / 25% EN / 24% Code+Math / 6% Tool) & waiting for initial shard + val splits..."
$PYTHON_BIN scripts/prepare_2b_stream_shards.py \
    --tokenizer "$TOKENIZER_PATH" \
    --output-dir "$STAGE2_SHARDS" \
    --stage stage2_midtrain \
    --max-tokens "$STAGE2_MAX_TOKENS" \
    --shard-tokens "$SHARD_TOKENS" \
    --val-mod "$VAL_MOD" \
    --val-tokens-per-split "$VAL_TOKENS_PER_SPLIT" \
    --keep-max-shards 120 \
    --num-workers "$SHARD_WORKERS" \
    > "${WORK_ROOT}/sharder_stage2.log" 2>&1 &
SHARDER2_PID=$!
wait_for_initial_shards "$STAGE2_SHARDS" "$SHARDER2_PID" "${WORK_ROOT}/sharder_stage2.log" 4100

echo "[6/6] Launching Stage-2 32k Mid-Training (target=${STAGE2_TARGET_HOURS}h, RoPE ABF 500k + Grad Ckpt + Zero-TST s=1)..."
torchrun --standalone --nproc_per_node="${NPROC}" scripts/train.py \
    --preset diffloop_v2_moe_2b \
    --init-from-checkpoint "$STAGE1_FINAL" \
    --data-shards-dir "$STAGE2_SHARDS" \
    --output-dir "$STAGE2_OUT" \
    --context-length 32768 \
    --rope-theta 500000.0 \
    --grad-checkpoint \
    --batch-size "${STAGE2_BATCH_SIZE:-1}" \
    --grad-accum-steps "${STAGE2_GRAD_ACCUM:-2}" \
    --max-steps "$STAGE2_STEPS" \
    --target-wall-hours "$STAGE2_TARGET_HOURS" \
    --warmup-steps 200 \
    --schedule cosine \
    --cooldown-frac 0.30 \
    --min-lr-ratio 0.05 \
    --optimizer muon \
    --turbo-muon \
    --cautious-wd \
    --muon-split-concat \
    --muon-lr 0.004 \
    --muon-wd 0.018 \
    --adamw-lr 1.2e-4 \
    --engram-lr-mult 5.0 \
    --cce-filter-eps 0 \
    --varloop-detached-r1 \
    --varloop-detached-r3-prob 0.35 \
    --varloop-r1-every 4 \
    --eval-every 250 \
    --eval-context-length 8192 \
    --eval-batch-size 1 \
    --eval-batches 16 \
    --log-every 25 \
    --save-every 250 \
    --resume-auto &
MAIN2_PID=$!
echo "$MAIN2_PID" > "$TRAIN_PID_FILE"
wait "$MAIN2_PID"

echo "completed" > "${WORK_ROOT}/pipeline_done.flag"
echo "Pipeline finished successfully. Stage-2 checkpoints in $STAGE2_OUT"
