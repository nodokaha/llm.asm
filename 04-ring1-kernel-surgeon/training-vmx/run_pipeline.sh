#!/usr/bin/env bash
# ============================================================================
# training-vmx/run_pipeline.sh — 軽量モデル訓練パイプライン（段階実行）
#
# 使い方:
#   ./training-vmx/run_pipeline.sh all        # 全段階を順に
#   ./training-vmx/run_pipeline.sh sft        # 1段階だけ
#   ./training-vmx/run_pipeline.sh --force grpo   # 完了印を無視して再実行
#
# 段階:
#   check    /dev/kvm・GPU・venv・検証器アセットの確認
#   model    MiniCPM5-1B を models/minicpm5-1b-bf16 へ取得
#   teacher  DeepSeek 教師＋KVM検証フィルタで SFT データ生成（要 .env）
#   sft      LoRA SFT（終わると runs/sft-minicpm5-1b/merged ができる）
#   grpo     LoRA GRPO（報酬は KVM 検証器。/dev/kvm 必須）
#   eval     base / sft / grpo の3者を val で評価し JSON を残す
#   export   merged → GGUF (Q4_K_M) 変換
#   pack     GGUF → .r1m（Ring -1 用フラット形式、2GiB スパース）
#
# 各段階は runs/.done-<stage> の完了印で再開可能にする。
# 前提: setup_instance.sh 実行済み、教師段階のみ .env の DEEPSEEK_API_KEY。
# ============================================================================
set -euo pipefail

PROJ="${PROJ:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$PROJ"
PY=".venv/bin/python"
CFG_SFT="training-vmx/configs/sft_minicpm5_1b.yaml"
CFG_GRPO="training-vmx/configs/grpo_minicpm5_1b.yaml"
DATASET_DIR="runs/dataset_600_1b"

if [[ -f .env ]]; then
    set -a; . ./.env; set +a
fi

FORCE=0
if [[ "${1:-}" == "--force" ]]; then FORCE=1; shift; fi
STAGE="${1:-all}"

done_mark() { [[ $FORCE -eq 0 && -f "runs/.done-$1" ]]; }
mark_done() { mkdir -p runs; touch "runs/.done-$1"; }

stage_check() {
    [[ -e /dev/kvm ]] || { echo "ERROR: /dev/kvm が無い（GRPO 不可）" >&2; exit 1; }
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    [[ -x $PY ]] || { echo "ERROR: .venv が無い。setup_instance.sh を先に" >&2; exit 1; }
    [[ -f guest/vmlinuz ]] || { echo "ERROR: guest/vmlinuz が無い" >&2; exit 1; }
    [[ -f build/verifier-initramfs.cpio.gz ]] || { echo "ERROR: verifier-initramfs が無い" >&2; exit 1; }
    echo "check OK"
}

stage_model() {
    if [[ -f models/minicpm5-1b-bf16/config.json ]]; then echo "model 取得済み"; return; fi
    $PY - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("openbmb/MiniCPM5-1B", local_dir="models/minicpm5-1b-bf16")
print("downloaded openbmb/MiniCPM5-1B -> models/minicpm5-1b-bf16")
EOF
}

stage_teacher() {
    if [[ -f $DATASET_DIR/sft_train.jsonl ]]; then echo "教師データ生成済み"; return; fi
    [[ -n "${DEEPSEEK_API_KEY:-}" ]] || { echo "ERROR: DEEPSEEK_API_KEY が .env に無い" >&2; exit 1; }
    $PY dataset/generate_deepseek.py --model deepseek-flash \
        --out-dir "$DATASET_DIR" --kvm-workers 4
}

stage_sft() {
    $PY training/sft_minicpm5.py --config "$CFG_SFT"
}

stage_grpo() {
    [[ -e /dev/kvm ]] || { echo "ERROR: /dev/kvm が無い（GRPO 不可）" >&2; exit 1; }
    $PY training/grpo_minicpm5.py --config "$CFG_GRPO"
}

stage_eval() {
    mkdir -p runs/eval-1b
    $PY training/eval_model.py --model-path models/minicpm5-1b-bf16 \
        --tag base --split val --out-json runs/eval-1b/base.json
    $PY training/eval_model.py --model-path runs/sft-minicpm5-1b/merged \
        --tag sft --split val --out-json runs/eval-1b/sft.json
    $PY training/eval_model.py --model-path runs/grpo-minicpm5-1b/merged \
        --tag grpo --split val --out-json runs/eval-1b/grpo.json
}

stage_export() {
    ./scripts/export_gguf.sh runs/grpo-minicpm5-1b/merged models/gguf-1b minicpm5-1b-surgeon
}

stage_pack() {
    GGUF_IN="$PROJ/models/gguf-1b/minicpm5-1b-surgeon-q4_k_m.gguf" \
    HF_TOK_DIR="$PROJ/runs/grpo-minicpm5-1b/merged" \
    OUT_R1M="$PROJ/models/minicpm5-1b-surgeon.r1m" \
    LLAMA_GGUF_PY="/opt/llama.cpp/gguf-py" \
    $PY scripts/pack_r1model.py
    ls -lh models/minicpm5-1b-surgeon.r1m
}

run_stage() {
    local s="$1"
    if done_mark "$s"; then echo "== $s: 完了印あり、スキップ（--force で再実行）"; return; fi
    echo "== $s =="
    "stage_$s"
    mark_done "$s"
}

case "$STAGE" in
    all)
        for s in check model teacher sft grpo eval export pack; do run_stage "$s"; done
        ;;
    check|model|teacher|sft|grpo|eval|export|pack)
        run_stage "$STAGE"
        ;;
    *)
        echo "usage: $0 [--force] {all|check|model|teacher|sft|grpo|eval|export|pack}" >&2
        exit 2
        ;;
esac
echo "完了: $STAGE"
