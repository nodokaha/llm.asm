#!/usr/bin/env bash
# ============================================================================
# training-vmx/setup_instance.sh — クラウド訓練インスタンスの初期構築
#
# 対象: Ubuntu 22.04 x86-64、NVIDIA GPU 1枚、/dev/kvm が使えること。
#   - Oracle Cloud なら VM.GPU 系か BM.GPU 系（起動後に本スクリプトの
#     KVM ゲートで判定する。/dev/kvm が無ければ GRPO の報酬検証が
#     回らないので、その場合は SFT までで止めること）。
#   - Akamai (Linode) はネスト仮想化非対応のため GRPO 不可（SFT のみ）。
#
# やること:
#   1. /dev/kvm と GPU の事前確認（ゲート）
#   2. apt パッケージ（QEMU、busybox、ビルド道具、カーネルヘッダ）
#   3. Python venv と訓練/検証用パッケージ
#   4. llama.cpp を /opt/llama.cpp にビルド（GGUF 変換・量子化用）
#   5. 検証器アセット: guest/vmlinuz の配置と verifier-initramfs の生成
#      （vmlinuz と bench_mod の .ko は同じカーネル版で揃える）
#
# 冪等: 何度流してもよい（済んだ手順はスキップする）。
# ============================================================================
set -euo pipefail

PROJ="${PROJ:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$PROJ"

echo "== [0/5] 事前確認 =="
if [[ ! -e /dev/kvm ]]; then
    echo "ERROR: /dev/kvm が無い。このインスタンスでは GRPO の KVM 検証が回らない。" >&2
    echo "       SFT だけなら継続できるが、フルパイプラインは KVM 必須。" >&2
    echo "       Oracle ならシェイプ変更（VM.GPU/BM.GPU）か、起動直後に" >&2
    echo "       ls -l /dev/kvm で再確認すること。" >&2
    exit 1
fi
echo "OK: /dev/kvm あり"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
else
    echo "WARN: nvidia-smi が無い。GPU ドライバの導入が別途必要。" >&2
fi

echo "== [1/5] apt パッケージ =="
sudo apt-get update
sudo apt-get install -y \
    build-essential cmake git python3 python3-venv python3-pip \
    qemu-system-x86 cpu-checker busybox-static cpio gzip \
    nasm xorriso grub-pc-bin mtools ovmf \
    "linux-headers-$(uname -r)"

echo "== [2/5] Python venv =="
if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv .venv
fi
.venv/bin/pip install --upgrade pip
# バージョンは上流 README の依存一覧に合わせ、torch は CUDA 同梱版を入れる。
.venv/bin/pip install \
    torch transformers trl peft datasets accelerate tensorboard \
    capstone fastapi uvicorn pyyaml httpx gguf huggingface-hub

echo "== [3/5] llama.cpp (/opt/llama.cpp) =="
if [[ ! -x /opt/llama.cpp/build/bin/llama-quantize ]]; then
    sudo git clone --depth 1 https://github.com/ggml-org/llama.cpp /opt/llama.cpp
    sudo cmake -S /opt/llama.cpp -B /opt/llama.cpp/build -DCMAKE_BUILD_TYPE=Release
    sudo cmake --build /opt/llama.cpp/build -j"$(nproc)" --target llama-quantize llama-bench
fi

echo "== [4/5] 検証器アセット（vmlinuz + verifier-initramfs） =="
# vmlinuz と bench_mod の .ko は同じカーネル版でなければならない。
# インスタンス自身の /boot のカーネルを使えば版が揃う。
KVER="$(uname -r)"
if [[ ! -f guest/vmlinuz ]]; then
    sudo cp "/boot/vmlinuz-$KVER" guest/vmlinuz
    sudo chown "$(id -u):$(id -g)" guest/vmlinuz
    echo "guest/vmlinuz <- /boot/vmlinuz-$KVER"
fi
export KDIR="${KDIR:-/lib/modules/$KVER/build}"
# surgeon_bench.ko はリポジトリに含まれないので、ここでビルドする
# （build_verifier_initramfs.sh は .ko の存在を前提にする）。
if [[ ! -f guest/bench_mod/surgeon_bench.ko ]]; then
    make -C guest/bench_mod KDIR="$KDIR"
fi
mkdir -p build
if [[ ! -f build/verifier-initramfs.cpio.gz ]]; then
    ./scripts/build_verifier_initramfs.sh
fi

echo "== [5/5] 完了 =="
echo "次: cp training-vmx/.env.example .env を編集し、"
echo "    ./training-vmx/run_pipeline.sh all"
