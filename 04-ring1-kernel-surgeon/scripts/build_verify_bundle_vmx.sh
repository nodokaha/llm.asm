#!/usr/bin/env bash
# ============================================================================
# build_verify_bundle_vmx.sh — Stage 1 VMX 検証用 ISO の構築
#
#   surgeon-vmx.elf (Makefile.vmx)
# + guest/vmlinuz (対象カーネル)
# + initramfs (busybox + surgeon_crash_vmx.ko)
# -> build/ring1-surgeon-vmx.iso (scripts/mkiso.sh 流用)
#
# 前提:
#   - guest/vmlinuz に対象カーネルの bzImage を置いてあること
#   - KDIR がそのカーネルのビルドツリーを指すこと
#     (既定: /lib/modules/5.15.0-185-generic/build、上流と同じ)
#   - grub-mkstandalone / xorriso / busybox があること
#
# 実行は検証ホスト (laptop) 上で行う。QEMU の起動は
# scripts/verify_stage1_vmx.py が担当する (このスクリプトは作るだけ)。
# ============================================================================
set -euo pipefail

PROJ="${PROJ:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$PROJ"
export KDIR="${KDIR:-/lib/modules/5.15.0-185-generic/build}"

[[ -f guest/vmlinuz ]] || { echo "ERROR: guest/vmlinuz が無い" >&2; exit 1; }
[[ -d "$KDIR" ]] || { echo "ERROR: KDIR=$KDIR が無い (対象カーネルの headers が必要)" >&2; exit 1; }

echo "== [1/4] hypervisor (VMX) =="
make -f Makefile.vmx hv-vmx

echo "== [2/4] crash module (VMCALL) =="
make -C guest/crash_mod -f Makefile.vmx

echo "== [3/4] initramfs =="
bash scripts/build_initramfs.sh guest/crash_mod/surgeon_crash_vmx.ko build/initramfs.cpio.gz

echo "== [4/4] ISO =="
bash scripts/mkiso.sh build/surgeon-vmx.elf guest/vmlinuz \
    build/initramfs.cpio.gz build/ring1-surgeon-vmx.iso

ls -lh build/ring1-surgeon-vmx.iso
echo "次: python3 scripts/verify_stage1_vmx.py"
