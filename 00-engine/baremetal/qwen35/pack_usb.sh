#!/usr/bin/env bash
set -euo pipefail
# Pack a real-hardware bootable UEFI GPT USB/SSD disk image:
#   - Protective MBR + Primary/Backup GPT
#   - Partition 1 (1..101 MiB): FAT32 EFI System Partition (/EFI/BOOT/BOOTX64.EFI + /GSP.DAT)
#   - Partition 2 (104 MiB..end): ASMLGGUF superblock (4 KiB) + GGUF + optional PLE GGUF
#
# Write directly to a physical USB flash drive or SSD:
#   sudo dd if=llm-asm-usb.img of=/dev/sdX bs=4M status=progress conv=fsync

GGUF="${1:-}"
OUT_IMG="${2:-}"
EFI_BIN="${3:-build/BOOTX64_QWEN35.EFI}"
GSP_BIN="${4:-build/GSP.DAT}"
PLE_GGUF="${5:-}"

if [[ -z "$GGUF" || -z "$OUT_IMG" ]]; then
    echo "Usage: $0 <model.gguf> <out.img> [BOOTX64_QWEN35.EFI] [GSP.DAT] [ple.gguf]" >&2
    exit 1
fi
if [[ ! -f "$GGUF" ]]; then
    echo "Missing GGUF: $GGUF" >&2
    exit 1
fi
if [[ ! -f "$EFI_BIN" ]]; then
    echo "Missing EFI binary: $EFI_BIN" >&2
    exit 1
fi
if [[ ! -f "$GSP_BIN" ]]; then
    echo "Missing GSP firmware: $GSP_BIN" >&2
    exit 1
fi
if [[ -n "$PLE_GGUF" && ! -f "$PLE_GGUF" ]]; then
    echo "Missing PLE GGUF: $PLE_GGUF" >&2
    exit 1
fi

TMPDIR_USB="$(mktemp -d "${TMPDIR:-/tmp}/qwen35usb.XXXXXX")"
trap 'rm -rf "$TMPDIR_USB"' EXIT

ESP_IMG="$TMPDIR_USB/esp.img"
ESP_SIZE_MIB=100
truncate -s "${ESP_SIZE_MIB}M" "$ESP_IMG"
mkfs.fat -F 32 -n QWEN35EFI "$ESP_IMG" >/dev/null
mmd -i "$ESP_IMG" ::/EFI ::/EFI/BOOT
mcopy -i "$ESP_IMG" "$EFI_BIN" ::/EFI/BOOT/BOOTX64.EFI
mcopy -i "$ESP_IMG" "$GSP_BIN" ::/GSP.DAT

SUPER_OFF=$((104 * 1024 * 1024))
GGUF_SZ=$(stat -L -c%s "$GGUF")
GGUF_OFF=$((SUPER_OFF + 4096))
PLE_SZ=0
PLE_OFF=0
DATA_END=$((GGUF_OFF + GGUF_SZ))
if [[ -n "$PLE_GGUF" ]]; then
    PLE_SZ=$(stat -L -c%s "$PLE_GGUF")
    PLE_OFF=$(( ((DATA_END + 4095) / 4096) * 4096 ))
    DATA_END=$((PLE_OFF + PLE_SZ))
fi

# Align data end up to 1 MiB, then add 1 MiB tail for Backup GPT
DATA_END_ALIGNED=$(( ((DATA_END + 1048575) / 1048576) * 1048576 ))
TOTAL_BYTES=$((DATA_END_ALIGNED + 1048576))

rm -f "$OUT_IMG"
truncate -s "$TOTAL_BYTES" "$OUT_IMG"

# 1. Write FAT32 ESP at 1 MiB (LBA 2048)
dd if="$ESP_IMG" of="$OUT_IMG" bs=1M seek=1 conv=notrunc status=none

# 2. Write 4 KiB ASMLGGUF superblock at 104 MiB (LBA 212992)
python3 - "$OUT_IMG" "$SUPER_OFF" "$GGUF_SZ" "$GGUF_OFF" "$PLE_SZ" "$PLE_OFF" "$TOTAL_BYTES" <<'PY'
import struct, sys, uuid, zlib

out_img = sys.argv[1]
super_off = int(sys.argv[2])
gguf_sz = int(sys.argv[3])
gguf_off = int(sys.argv[4])
ple_sz = int(sys.argv[5])
ple_off = int(sys.argv[6])
total_bytes = int(sys.argv[7])

LBA = 512
total_lbas = total_bytes // LBA
last_usable = total_lbas - 34
esp_start = 2048                               # 1 MiB
esp_end = esp_start + (100 * 1024 * 1024 // LBA) - 1
p2_start = super_off // LBA                    # 104 MiB (212992)
p2_end = last_usable

def guid_le(s):
    return uuid.UUID(s).bytes_le

# Protective MBR (LBA 0)
mbr = bytearray(512)
mbr_lbas = min(total_lbas - 1, 0xFFFFFFFF)
struct.pack_into("<B3sB3sII", mbr, 446, 0x00, b"\x00\x02\x00", 0xEE, b"\xFF\xFF\xFF", 1, mbr_lbas)
struct.pack_into("<H", mbr, 510, 0xAA55)

# Partition entries (128 * 128B = 16 KiB)
entries = bytearray(128 * 128)
def put_part(idx, type_guid, start, end, name):
    part_guid = uuid.uuid4().bytes_le
    name_u16 = name.encode("utf-16le")[:72].ljust(72, b"\x00")
    struct.pack_into("<16s16sQQQ72s", entries, idx * 128,
                     guid_le(type_guid), part_guid, start, end, 0, name_u16)

put_part(0, "C12A7328-F81F-11D2-BA4B-00A0C93EC93B", esp_start, esp_end, "LLM_ASM_ESP")
put_part(1, "0FC63DAF-8483-4772-8E79-3D69D8477DE4", p2_start, p2_end, "LLM_ASM_GGUF")
entries_crc = zlib.crc32(entries) & 0xFFFFFFFF
disk_guid = uuid.uuid4().bytes_le

def make_gpt_hdr(my_lba, alt_lba, part_lba):
    hdr = bytearray(92)
    struct.pack_into("<8sIIIIQQQQ16sQIII", hdr, 0,
                     b"EFI PART", 0x00010000, 92, 0, 0,
                     my_lba, alt_lba, 34, last_usable,
                     disk_guid, part_lba, 128, 128, entries_crc)
    crc = zlib.crc32(hdr) & 0xFFFFFFFF
    struct.pack_into("<I", hdr, 16, crc)
    return bytes(hdr).ljust(512, b"\x00")

pri_hdr = make_gpt_hdr(1, total_lbas - 1, 2)
bak_hdr = make_gpt_hdr(total_lbas - 1, 1, total_lbas - 33)

sb = struct.pack("<8sQQQQ", b"ASMLGGUF", gguf_sz, gguf_off, ple_sz, ple_off).ljust(4096, b"\x00")

with open(out_img, "r+b") as f:
    f.seek(0)
    f.write(mbr)
    f.write(pri_hdr)
    f.write(entries)
    f.seek(super_off)
    f.write(sb)
    f.seek((total_lbas - 33) * LBA)
    f.write(entries)
    f.write(bak_hdr)
PY

# 3. Stream GGUF (and optional PLE GGUF) into place
dd if="$GGUF" of="$OUT_IMG" bs=4096 seek=$((GGUF_OFF / 4096)) conv=notrunc status=none
if [[ -n "$PLE_GGUF" ]]; then
    dd if="$PLE_GGUF" of="$OUT_IMG" bs=4096 seek=$((PLE_OFF / 4096)) conv=notrunc status=none
fi

echo "Built UEFI GPT USB image $OUT_IMG ($((TOTAL_BYTES / 1024 / 1024)) MiB): ESP(1..101 MiB) + GGUF=$(($GGUF_SZ / 1024 / 1024)) MiB @ $GGUF_OFF, PLE=$(($PLE_SZ / 1024 / 1024)) MiB @ $PLE_OFF"
