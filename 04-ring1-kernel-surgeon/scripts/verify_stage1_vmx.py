#!/usr/bin/env python3
# ============================================================================
# verify_stage1_vmx.py — Stage 1 verification for the Intel VMX port.
#
# Adapted from upstream scripts/verify_stage1.py:
#   - CPU: "-cpu host" (passes VT-x/EPT through; upstream used EPYC,+svm)
#   - ISO: build/ring1-surgeon-vmx.iso (surgeon-vmx.elf + VMCALL crash mod)
#   - Markers match THIS port's serial output:
#       boot    : the initramfs banner "LINUX 5.15 GUEST" (upstream's
#                 expected string does not exist in the current initramfs)
#       status  : guest prints sig=0x004f4b5f52494e4731, heals=N
#       heals   : "[RING -1 SURGEON-VMX] INTERCEPT #n" (surgeon_vmx.c)
#   - Adds the #DE check (upstream Stage 1 verify only did pf/ud):
#     the guest must report quotient=0, proving the xor eax,eax patch.
#
# Run on the verification host (laptop) with /dev/kvm available.
# ============================================================================
import os, select, socket, subprocess, sys, time

PROJ = os.environ.get("PROJ", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ISO = os.path.join(PROJ, "build/ring1-surgeon-vmx.iso")
OVMF_CODE = "/usr/share/OVMF/OVMF_CODE.fd"
OVMF_VARS = os.path.join(PROJ, "build/OVMF_VARS.fd")
if not os.path.exists(OVMF_VARS):
    import shutil
    shutil.copy("/usr/share/OVMF/OVMF_VARS.fd", OVMF_VARS)

run_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(PROJ, "build")
os.makedirs(run_dir, exist_ok=True)
ser_log = os.path.join(run_dir, "verify_vmx_serial.log")
mon_sock = os.path.join(run_dir, "verify_vmx_mon.sock")
if os.path.exists(mon_sock):
    os.unlink(mon_sock)

cmd = [
    "qemu-system-x86_64",
    "-machine", "q35,accel=kvm",
    "-cpu", "host",
    "-smp", "1",
    "-m", "2G",
    "-drive", f"if=pflash,format=raw,readonly=on,file={OVMF_CODE}",
    "-drive", f"if=pflash,format=raw,file={OVMF_VARS}",
    "-cdrom", ISO,
    "-boot", "d",
    "-device", "VGA,vgamem_mb=32,xres=1280,yres=720",
    "-vnc", "127.0.0.1:19",
    "-serial", "stdio",
    "-monitor", f"unix:{mon_sock},server,nowait",
]

print("[VERIFY-VMX] Launching QEMU nested Intel VMX...")
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
log_f = open(ser_log, "wb")
buf = bytearray()

def read_until(needle, timeout=35.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        r, _, _ = select.select([proc.stdout], [], [], 0.2)
        if r:
            chunk = os.read(proc.stdout.fileno(), 4096)
            if not chunk:
                break
            buf.extend(chunk)
            log_f.write(chunk)
            log_f.flush()
            if needle.encode() in buf:
                return True
    return False

def send_cmd(s):
    proc.stdin.write((s + "\n").encode())
    proc.stdin.flush()

def screendump(ppm_path):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(mon_sock)
    s.settimeout(2.0)
    try: s.recv(4096)
    except Exception: pass
    s.sendall(f"screendump {ppm_path}\n".encode())
    time.sleep(0.5)
    try: s.recv(4096)
    except Exception: pass
    s.close()

try:
    ok_boot = read_until("LINUX 5.15 GUEST", timeout=60.0)
    print(f"[VERIFY-VMX] Linux booted under Ring -1 VMX: {ok_boot}")
    if not ok_boot:
        print("=== TAIL OF SERIAL LOG ===")
        print(buf[-4000:].decode(errors="replace"))
        sys.exit(1)

    time.sleep(1.0)
    screendump(os.path.join(run_dir, "01_linux_booted.ppm"))

    # 1. Query Ring -1 VMCALL status (heals must start at 0)
    send_cmd("echo status > /proc/surgeon_crash")
    ok_vmcall = read_until("4f4b5f52494e4731 heals=0", timeout=5.0)
    print(f"[VERIFY-VMX] VMCALL status query: {ok_vmcall}")

    # 2. Ring 0 NULL-pointer dereference (#PF) -> NOP sled heal
    send_cmd("echo pf > /proc/surgeon_crash")
    ok_pf_hv = read_until("SURGEON-VMX] INTERCEPT #1", timeout=10.0)
    ok_pf_alive = read_until("SURVIVED NULL-DEREF!", timeout=10.0)
    print(f"[VERIFY-VMX] #PF intercepted={ok_pf_hv}, guest survived={ok_pf_alive}")
    time.sleep(0.5)
    screendump(os.path.join(run_dir, "02_after_pf_heal.ppm"))

    # 3. Ring 0 UD2 (#UD) -> NOP sled heal
    send_cmd("echo ud > /proc/surgeon_crash")
    ok_ud_hv = read_until("SURGEON-VMX] INTERCEPT #2", timeout=10.0)
    ok_ud_alive = read_until("SURVIVED UD2 TRAP!", timeout=10.0)
    print(f"[VERIFY-VMX] #UD intercepted={ok_ud_hv}, guest survived={ok_ud_alive}")
    time.sleep(0.5)
    screendump(os.path.join(run_dir, "03_after_ud_heal.ppm"))

    # 4. Ring 0 divide-by-zero (#DE) -> xor eax,eax heal, quotient must be 0
    send_cmd("echo de > /proc/surgeon_crash")
    ok_de_hv = read_until("SURGEON-VMX] INTERCEPT #3", timeout=10.0)
    ok_de_alive = read_until("SURVIVED #DE DIV-BY-ZERO! Safe fallback quotient=0", timeout=10.0)
    print(f"[VERIFY-VMX] #DE intercepted={ok_de_hv}, quotient=0 survived={ok_de_alive}")
    time.sleep(0.5)
    screendump(os.path.join(run_dir, "04_after_de_heal.ppm"))

    # 5. Guest still alive + heal count is now 3
    send_cmd("echo status > /proc/surgeon_crash && echo ALIVE_UPTIME:$(cat /proc/uptime)")
    ok_heals3 = read_until("heals=3", timeout=5.0)
    ok_alive = read_until("ALIVE_UPTIME:", timeout=5.0)
    time.sleep(0.5)
    while select.select([proc.stdout], [], [], 0.2)[0]:
        chunk = os.read(proc.stdout.fileno(), 4096)
        if not chunk: break
        buf.extend(chunk); log_f.write(chunk)
    screendump(os.path.join(run_dir, "05_final_hud.ppm"))
    print(f"[VERIFY-VMX] Final heal count=3: {ok_heals3}, guest alive: {ok_alive}")
    print("=== KEY SERIAL EXCERPT ===")
    text = buf.decode(errors="replace")
    for line in text.splitlines():
        if any(k in line for k in ["RING -1", "[MB2]", "[VMX]", "[EPT]", "[LINUX]", "[VMCALL]", "surgeon_crash", "efifb", "ALIVE_UPTIME", "FATAL", "PANIC", "Oops", "BUG:"]):
            print(line)
    if not (ok_boot and ok_vmcall and ok_pf_hv and ok_pf_alive and ok_ud_hv
            and ok_ud_alive and ok_de_hv and ok_de_alive and ok_heals3 and ok_alive):
        sys.exit(2)
    print("[VERIFY-VMX] ALL STAGE 1 VMX CHECKS PASSED!")
finally:
    proc.terminate()
    try: proc.wait(timeout=5)
    except Exception: proc.kill()
    log_f.close()
    if os.path.exists(mon_sock):
        os.unlink(mon_sock)
