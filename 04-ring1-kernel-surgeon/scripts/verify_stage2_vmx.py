#!/usr/bin/env python3
# ============================================================================
# verify_stage2_vmx.py — Stage 2 (LLM-integrated) verification, Intel VMX.
#
# Stage 1 script + the .r1m model as a read-only 2 GiB NVDIMM at GPA
# 0x100000000 (unmapped in EPT, host-only), exactly like upstream
# verify_stage3.py. The HV asks the LLM first, but applies its patch only
# through the safety gate; otherwise it falls back deterministically, so
# BOTH "LLM-APPLIED" and "LLM-REJECTED ... deterministic fallback" are
# passing outcomes here -- what must hold is guest survival (heals=3,
# quotient=0) with llm_ready=1.
#
# Timeouts: generation is single-core (dispatch=NULL, BSP only). Host-test
# measurement on the build VM is recorded in PORTING.md; until a laptop
# number exists each heal gets a generous HEAL_TIMEOUT (env-overridable).
#
# Run on the verification host (laptop) with /dev/kvm available:
#   MODEL_R1M=/path/to/model.r1m python3 scripts/verify_stage2_vmx.py [run_dir]
# MODEL_R1M default: ../../files/minicpm5-1b-surgeon-sft.r1m relative to
# this tree (the goal overlay layout), falling back to models/*.r1m.
# ============================================================================
import os, select, socket, subprocess, sys, time

PROJ = os.environ.get("PROJ", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ISO = os.path.join(PROJ, "build/ring1-surgeon-vmx.iso")
OVMF_CODE = "/usr/share/OVMF/OVMF_CODE.fd"
OVMF_VARS = os.path.join(PROJ, "build/OVMF_VARS.fd")
HEAL_TIMEOUT = float(os.environ.get("HEAL_TIMEOUT", "900"))

def default_model():
    cands = [
        os.path.join(PROJ, "..", "..", "files", "minicpm5-1b-surgeon-sft.r1m"),
        os.path.join(PROJ, "models", "minicpm5-1b-surgeon-sft.r1m"),
        os.path.join(PROJ, "minicpm5-1b-surgeon-sft.r1m"),
    ]
    for c in cands:
        if os.path.exists(c):
            return os.path.abspath(c)
    return os.path.abspath(cands[0])

MODEL_R1M = os.environ.get("MODEL_R1M", default_model())
if not os.path.exists(MODEL_R1M):
    print(f"[VERIFY-VMX2] ERROR: model not found: {MODEL_R1M} (set MODEL_R1M)")
    sys.exit(1)
print(f"[VERIFY-VMX2] Model NVDIMM: {MODEL_R1M} (2 GiB @ 0x100000000, EPT-unmapped)")

if not os.path.exists(OVMF_VARS):
    import shutil
    shutil.copy("/usr/share/OVMF/OVMF_VARS.fd", OVMF_VARS)

run_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(PROJ, "build")
os.makedirs(run_dir, exist_ok=True)
ser_log = os.path.join(run_dir, "verify_vmx2_serial.log")
mon_sock = os.path.join(run_dir, "verify_vmx2_mon.sock")
if os.path.exists(mon_sock):
    os.unlink(mon_sock)

cmd = [
    "qemu-system-x86_64",
    "-machine", "q35,accel=kvm,nvdimm=on",
    "-cpu", "host",
    "-smp", "1",
    "-m", "2G",
    "-object", f"memory-backend-file,id=r1model,mem-path={MODEL_R1M},size=2G,readonly=on",
    "-device", "nvdimm,id=nv1,memdev=r1model,unarmed=on",
    "-drive", f"if=pflash,format=raw,readonly=on,file={OVMF_CODE}",
    "-drive", f"if=pflash,format=raw,file={OVMF_VARS}",
    "-cdrom", ISO,
    "-boot", "d",
    "-device", "VGA,vgamem_mb=32,xres=1280,yres=720",
    "-vnc", "127.0.0.1:19",
    "-serial", "stdio",
    "-monitor", f"unix:{mon_sock},server,nowait",
]

print("[VERIFY-VMX2] Launching QEMU nested Intel VMX + NVDIMM model...")
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
log_f = open(ser_log, "wb")
buf = bytearray()

def read_until(needle, timeout=35.0, start_pos=0):
    if isinstance(needle, str):
        needle = [needle]
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        if any(n.encode() in buf[start_pos:] for n in needle):
            return True
        r, _, _ = select.select([proc.stdout], [], [], 0.2)
        if r:
            chunk = os.read(proc.stdout.fileno(), 4096)
            if not chunk:
                break
            buf.extend(chunk)
            log_f.write(chunk)
            log_f.flush()
    return any(n.encode() in buf[start_pos:] for n in needle)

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
    ok_llm = read_until("llm_ready=1", timeout=60.0)
    print(f"[VERIFY-VMX2] LLM ready in HV: {ok_llm}")
    ok_boot = read_until("LINUX 5.15 GUEST", timeout=60.0)
    print(f"[VERIFY-VMX2] Linux booted under Ring -1 VMX: {ok_boot}")
    if not ok_boot:
        print("=== TAIL OF SERIAL LOG ===")
        print(buf[-4000:].decode(errors="replace"))
        sys.exit(1)

    time.sleep(1.0)
    screendump(os.path.join(run_dir, "01_linux_booted.ppm"))

    send_cmd("echo status > /proc/surgeon_crash")
    ok_vmcall = read_until("4f4b5f52494e4731 heals=0", timeout=5.0)
    print(f"[VERIFY-VMX2] VMCALL status query: {ok_vmcall}")

    # Each heal: LLM generation (single-core) happens between INTERCEPT
    # and SURVIVED, hence HEAL_TIMEOUT on the survival marker. The verdict
    # line must show the gate decision either way.
    checks = []
    for name, cmd_s, intercept, survived, shot in [
        ("#PF", "pf", "SURGEON-VMX] INTERCEPT #1", "SURVIVED NULL-DEREF!", "02_after_pf_heal.ppm"),
        ("#UD", "ud", "SURGEON-VMX] INTERCEPT #2", "SURVIVED UD2 TRAP!", "03_after_ud_heal.ppm"),
        ("#DE", "de", "SURGEON-VMX] INTERCEPT #3",
         "SURVIVED #DE DIV-BY-ZERO! Safe fallback quotient=0", "04_after_de_heal.ppm"),
    ]:
        mark = len(buf)
        send_cmd(f"echo {cmd_s} > /proc/surgeon_crash")
        ok_hv = read_until(intercept, timeout=10.0, start_pos=mark)
        ok_gate = read_until(["LLM-APPLIED", "LLM-REJECTED"], timeout=HEAL_TIMEOUT, start_pos=mark)
        ok_alive = read_until(survived, timeout=30.0)
        print(f"[VERIFY-VMX2] {name} intercepted={ok_hv}, gate verdict={ok_gate}, guest survived={ok_alive}")
        checks.append(ok_hv and ok_gate and ok_alive)
        time.sleep(0.5)
        screendump(os.path.join(run_dir, shot))

    send_cmd("echo status > /proc/surgeon_crash && echo ALIVE_UPTIME:$(cat /proc/uptime)")
    ok_heals3 = read_until("heals=3", timeout=5.0)
    ok_alive = read_until("ALIVE_UPTIME:", timeout=5.0)
    time.sleep(0.5)
    while select.select([proc.stdout], [], [], 0.2)[0]:
        chunk = os.read(proc.stdout.fileno(), 4096)
        if not chunk: break
        buf.extend(chunk); log_f.write(chunk)
    screendump(os.path.join(run_dir, "05_final_hud.ppm"))
    text = buf.decode(errors="replace")
    n_applied = text.count("LLM-APPLIED")
    n_rejected = text.count("LLM-REJECTED")
    print(f"[VERIFY-VMX2] Final heal count=3: {ok_heals3}, guest alive: {ok_alive}, "
          f"LLM-APPLIED x{n_applied}, LLM-REJECTED x{n_rejected}")
    print("=== KEY SERIAL EXCERPT ===")
    for line in text.splitlines():
        if any(k in line for k in ["RING -1", "[MB2]", "[VMX]", "[EPT]", "[LINUX]", "[VMCALL]", "[LLM]", "surgeon_crash", "efifb", "ALIVE_UPTIME", "FATAL", "PANIC", "Oops", "BUG:"]):
            print(line)
    if not (ok_llm and ok_boot and ok_vmcall and all(checks)
            and ok_heals3 and ok_alive and (n_applied + n_rejected) >= 3):
        sys.exit(2)
    print("[VERIFY-VMX2] ALL STAGE 2 VMX CHECKS PASSED!")
finally:
    proc.terminate()
    try: proc.wait(timeout=5)
    except Exception: proc.kill()
    log_f.close()
    if os.path.exists(mon_sock):
        os.unlink(mon_sock)
