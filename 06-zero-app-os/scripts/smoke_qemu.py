#!/usr/bin/env python3
"""Boot Zero-App OS without a model and exercise its serial console."""

import argparse
import os
import select
import subprocess
import time

PROMPT = b"zero-app> "


def read_until(stream, pending, marker):
    deadline = time.monotonic() + 20
    while marker not in pending:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([stream], [], [], remaining)[0]:
            raise RuntimeError(f"timed out waiting for {marker!r}: {bytes(pending[-2000:])!r}")
        chunk = os.read(stream.fileno(), 4096)
        if not chunk:
            raise RuntimeError(f"QEMU closed before {marker!r}: {bytes(pending[-2000:])!r}")
        pending.extend(chunk)
    end = pending.index(marker)
    output = bytes(pending[:end])
    del pending[:end + len(marker)]
    return output


def check_byte_mov(vm, pending):
    vm.stdin.write(b"eval160 2 0 0000\n")
    read_until(vm.stdout, pending, b"EVAL_READY\n")
    # This is the app's own data page, used by the bundled arcade apps.
    vm.stdin.write(b"""mov r9,0x10100000
mov dword [r9],0x11223344
mov byte [r9+1],0xaa
cmp dword [r9],0x1122aa44
jne mismatch
mov ecx,0x5a5a5a5a
mov cl,0x67
cmp ecx,0x5a5a5a67
jne mismatch
mov [r9+2],cl
cmp dword [r9],0x1167aa44
jne mismatch
mov al,byte [r9+1]
mov edx,0x12345678
mov dl,al
cmp edx,0x123456aa
jne mismatch
mov bl,[r9+2]
mov byte [r9+3],bl
cmp dword [r9],0x6767aa44
jne mismatch
xor eax,eax
ret
mismatch:
mov eax,1
ret
END
""")
    output = read_until(vm.stdout, pending, PROMPT)
    fields = next((line.split() for line in output.splitlines()
                   if line.startswith(b"EVAL_OK ")), ())
    if b"frames=2" not in fields or b"exit=0" not in fields:
        raise RuntimeError(f"byte MOV changed neighboring bytes or register bits: {output!r}")
    print("PASS eval160: byte MOV preserves neighboring data", flush=True)

    for instruction in (b"mov eax,byte [r9]", b"mov dword [r9],cl"):
        vm.stdin.write(b"eval160 1 0 00\n")
        read_until(vm.stdout, pending, b"EVAL_READY\n")
        vm.stdin.write(instruction + b"\nret\nEND\n")
        output = read_until(vm.stdout, pending, PROMPT)
        if not any(line.startswith(b"EVAL_ERR asm ") for line in output.splitlines()):
            raise RuntimeError(f"expected a width error for {instruction!r}: {output!r}")
    print("PASS eval160: byte MOV rejects mismatched operand widths", flush=True)


def smoke(kernel):
    cmd = [
        "qemu-system-x86_64", "-machine", "pc", "-accel", "tcg", "-cpu", "max",
        "-m", "256M", "-smp", "1", "-vga", "std", "-display", "none",
        "-monitor", "none", "-serial", "stdio", "-nic", "none", "-no-reboot",
        "-kernel", kernel,
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0) as vm:
        pending = bytearray()
        try:
            boot = read_until(vm.stdout, pending, PROMPT)
            if b"ZERO-APP EPHEMERAL OS" not in boot or b"running in lightweight sandbox mode" not in boot:
                raise RuntimeError(f"expected a model-free Zero-App OS boot: {boot!r}")
            print("PASS model-free boot to zero-app>", flush=True)

            check_byte_mov(vm, pending)

            for command, expected in (
                (b"help", b"Commands:"),
                (b"run160 snake2", b"Unknown command. Type 'help'."),
                (b"run160 snake 2", b"[run160] OK frames=2"),
            ):
                vm.stdin.write(command + b"\n")
                output = read_until(vm.stdout, pending, PROMPT)
                if expected not in output.splitlines():
                    raise RuntimeError(f"{command!r}: expected {expected!r}, got {output!r}")
                print(f"PASS {command.decode()}: {expected.decode()}", flush=True)

            # LEA computes the addresses without dereferencing them. Returning 1
            # ends eval160 early and reports an arithmetic mismatch.
            vm.stdin.write(b"eval160 2 0 0000\n")
            read_until(vm.stdout, pending, b"EVAL_READY\n")
            vm.stdin.write(b"""mov ecx, 7
lea eax, [ecx*4 + 9]
cmp eax, 37
jne mismatch
mov r12d, 11
lea r9, [r12*8 - 3]
cmp r9, 85
jne mismatch
lea eax, [37]
cmp eax, 37
jne mismatch
mov edx, 3
lea eax, [rdx+rcx*2]
cmp eax, 17
jne mismatch
xor eax, eax
ret
mismatch:
mov eax, 1
ret
END
""")
            output = read_until(vm.stdout, pending, PROMPT)
            fields = next((line.split() for line in output.splitlines()
                           if line.startswith(b"EVAL_OK ")), ())
            if b"frames=2" not in fields or b"exit=0" not in fields:
                raise RuntimeError(f"scaled index LEA produced the wrong value: {output!r}")
            print("PASS eval160: LEA computes scaled indices with and without a base", flush=True)

            vm.stdin.write(b"halt\n")
            read_until(vm.stdout, pending, b"[boot] ACPI poweroff...\n")
            status = vm.wait(timeout=5)
            if status:
                raise RuntimeError(f"QEMU exited with status {status} after halt")
            print("PASS halt: QEMU exited with status 0")
        finally:
            if vm.poll() is None:
                vm.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", default="build/zero-app-os.elf")
    args = parser.parse_args()
    try:
        smoke(args.kernel)
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"QEMU smoke test failed: {exc}\n")


if __name__ == "__main__":
    main()
