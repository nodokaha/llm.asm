; ============================================================================
; hv/vmx_asm.asm — Intel VMX VMLAUNCH / VMRESUME trampoline + VM-exit entry
;
; Counterpart of hv/svm_asm.asm. SVM hands the host a memory-resident VMCB;
; VMX keeps only RIP/RSP/RFLAGS and a few fields in the VMCS, so the guest
; GPRs travel through the VmxFrame built on the host exit stack:
;
;   VmxFrame (offsets fixed, mirrored in hv/vmx.h):
;     +0x00 rbx  +0x08 rcx  +0x10 rdx  +0x18 rsi  +0x20 rdi  +0x28 rbp
;     +0x30 r8   +0x38 r9   +0x40 r10  +0x48 r11  +0x50 r12  +0x58 r13
;     +0x60 r14  +0x68 r15  +0x70 rax
;
; Control flow:
;   vmx.c sets HOST_RIP = vmx_exit_entry and HOST_RSP = top of its exit
;   stack, fills a VmxFrame with the guest's initial GPRs (RSI = boot
;   params) and calls vmx_run(). vmx_run() loads the GPRs and executes
;   VMLAUNCH. Every VM-exit lands in vmx_exit_entry with all GPRs still
;   holding guest values; the stub frames them, calls vmx_handle_exit(),
;   restores them and VMRESUMEs. If the handler returns non-zero the guest
;   is halted: vmx_run() returns to its C caller with that code.
; ============================================================================
bits 64
section .text

; Mark the stack non-executable, like the other asm units; without this
; the linker warns "missing .note.GNU-stack section" for this object.
section .note.GNU-stack noalloc noexec nowrite progbits
section .text

extern vmx_handle_exit          ; int vmx_handle_exit(VmxFrame *frame)
extern vmx_resume_failed        ; void vmx_resume_failed(void) -- never returns

section .bss
vmx_saved_rsp: resq 1           ; vmx_run() caller stack, restored on halt
section .text

global vmx_run
vmx_run:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov  [rel vmx_saved_rsp], rsp

    mov rbx, [rdi + 0x00]
    mov rcx, [rdi + 0x08]
    mov rsi, [rdi + 0x18]
    mov rbp, [rdi + 0x28]
    mov r8,  [rdi + 0x30]
    mov r9,  [rdi + 0x38]
    mov r10, [rdi + 0x40]
    mov r11, [rdi + 0x48]
    mov r12, [rdi + 0x50]
    mov r13, [rdi + 0x58]
    mov r14, [rdi + 0x60]
    mov r15, [rdi + 0x68]
    mov rax, [rdi + 0x70]
    mov rdx, [rdi + 0x10]
    mov rdi, [rdi + 0x20]
    vmlaunch
    ; VMLAUNCH fell through (VMfailInvalid / VMfailValid): report -1.
    mov rax, -1
    jmp vmx_run_return

global vmx_exit_entry
vmx_exit_entry:
    push rax
    push r15
    push r14
    push r13
    push r12
    push r11
    push r10
    push r9
    push r8
    push rbp
    push rdi
    push rsi
    push rdx
    push rcx
    push rbx
    ; RSP now points at VmxFrame.rbx and the frame is complete.
    mov rdi, rsp
    sub rsp, 8                  ; keep 16-byte alignment for the C call
    call vmx_handle_exit
    add rsp, 8
    test eax, eax
    jnz vmx_run_return_code     ; handler asked to halt the guest
    pop rbx
    pop rcx
    pop rdx
    pop rsi
    pop rdi
    pop rbp
    pop r8
    pop r9
    pop r10
    pop r11
    pop r12
    pop r13
    pop r14
    pop r15
    pop rax
    vmresume
    ; VMRESUME fell through: the VMCS state is broken beyond local repair.
    call vmx_resume_failed      ; prints the VM-instruction error, halts
    jmp $

vmx_run_return_code:
    mov eax, eax                ; zero-extend the handler's halt code
vmx_run_return:
    mov rsp, [rel vmx_saved_rsp]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
