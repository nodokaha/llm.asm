; ============================================================================
; drivers/usb_xhci/xhci_kbd.inc - Flat-Binary Polled xHCI USB Boot Keyboard
;
; Pure x86-64 NASM, 100% PIC-safe, zero section directives (usable inside flat
; BOOTX64.EFI / BOOTX64_QWEN35.EFI). Drives Intel Lynx Point / C220 (8086:8c31),
; standard PCIe xHCI controllers, and QEMU qemu-xhci after ExitBootServices.
;
; Expects from loader.asm / discovery.inc / state.inc:
;   xhci_count, xhci_ecam[2], xhci_bar0[2] (BAR0 already mapped UC by build_tables)
;   xhci_dma_pa (256 KiB zeroed/allocated physical DMA block < 4 GiB, 4 KiB aligned)
;
; Public API:
;   xhci_kbd_init() -> initializes first xHCI with a HID boot keyboard
;   xhci_kbd_poll() -> returns next ASCII / virtual keycode in al (0 if none)
; ============================================================================

; DMA block layout relative to [xhci_dma_pa] (total 256 KiB = 0x40000)
%define XK_DCBAA        0x00000         ; 4 KiB: Device Context Base Address Array
%define XK_ERST         0x01000         ; 4 KiB: ERST (+0) & Scratchpad Ptr Array (+0x800)
%define XK_CMD          0x02000         ; 4 KiB: Command Ring (256 * 16B TRBs)
%define XK_EVT          0x03000         ; 4 KiB: Event Ring (256 * 16B TRBs)
%define XK_INCTX        0x04000         ; 4 KiB: Input Context
%define XK_DEVCTX       0x05000         ; 4 KiB: Output Device Context (slot)
%define XK_EP0R         0x06000         ; 4 KiB: EP0 Transfer Ring
%define XK_INTR         0x07000         ; 4 KiB: Interrupt IN Transfer Ring
%define XK_BUF          0x08000         ; 4 KiB: Descriptor / HID Report DMA buffer (+0 desc, +0x800 rpt)
%define XK_RPT_OFF      0x08800         ; 8-byte HID Boot Keyboard Report buffer
%define XK_SPAD         0x10000         ; 128 KiB: 32 * 4 KiB Scratchpad pages
%define XK_ST           0x30000         ; 4 KiB: Controller runtime state

; State offsets relative to DMA base + XK_ST
%define XS_MMIO         0x00            ; qword MMIO base
%define XS_OP           0x08            ; qword Operational regs base
%define XS_RT           0x10            ; qword Runtime regs base
%define XS_DB           0x18            ; qword Doorbell array base
%define XS_CSZ          0x20            ; dword Context size (32 or 64)
%define XS_MAXPORTS     0x24            ; dword MaxPorts
%define XS_MAXSLOTS     0x28            ; dword MaxSlots
%define XS_SLOT         0x2C            ; dword Active keyboard slot ID
%define XS_CMD_IDX      0x30            ; dword Command ring enqueue index
%define XS_CMD_CYC      0x34            ; dword Command ring cycle bit (0/1)
%define XS_EVT_IDX      0x38            ; dword Event ring dequeue index
%define XS_EVT_CYC      0x3C            ; dword Event ring cycle bit (0/1)
%define XS_EP0_IDX      0x40            ; dword EP0 ring enqueue index
%define XS_EP0_CYC      0x44            ; dword EP0 ring cycle bit
%define XS_INT_IDX      0x48            ; dword INT-IN ring enqueue index
%define XS_INT_CYC      0x4C            ; dword INT-IN ring cycle bit
%define XS_INT_DCI      0x50            ; dword INT-IN DCI (2..31)
%define XS_INT_MPS      0x54            ; dword INT-IN Max Packet Size
%define XS_INT_LEN      0x58            ; dword HID report read length (8)
%define XS_EV_LO        0x60            ; qword Last captured Event TRB param
%define XS_EV_STS       0x68            ; dword Last Event TRB status
%define XS_EV_CTL       0x6C            ; dword Last Event TRB control

%define XK_PORTSC_KEEP  ((1<<0)|(1<<9)|(0xF<<10)|(7<<25))
%define XK_PORTSC_CLR   (0x7F<<17)

; Local microsecond / millisecond delay via port 0x80 (~1 us/read on real HW)
xk_udelay:
    ; ecx = us
    push rcx
    test ecx,ecx
    jz .done
.lp:
    in al,0x80
    dec ecx
    jnz .lp
.done:
    pop rcx
    ret

xk_mdelay:
    ; ecx = ms
    push rdx
    push rcx
    mov edx,ecx
    test edx,edx
    jz .done
.lp:
    mov ecx,1000
    call xk_udelay
    dec edx
    jnz .lp
.done:
    pop rcx
    pop rdx
    ret

; xk_mmio_wait(rdi=addr, esi=mask, edx=val, ecx=timeout_ms) -> eax 0=ok, 1=timeout
xk_mmio_wait:
    push r8
    imul r8d,ecx,10                     ; 100 us steps
.lp:
    mov eax,[rdi]
    and eax,esi
    cmp eax,edx
    je .ok
    push rcx
    mov ecx,100
    call xk_udelay
    pop rcx
    dec r8d
    jnz .lp
    mov eax,1
    pop r8
    ret
.ok:
    xor eax,eax
    pop r8
    ret

; xk_ring_enq(rdi=ring_base, rsi=&idx_cyc, r8=param, r9d=status, r10d=ctrl_no_cyc)
xk_ring_enq:
    push rbx
    push rcx
    mov ebx,[rsi]                       ; idx (0..254)
    mov ecx,[rsi+4]                     ; cyc (0/1)
    mov eax,ebx
    shl eax,4
    mov [rdi+rax],r8
    mov [rdi+rax+8],r9d
    mov edx,r10d
    or edx,ecx
    sfence
    mov [rdi+rax+12],edx
    inc ebx
    cmp ebx,255
    jb .store
    ; Toggle Link TRB at slot 255
    mov [rdi+255*16],rdi
    mov dword [rdi+255*16+8],0
    mov edx,(6<<10)|(1<<1)              ; TRB_LINK | Toggle Cycle
    or edx,ecx
    sfence
    mov [rdi+255*16+12],edx
    xor ebx,ebx
    xor ecx,1
.store:
    mov [rsi],ebx
    mov [rsi+4],ecx
    pop rcx
    pop rbx
    ret

; xk_evt_pop(r14=st_base, r15=dma_base) -> eax=1 got event (stored in XS_EV_*), 0=empty
xk_evt_pop:
    push rbx
    push rcx
    push rdx
    mov ebx,[r14+XS_EVT_IDX]
    mov ecx,[r14+XS_EVT_CYC]
    mov eax,ebx
    shl eax,4
    lea rdx,[r15+XK_EVT+rax]
    lfence
    mov eax,[rdx+12]
    and eax,1
    cmp eax,ecx
    jne .empty
    mov rax,[rdx]
    mov [r14+XS_EV_LO],rax
    mov eax,[rdx+8]
    mov [r14+XS_EV_STS],eax
    mov eax,[rdx+12]
    mov [r14+XS_EV_CTL],eax
    inc ebx
    cmp ebx,256
    jb .upd
    xor ebx,ebx
    xor ecx,1
.upd:
    mov [r14+XS_EVT_IDX],ebx
    mov [r14+XS_EVT_CYC],ecx
    ; Advance Interrupter 0 ERDP (RT + 0x38) | EHB (bit 3)
    mov eax,ebx
    shl eax,4
    lea rax,[r15+XK_EVT+rax]
    or rax,8
    mov rdx,[r14+XS_RT]
    mov [rdx+0x38],rax
    ; Clear EINT in USBSTS and IP in IMAN
    mov rdx,[r14+XS_OP]
    mov dword [rdx+4],8
    mov rdx,[r14+XS_RT]
    mov eax,[rdx+0x20]
    or eax,1
    mov [rdx+0x20],eax
    mov eax,1
    pop rdx
    pop rcx
    pop rbx
    ret
.empty:
    xor eax,eax
    pop rdx
    pop rcx
    pop rbx
    ret

; xk_wait_evt(r14=st, r15=dma, edi=want_trb_type, ecx=timeout_ms) -> eax=cc (0=ok, 0xff=timeout)
xk_wait_evt:
    push rbx
    push r8
    mov ebx,edi
    imul r8d,ecx,10                     ; 100 us steps
.lp:
    call xk_evt_pop
    test eax,eax
    jz .nap
    mov eax,[r14+XS_EV_CTL]
    shr eax,10
    and eax,0x3f
    cmp eax,ebx
    jne .lp
    mov eax,[r14+XS_EV_STS]
    shr eax,24
    cmp eax,1                           ; CC_SUCCESS
    je .ok
    cmp eax,13                          ; CC_SHORT_PKT
    je .ok
    pop r8
    pop rbx
    ret
.ok:
    xor eax,eax
    pop r8
    pop rbx
    ret
.nap:
    push rcx
    mov ecx,100
    call xk_udelay
    pop rcx
    dec r8d
    jnz .lp
    mov eax,0xff
    pop r8
    pop rbx
    ret

; xk_cmd(r14=st, r15=dma, r8=param, r9d=sts, r10d=ctrl) -> eax=cc (0=ok)
xk_cmd:
    lea rdi,[r15+XK_CMD]
    lea rsi,[r14+XS_CMD_IDX]
    call xk_ring_enq
    mov rax,[r14+XS_DB]
    mov dword [rax],0                   ; Host Controller Command Doorbell
    mov edi,33                          ; TRB_CMD_COMP
    mov ecx,1000
    jmp xk_wait_evt

; xk_ctrl_xfer(r14=st, r15=dma, r8=setup_qword, r9d=data_len, r10d=dir_in(1/0)) -> eax=cc
xk_ctrl_xfer:
    push rbx
    push r12
    push r13
    mov rbx,r8                          ; setup 8B
    mov r12d,r9d                        ; data_len
    mov r13d,r10d                       ; dir_in
    ; 1. Setup Stage TRB (type=2, IDT=1<<6)
    lea rdi,[r15+XK_EP0R]
    lea rsi,[r14+XS_EP0_IDX]
    mov r8,rbx
    mov r9d,8                           ; TRB transfer length = 8
    mov r10d,(2<<10)|(1<<6)             ; TRB_SETUP | IDT
    test r12d,r12d
    jz .no_trt
    mov eax,2                           ; TRT = OUT data stage
    test r13d,r13d
    jz .set_trt
    mov eax,3                           ; TRT = IN data stage
.set_trt:
    shl eax,16
    or r10d,eax
.no_trt:
    call xk_ring_enq
    ; 2. Optional Data Stage TRB (type=3)
    test r12d,r12d
    jz .status
    lea rdi,[r15+XK_EP0R]
    lea rsi,[r14+XS_EP0_IDX]
    lea r8,[r15+XK_BUF]
    mov r9d,r12d
    mov r10d,(3<<10)                    ; TRB_DATA
    test r13d,r13d
    jz .enq_data
    or r10d,(1<<16)                     ; DIR = IN
.enq_data:
    call xk_ring_enq
.status:
    ; 3. Status Stage TRB (type=4, IOC=1<<5; DIR opposite of data, or IN if no data)
    lea rdi,[r15+XK_EP0R]
    lea rsi,[r14+XS_EP0_IDX]
    xor r8d,r8d
    xor r9d,r9d
    mov r10d,(4<<10)|(1<<5)             ; TRB_STATUS | IOC
    test r12d,r12d
    jz .st_in
    test r13d,r13d
    jnz .enq_st                         ; IN data -> OUT status (DIR=0)
.st_in:
    or r10d,(1<<16)                     ; DIR = IN
.enq_st:
    call xk_ring_enq
    ; Ring slot doorbell for DCI 1 (EP0)
    mov eax,[r14+XS_SLOT]
    mov rdx,[r14+XS_DB]
    mov dword [rdx+rax*4],1
    mov edi,32                          ; TRB_XFER_EVT
    mov ecx,1000
    call xk_wait_evt
    pop r13
    pop r12
    pop rbx
    ret

; xk_arm_int(r14=st, r15=dma) - enqueue 1 Normal TRB on INT-IN ring + ring doorbell
xk_arm_int:
    lea rdi,[r15+XK_INTR]
    lea rsi,[r14+XS_INT_IDX]
    lea r8,[r15+XK_RPT_OFF]
    mov r9d,[r14+XS_INT_LEN]
    mov r10d,(1<<10)|(1<<5)|(1<<2)      ; TRB_NORMAL | IOC | ISP
    call xk_ring_enq
    mov eax,[r14+XS_SLOT]
    mov edx,[r14+XS_INT_DCI]
    mov rcx,[r14+XS_DB]
    mov [rcx+rax*4],edx
    ret

; ----------------------------------------------------------------------------
; xhci_kbd_init() - Probe detected xHCI controllers for a USB Boot Keyboard
; ----------------------------------------------------------------------------
xhci_kbd_init:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov byte [xhci_active],0
    mov dword [xhci_kbuf_head],0
    mov dword [xhci_kbuf_tail],0
    mov qword [xhci_prev_rep],0
    mov byte [xhci_mods],0

    mov r15,[xhci_dma_pa]
    test r15,r15
    jz .done
    cmp dword [xhci_count],0
    je .done

    xor ebp,ebp                         ; controller index
.next_ctrl:
    cmp ebp,[xhci_count]
    jae .done
    lea rax,[xhci_ecam]
    mov r12,[rax+rbp*8]
    lea rax,[xhci_bar0]
    mov r13,[rax+rbp*8]
    test r12,r12
    jz .ctrl_skip
    test r13,r13
    jz .ctrl_skip

    ; Zero entire 256 KiB DMA block
    mov rdi,r15
    xor eax,eax
    mov ecx,0x40000/8
    rep stosq
    lea r14,[r15+XK_ST]
    mov [r14+XS_MMIO],r13

    ; Intel Lynx Point / Panther Point / C220 (8086:8c31 etc.) USB2/USB3 port routing
    cmp word [r12],0x8086
    jne .no_intel_route
    mov ax,[r12+2]
    cmp ax,0x1e31
    je .intel_rt
    cmp ax,0x8c31
    je .intel_rt
    cmp ax,0x8cb1
    je .intel_rt
    cmp ax,0x9c31
    je .intel_rt
    cmp ax,0x9cb1
    jne .no_intel_route
.intel_rt:
    mov eax,[r12+0xdc]                  ; USB3PRM
    mov [r12+0xd8],eax                  ; USB3_PSSEN
    mov eax,[r12+0xd4]                  ; XUSB2PRM
    mov [r12+0xd0],eax                  ; XUSB2PR: route USB2 ports to xHCI
.no_intel_route:

    ; Enable PCI Memory Space + Bus Master (0x0006)
    mov ax,[r12+4]
    or ax,6
    mov [r12+4],ax

    ; Parse Capability registers
    movzx eax,byte [r13]                ; CAPLENGTH
    lea rax,[r13+rax]
    mov [r14+XS_OP],rax
    mov eax,[r13+4]                     ; HCSPARAMS1
    mov ecx,eax
    and ecx,0xff
    mov [r14+XS_MAXSLOTS],ecx
    shr eax,24
    mov [r14+XS_MAXPORTS],eax
    mov eax,[r13+0x10]                  ; HCCPARAMS1
    mov ebx,eax
    mov ecx,32
    test eax,4
    jz .csz32
    mov ecx,64
.csz32:
    mov [r14+XS_CSZ],ecx
    mov eax,[r13+0x14]                  ; DBOFF
    and eax,~3
    lea rax,[r13+rax]
    mov [r14+XS_DB],rax
    mov eax,[r13+0x18]                  ; RTSOFF
    and eax,~0x1f
    lea rax,[r13+rax]
    mov [r14+XS_RT],rax

    ; BIOS -> OS ownership handoff (USBLEGSUP extended cap ID=1)
    mov eax,ebx
    shr eax,16
    jz .no_handoff
    lea rdx,[r13+rax*4]
.ext_lp:
    mov eax,[rdx]
    cmp al,1
    jne .ext_next
    or dword [rdx],(1<<24)              ; HC OS Owned Semaphore
    mov rdi,rdx
    mov esi,(1<<16)                     ; HC BIOS Owned Semaphore
    xor edx,edx
    mov ecx,1000
    call xk_mmio_wait
    mov rdx,rdi
    and dword [rdx],~(1<<16)
    mov eax,[rdx+4]                     ; USBLEGCTLSTS: disable SMIs
    and eax,0x000e0000
    or eax,0xe0000000
    mov [rdx+4],eax
    jmp .no_handoff
.ext_next:
    movzx eax,ah
    test eax,eax
    jz .no_handoff
    lea rdx,[rdx+rax*4]
    jmp .ext_lp
.no_handoff:

    ; Halt and reset xHCI controller
    mov rbx,[r14+XS_OP]
    and dword [rbx],~1                  ; Run/Stop = 0
    lea rdi,[rbx+4]
    mov esi,1                           ; HCHalted
    mov edx,1
    mov ecx,200
    call xk_mmio_wait
    test eax,eax
    jnz .ctrl_skip
    or dword [rbx],2                    ; HCRST = 1
    mov rdi,rbx
    mov esi,2
    xor edx,edx
    mov ecx,500
    call xk_mmio_wait
    test eax,eax
    jnz .ctrl_skip
    lea rdi,[rbx+4]
    mov esi,(1<<11)                     ; CNR = 0
    xor edx,edx
    mov ecx,500
    call xk_mmio_wait
    test eax,eax
    jnz .ctrl_skip

    ; Configure MaxSlotsEn (cap at 32)
    mov eax,[r14+XS_MAXSLOTS]
    cmp eax,32
    jbe .ms_ok
    mov eax,32
.ms_ok:
    mov [rbx+0x38],eax                  ; CONFIG

    ; Scratchpad buffers from HCSPARAMS2 (up to 32 pages)
    mov eax,[r13+8]
    mov ecx,eax
    shr ecx,21
    and ecx,0x1f
    shl ecx,5
    shr eax,27
    or ecx,eax
    cmp ecx,32
    ja .ctrl_skip
    test ecx,ecx
    jz .no_spad
    lea rdi,[r15+XK_ERST+0x800]
    mov [r15+XK_DCBAA],rdi              ; DCBAA[0] = scratchpad pointer array
    lea rax,[r15+XK_SPAD]
.sp_lp:
    mov [rdi],rax
    add rdi,8
    add rax,4096
    dec ecx
    jnz .sp_lp
.no_spad:

    ; Program DCBAAP & CRCR
    lea rax,[r15+XK_DCBAA]
    mov [rbx+0x30],rax
    lea rax,[r15+XK_CMD]
    or rax,1                            ; RCS = 1
    mov [rbx+0x18],rax
    mov dword [r14+XS_CMD_IDX],0
    mov dword [r14+XS_CMD_CYC],1

    ; Program Event Ring (ERST + Interrupter 0)
    lea rax,[r15+XK_EVT]
    mov [r15+XK_ERST],rax
    mov dword [r15+XK_ERST+8],256
    mov dword [r15+XK_ERST+12],0
    mov dword [r14+XS_EVT_IDX],0
    mov dword [r14+XS_EVT_CYC],1
    mov rdx,[r14+XS_RT]
    mov dword [rdx+0x28],1              ; ERSTSZ = 1
    mov [rdx+0x38],rax                  ; ERDP = XK_EVT
    lea rax,[r15+XK_ERST]
    mov [rdx+0x30],rax                  ; ERSTBA
    mov dword [rdx+0x24],0              ; IMOD = 0
    mov dword [rdx+0x20],3              ; IMAN = IE | IP

    ; Start controller (Run/Stop = 1)
    or dword [rbx],1
    lea rdi,[rbx+4]
    mov esi,1
    xor edx,edx
    mov ecx,200
    call xk_mmio_wait
    test eax,eax
    jnz .ctrl_skip
    mov ecx,50                          ; let ports settle after routing/reset
    call xk_mdelay

    ; Scan all root-hub ports for a HID Boot Keyboard
    mov r12d,1                          ; 1-based port index
.port_lp:
    cmp r12d,[r14+XS_MAXPORTS]
    ja .ctrl_halt
    mov eax,r12d
    dec eax
    shl eax,4
    mov rbx,[r14+XS_OP]
    lea rbx,[rbx+0x400+rax]             ; PORTSC(port)
    mov eax,[rbx]
    test eax,1                          ; CCS = Current Connect Status
    jz .port_next
    ; If not yet enabled (USB2 needs Port Reset; USB3 auto-enables)
    test eax,2                          ; PED
    jnz .port_ready
    and eax,XK_PORTSC_KEEP
    or eax,(1<<4)                       ; PR = Port Reset
    mov [rbx],eax
    mov rdi,rbx
    mov esi,(1<<4)
    xor edx,edx
    mov ecx,300
    call xk_mmio_wait
    test eax,eax
    jnz .port_next
    mov ecx,20
    call xk_mdelay
    mov eax,[rbx]
    test eax,2                          ; PED?
    jz .port_next
.port_ready:
    ; Clear RW1C change bits
    mov ecx,eax
    and ecx,XK_PORTSC_KEEP
    or ecx,XK_PORTSC_CLR
    mov [rbx],ecx
    mov ecx,eax
    shr ecx,10
    and ecx,0x0f                        ; Port Speed (1=FS, 2=LS, 3=HS, 4=SS)
    test ecx,ecx
    jz .port_next
    push rcx                            ; save speed on stack

    ; Enable Slot command (TRB type 9)
    xor r8d,r8d
    xor r9d,r9d
    mov r10d,(9<<10)
    call xk_cmd
    test eax,eax
    jnz .port_pop_next
    mov eax,[r14+XS_EV_CTL]
    shr eax,24
    test eax,eax
    jz .port_pop_next
    mov [r14+XS_SLOT],eax

    ; Zero Input Context, Output Device Context, EP0 ring
    lea rdi,[r15+XK_INCTX]
    xor eax,eax
    mov ecx,(3*4096)/8
    rep stosq
    mov dword [r14+XS_EP0_IDX],0
    mov dword [r14+XS_EP0_CYC],1
    ; Set DCBAA[slot] = XK_DEVCTX
    mov eax,[r14+XS_SLOT]
    lea rdx,[r15+XK_DEVCTX]
    mov [r15+XK_DCBAA+rax*8],rdx

    ; Build Input Context: Add flags A0|A1 = 3
    mov dword [r15+XK_INCTX+4],3
    mov ecx,[r14+XS_CSZ]                ; 32 or 64
    ; Slot Context at XK_INCTX + csz
    lea rdi,[r15+XK_INCTX+rcx]
    pop rax                             ; speed (1..4)
    push rax
    shl eax,20
    or eax,(1<<27)                      ; Context Entries = 1
    mov [rdi+0],eax
    mov eax,r12d
    shl eax,16                          ; Root Hub Port Number
    mov [rdi+4],eax
    ; EP0 Context at XK_INCTX + 2*csz
    add rdi,rcx
    pop rax                             ; speed (1=FS, 2=LS, 3=HS, 4=SS)
    push rax                            ; keep speed for FS MPS probe after Address Device
    mov edx,64                          ; default MPS (HS)
    cmp eax,1                           ; Full Speed -> start with MPS=8 per xHCI 4.3.2
    je .mps_8
    cmp eax,2                           ; Low Speed -> MPS=8
    jne .not_ls
.mps_8:
    mov edx,8
.not_ls:
    cmp eax,4                           ; SuperSpeed -> MPS=512
    jne .not_ss
    mov edx,512
.not_ss:
    shl edx,16
    or edx,(3<<1)|(4<<3)                ; CErr=3, EPType=Control(4)
    mov [rdi+4],edx
    lea rax,[r15+XK_EP0R]
    or rax,1                            ; DCS=1
    mov [rdi+8],rax
    mov dword [rdi+16],8                ; Avg TRB Length = 8

    ; Address Device command (TRB type 11)
    lea r8,[r15+XK_INCTX]
    xor r9d,r9d
    mov r10d,[r14+XS_SLOT]
    shl r10d,24
    or r10d,(11<<10)
    call xk_cmd
    pop rbx                             ; speed
    test eax,eax
    jnz .disable_slot
    mov ecx,10
    call xk_mdelay

    ; For Full-Speed devices, read 8-byte Device Descriptor to learn real bMaxPacketSize0
    ; and run Evaluate Context if bMaxPacketSize0 != 8 (e.g. 16, 32, 64).
    cmp ebx,1
    jne .get_cfg_hdr
    mov qword [r15+XK_BUF],0
    mov r8,0x0008000001000680           ; GET_DESCRIPTOR(DEVICE, 8)
    mov r9d,8
    mov r10d,1
    call xk_ctrl_xfer
    test eax,eax
    jnz .disable_slot
    movzx eax,byte [r15+XK_BUF+7]       ; bMaxPacketSize0
    cmp eax,8
    je .get_cfg_hdr
    cmp eax,16
    je .upd_ep0_mps
    cmp eax,32
    je .upd_ep0_mps
    cmp eax,64
    jne .get_cfg_hdr
.upd_ep0_mps:
    ; Evaluate Context (TRB type 13) with Add Flag A1 (bit 1) to update EP0 MPS
    mov edx,eax
    lea rdi,[r15+XK_INCTX]
    xor eax,eax
    mov ecx,4096/8
    rep stosq
    mov dword [r15+XK_INCTX+4],2        ; A1 = EP0 only
    mov ecx,[r14+XS_CSZ]
    lea rdi,[r15+XK_INCTX+rcx*2]        ; EP0 Context
    shl edx,16
    or edx,(3<<1)|(4<<3)                ; CErr=3, EPType=Control(4)
    mov [rdi+4],edx
    lea r8,[r15+XK_INCTX]
    xor r9d,r9d
    mov r10d,[r14+XS_SLOT]
    shl r10d,24
    or r10d,(13<<10)                    ; TRB_EVAL_CTX
    call xk_cmd
    test eax,eax
    jnz .disable_slot

.get_cfg_hdr:
    ; GET_DESCRIPTOR(CONFIG, 9 bytes first to get wTotalLength)
    mov rdi,r15
    add rdi,XK_BUF
    xor eax,eax
    mov ecx,512/8
    rep stosq
    mov r8,0x0009000002000680           ; bmReq=80, bReq=06, wVal=0200, wIdx=0, wLen=9
    mov r9d,9
    mov r10d,1
    call xk_ctrl_xfer
    test eax,eax
    jnz .disable_slot
    movzx r9d,word [r15+XK_BUF+2]       ; wTotalLength
    cmp r9d,9
    jb .disable_slot
    cmp r9d,512
    jbe .len_ok
    mov r9d,512
.len_ok:
    push r9                             ; preserve wTotalLength across xk_ctrl_xfer
    mov r8,0x0000000002000680
    mov rax,r9
    shl rax,48
    or r8,rax
    mov r10d,1
    call xk_ctrl_xfer
    pop r9
    test eax,eax
    jnz .disable_slot

    ; Parse Config Descriptor for HID Boot Keyboard (class=3, sub=1, proto=1)
    lea rsi,[r15+XK_BUF]
    lea rdi,[rsi+r9]
    xor ebx,ebx                         ; state: bl=in_kbd_iface, bh=bConfigVal
    xor edx,edx                         ; dl=iface_num, dh=ep_addr
    xor ecx,ecx                         ; cx=mps, high word=interval
.desc_lp:
    lea rax,[rsi+2]
    cmp rax,rdi
    ja .desc_done
    movzx eax,byte [rsi]
    cmp eax,2
    jb .desc_done
    lea r8,[rsi+rax]
    cmp r8,rdi
    ja .desc_done
    movzx r8d,byte [rsi+1]
    cmp r8d,2                           ; Configuration
    jne .d_if
    cmp eax,9
    jb .d_next
    mov bh,[rsi+5]                      ; bConfigurationValue
    jmp .d_next
.d_if:
    cmp r8d,4                           ; Interface
    jne .d_ep
    xor bl,bl
    cmp eax,9
    jb .d_next
    cmp byte [rsi+5],3                  ; HID
    jne .d_next
    cmp byte [rsi+6],1                  ; Boot subclass
    jne .d_next
    cmp byte [rsi+7],1                  ; Keyboard protocol
    jne .d_next
    mov bl,1
    mov dl,[rsi+2]                      ; bInterfaceNumber
    jmp .d_next
.d_ep:
    cmp r8d,5                           ; Endpoint
    jne .d_next
    test bl,bl
    jz .d_next
    cmp eax,7
    jb .d_next
    mov r8b,[rsi+3]
    and r8b,3
    cmp r8b,3                           ; Interrupt
    jne .d_next
    test byte [rsi+2],0x80              ; IN
    jz .d_next
    mov dh,[rsi+2]                      ; bEndpointAddress
    movzx ecx,word [rsi+4]
    and ecx,0x7ff                       ; MPS
    movzx eax,byte [rsi+6]
    shl eax,16
    or ecx,eax                          ; interval in bits 16..23
    jmp .desc_done
.d_next:
    movzx eax,byte [rsi]
    add rsi,rax
    jmp .desc_lp
.desc_done:
    test dh,dh
    jz .disable_slot                    ; not a boot keyboard
    ; Save parsed values on stack: rbx(cfgval=bh), rdx(if=dl, ep=dh), rcx(mps/int)
    push rbx
    push rdx
    push rcx

    ; SET_CONFIGURATION(bConfigurationValue = bh)
    movzx eax,bh
    shl rax,16
    or rax,0x0000000000000900           ; bmReq=00, bReq=09, wVal=cfg, wIdx=0, wLen=0
    mov r8,rax
    xor r9d,r9d
    xor r10d,r10d
    call xk_ctrl_xfer
    test eax,eax
    jnz .pop3_disable

    ; SET_PROTOCOL(Boot = 0) on bInterfaceNumber (dl)
    mov rdx,[rsp+8]
    movzx eax,dl
    shl rax,32
    or rax,0x0000000000000b21           ; bmReq=21, bReq=0B, wVal=0(Boot), wIdx=iface
    mov r8,rax
    xor r9d,r9d
    xor r10d,r10d
    call xk_ctrl_xfer                   ; best-effort (some keyboards stall SET_PROTOCOL)

    ; SET_IDLE(0) on bInterfaceNumber (dl)
    mov rdx,[rsp+8]
    movzx eax,dl
    shl rax,32
    or rax,0x0000000000000a21           ; bmReq=21, bReq=0A, wVal=0, wIdx=iface
    mov r8,rax
    xor r9d,r9d
    xor r10d,r10d
    call xk_ctrl_xfer                   ; best-effort

    ; Compute DCI = (ep_num * 2) + 1 (IN endpoint)
    pop rcx                             ; cx=mps, bits 16..23=bInterval
    pop rdx                             ; dh=ep_addr
    pop rbx
    movzx eax,dh
    and eax,0x0f
    test eax,eax
    jz .disable_slot
    shl eax,1
    inc eax                             ; DCI (3, 5, 7, ...)
    mov [r14+XS_INT_DCI],eax
    movzx edx,cx
    cmp edx,8
    jae .mps_ok
    mov edx,8
.mps_ok:
    mov [r14+XS_INT_MPS],edx
    mov dword [r14+XS_INT_LEN],8

    ; Zero Input Context & INT-IN ring
    lea rdi,[r15+XK_INCTX]
    xor eax,eax
    mov ecx,4096/8
    rep stosq
    lea rdi,[r15+XK_INTR]
    mov ecx,4096/8
    rep stosq
    mov dword [r14+XS_INT_IDX],0
    mov dword [r14+XS_INT_CYC],1

    ; Add Flags: A0 (Slot) | (1 << DCI)
    mov ecx,[r14+XS_INT_DCI]
    mov eax,1
    shl eax,cl
    or eax,1
    mov [r15+XK_INCTX+4],eax

    ; Copy Slot Context from Output Device Context and update Context Entries = DCI
    mov r8d,[r14+XS_CSZ]
    lea rsi,[r15+XK_DEVCTX]
    lea rdi,[r15+XK_INCTX+r8]
    mov eax,[rsi]
    and eax,0x07ffffff
    mov edx,ecx
    shl edx,27
    or eax,edx
    mov [rdi],eax
    mov eax,[rsi+4]
    mov [rdi+4],eax
    mov eax,[rsi+8]
    mov [rdi+8],eax
    mov eax,[rsi+12]
    mov [rdi+12],eax

    ; Populate Interrupt IN Endpoint Context at XK_INCTX + (DCI + 1) * CSZ
    lea eax,[ecx+1]
    imul eax,r8d
    lea rdi,[r15+XK_INCTX+rax]
    mov dword [rdi+0],(6<<16)           ; Interval = 6 (~8 ms polling)
    mov eax,[r14+XS_INT_MPS]
    shl eax,16
    or eax,(3<<1)|(7<<3)                ; CErr=3, EPType=Interrupt IN (7)
    mov [rdi+4],eax
    lea rax,[r15+XK_INTR]
    or rax,1                            ; DCS=1
    mov [rdi+8],rax
    mov eax,[r14+XS_INT_MPS]
    shl eax,16                          ; Max ESIT Payload Lo
    or eax,8                            ; Avg TRB Length = 8
    mov [rdi+16],eax

    ; Configure Endpoint command (TRB type 12)
    lea r8,[r15+XK_INCTX]
    xor r9d,r9d
    mov r10d,[r14+XS_SLOT]
    shl r10d,24
    or r10d,(12<<10)
    call xk_cmd
    test eax,eax
    jnz .disable_slot

    ; Arm first Interrupt IN transfer!
    call xk_arm_int
    mov byte [xhci_active],1
    jmp .done

.pop3_disable:
    add rsp,24
.disable_slot:
    xor r8d,r8d
    xor r9d,r9d
    mov r10d,[r14+XS_SLOT]
    shl r10d,24
    or r10d,(10<<10)                    ; TRB_DISABLE_SLOT
    call xk_cmd
    jmp .port_next
.port_pop_next:
    pop rax
.port_next:
    inc r12d
    jmp .port_lp

.ctrl_halt:
    ; No keyboard on this controller: halt it cleanly before trying next
    mov rbx,[r14+XS_OP]
    and dword [rbx],~1
.ctrl_skip:
    inc ebp
    jmp .next_ctrl

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; xhci_kbd_poll() -> polls active xHCI event ring & returns next key in al (0=none)
; ----------------------------------------------------------------------------
xhci_kbd_poll:
    cmp byte [xhci_active],0
    je .none
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push r14
    push r15

    mov r15,[xhci_dma_pa]
    lea r14,[r15+XK_ST]

    ; Drain any pending events from Event Ring
.drain:
    call xk_evt_pop
    test eax,eax
    jz .pop_key
    mov eax,[r14+XS_EV_CTL]
    shr eax,10
    and eax,0x3f
    cmp eax,32                          ; TRB_XFER_EVT
    jne .drain
    ; Check completion code (1=Success or 13=Short Packet)
    mov eax,[r14+XS_EV_STS]
    shr eax,24
    cmp eax,1
    je .got_rpt
    cmp eax,13
    jne .rearm
.got_rpt:
    ; Decode 8-byte HID Boot Keyboard Report at [r15+XK_RPT_OFF]
    lea rsi,[r15+XK_RPT_OFF]
    mov al,[rsi]                        ; modifier byte (bit 1/5=Shift, bit 0/4=Ctrl)
    mov [xhci_mods],al
    ; Check each of the 6 keycode slots [rsi+2..rsi+7] against xhci_prev_rep[2..7]
    mov ecx,2
.k_lp:
    cmp ecx,8
    jae .save_prev
    movzx eax,byte [rsi+rcx]
    cmp al,4                            ; 0=none, 1=rollover, 2=POSTfail, 3=undef
    jb .k_nxt
    ; Was this usage already pressed in previous report?
    lea rdi,[xhci_prev_rep+2]
    mov edx,6
.chk_prev:
    cmp al,[rdi]
    je .k_nxt
    inc rdi
    dec edx
    jnz .chk_prev
    ; Newly pressed HID usage in al -> translate & push into xhci_kbuf!
    call xk_hid_to_key
    test al,al
    jz .k_nxt
    mov edx,[xhci_kbuf_head]
    mov ebx,edx
    inc ebx
    and ebx,63
    cmp ebx,[xhci_kbuf_tail]
    je .k_nxt
    lea rdi,[xhci_kbuf]
    mov [rdi+rdx],al
    mov [xhci_kbuf_head],ebx
.k_nxt:
    inc ecx
    jmp .k_lp
.save_prev:
    mov rax,[rsi]
    mov [xhci_prev_rep],rax
.rearm:
    call xk_arm_int
    jmp .drain

.pop_key:
    mov edx,[xhci_kbuf_tail]
    cmp edx,[xhci_kbuf_head]
    je .ret0
    lea rdi,[xhci_kbuf]
    movzx eax,byte [rdi+rdx]
    inc edx
    and edx,63
    mov [xhci_kbuf_tail],edx
    jmp .out
.ret0:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    ret
.none:
    xor eax,eax
    ret

; Translate USB HID Boot Keyboard usage (al) + [xhci_mods] -> ASCII or virtual keycode
xk_hid_to_key:
    push rbx
    movzx ebx,al
    ; Special keys first
    cmp bl,0x28                         ; Enter
    je .k_ent
    cmp bl,0x29                         ; Esc
    je .k_esc
    cmp bl,0x2a                         ; Backspace
    je .k_bs
    cmp bl,0x2b                         ; Tab
    je .k_tab
    cmp bl,0x3a                         ; F1
    je .k_f1
    cmp bl,0x3b                         ; F2
    je .k_f2
    cmp bl,0x3c                         ; F3
    je .k_f3
    cmp bl,0x4f                         ; Right Arrow
    je .k_rt
    cmp bl,0x50                         ; Left Arrow
    je .k_lt
    cmp bl,0x51                         ; Down Arrow
    je .k_dn
    cmp bl,0x52                         ; Up Arrow
    je .k_up
    ; Ctrl+W (HID 0x1a = 'w')
    test byte [xhci_mods],0x11          ; LCtrl or RCtrl
    jz .printable
    cmp bl,0x1a
    je .k_ctrl_w
    cmp bl,0x06                         ; Ctrl+C -> Esc
    je .k_esc
.printable:
    cmp bl,0x38                         ; max table entry ('/')
    ja .k_none
    lea rax,[xk_hid_lo]
    test byte [xhci_mods],0x22          ; LShift or RShift
    jz .lu
    lea rax,[xk_hid_hi]
.lu:
    movzx eax,byte [rax+rbx]
    pop rbx
    ret
.k_ent:    mov eax,13
           pop rbx
           ret
.k_esc:    mov eax,27
           pop rbx
           ret
.k_bs:     mov eax,8
           pop rbx
           ret
.k_tab:    mov eax,9
           pop rbx
           ret
.k_ctrl_w: mov eax,23
           pop rbx
           ret
.k_up:     mov eax,0x81
           pop rbx
           ret
.k_dn:     mov eax,0x82
           pop rbx
           ret
.k_lt:     mov eax,0x83
           pop rbx
           ret
.k_rt:     mov eax,0x84
           pop rbx
           ret
.k_f1:     mov eax,0x91
           pop rbx
           ret
.k_f2:     mov eax,0x92
           pop rbx
           ret
.k_f3:     mov eax,0x93
           pop rbx
           ret
.k_none:   xor eax,eax
           pop rbx
           ret

; USB HID Usage Page 0x07 tables (indices 0x00..0x38)
xk_hid_lo:
    db 0,0,0,0
    db 'a','b','c','d','e','f','g','h','i','j','k','l','m'
    db 'n','o','p','q','r','s','t','u','v','w','x','y','z'
    db '1','2','3','4','5','6','7','8','9','0'
    db 13,27,8,9,' ','-','=','[',']','\',0,';',39,'`',',','.','/'
xk_hid_hi:
    db 0,0,0,0
    db 'A','B','C','D','E','F','G','H','I','J','K','L','M'
    db 'N','O','P','Q','R','S','T','U','V','W','X','Y','Z'
    db '!','@','#','$','%','^','&','*','(',')'
    db 13,27,8,9,' ','_','+','{','}','|',0,':',34,'~','<','>','?'
