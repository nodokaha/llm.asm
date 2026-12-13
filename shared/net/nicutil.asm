; ============================================================================
; nicutil.asm - what the network drivers need besides PCI (shared/pci/pci.asm)
;
;   rax = nic_map(rdi = physical address)           an uncached virtual address for it (0 = no
;                                                     room). Maps the 2 MiB page holding it into
;                                                     PML4 slot 4 (0x200_0000_0000, which the
;                                                     consumer must leave free) with
;                                                     P|RW|PS|PWT|PCD; the same page is mapped
;                                                     once. The region must not cross a 2 MiB
;                                                     boundary. Needs the consumer's
;                                                     pml4_table, identity-mapped and writable.
;           nic_udelay(ecx = microseconds, > 0)       clobbers eax, ecx. Spins on the TSC at
;                                                     nic_tscmhz (nic_init sets it from its
;                                                     argument), or on port 0x80 reads (about
;                                                     1 us each) while that is 0.
; ============================================================================
global nic_map
global nic_udelay
global nic_tscmhz

extern pml4_table

%define NIC_PML4_SLOT 4
%define NIC_WINDOW    0x20000000000       ; NIC_PML4_SLOT << 39

section .text

; ---------------------------------------------------------------------------
nic_map:
    push    rsi                         ; the drivers keep rdx and rsi across it
    push    rdx
    call    map_page
    pop     rdx
    pop     rsi
    ret

map_page:
    mov     rax, rdi
    and     rax, ~0x1FFFFF
    or      rax, 0x9B                   ; P | RW | PS | PWT | PCD
    mov     ecx, [rel map_n]
    lea     rdx, [rel map_pd]
    test    ecx, ecx
    jnz     .ready
    push    rax                         ; first call: hook the window into the PML4
    lea     rax, [rel map_pdpt]
    or      rax, 0x03
    lea     rcx, [rel pml4_table]
    mov     [rcx + NIC_PML4_SLOT*8], rax
    lea     rax, [rel map_pd]
    or      rax, 0x03
    lea     rcx, [rel map_pdpt]
    mov     [rcx], rax
    pop     rax
    xor     ecx, ecx
.ready:
    xor     esi, esi                    ; is this page already there?
.find:
    cmp     esi, ecx
    jae     .add
    cmp     [rdx + rsi*8], rax
    je      .have
    inc     esi
    jmp     .find
.add:
    cmp     ecx, 512
    jae     .full
    mov     [rdx + rcx*8], rax
    mov     esi, ecx
    inc     ecx
    mov     [rel map_n], ecx
    mov     rax, cr3
    mov     cr3, rax                    ; flush the TLB
.have:
    mov     rax, NIC_WINDOW
    mov     ecx, esi
    shl     rcx, 21
    add     rax, rcx
    mov     rcx, rdi
    and     ecx, 0x1FFFFF
    add     rax, rcx
    ret
.full:
    xor     eax, eax
    ret

; ---------------------------------------------------------------------------
nic_udelay:
    mov     eax, [rel nic_tscmhz]
    test    eax, eax
    jz      .io
    imul    rcx, rax
    push    rdx
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    add     rcx, rax                    ; deadline
.w: pause
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    cmp     rax, rcx
    jb      .w
    pop     rdx
    ret
.io:
    in      al, 0x80
    dec     ecx
    jnz     .io
    ret


section .bss
align 4096
map_pdpt:       resb 4096
map_pd:         resb 4096
nic_tscmhz:     resd 1
map_n:          resd 1
