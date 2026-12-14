// ============================================================================
// hv/vmx.c — Intel VMX backend for the Ring -1 Kernel Surgeon (Stage 1 port)
//
// Counterpart of the SVM parts of hv/main.c (svm_check_and_enable,
// setup_guest_vmcb and the VMRUN exit loop). The guest-visible contract is
// kept identical to the SVM build:
//   * Linux 5.15 is entered at startup_64 with the same register/segment
//     state the VMCB version used (values mirrored, formats converted).
//   * Only IA32_EFER is MSR-intercepted; CPUID hides the virtualization
//     bits and answers the 0x40000000 brand leaf with "Ring1Surgeon".
//   * #PF/#UD/#DE at CPL 0 are the surgeon's business; everything else is
//     re-injected untouched.
// CPL-0 faults are handed to the Stage 1 deterministic surgeon in
// hv/surgeon_vmx.c (surgeon_vmx_handle_fault): it patches the faulting
// instruction in guest memory and this file resumes at the same RIP, or
// re-injects when the surgeon passes the fault back to Linux.
// ============================================================================
// DEBUG (first-launch bisect, 2026-12-01): intercept every exception
// vector and halt on the first unexpected one, so a fault cascade that
// ends in #DF reveals its root vector/RIP instead of the #DF only.
// Set to 0 once early boot is clean.
#define VMX_DEBUG_INTERCEPT_ALL 0

#include "types.h"
#include "vmx.h"

// The hypervisor is identity-mapped (see hv/boot.asm), so static storage
// addresses double as physical addresses, exactly like the SVM build.
static uint8_t g_vmxon_region[4096] __attribute__((aligned(4096)));
static uint8_t g_vmcs_region[4096]  __attribute__((aligned(4096)));
static uint8_t g_msr_bitmap[4096]   __attribute__((aligned(4096)));
static uint8_t g_exit_stack[16384]  __attribute__((aligned(16)));

static uint64_t g_pf_reinjected = 0;
static uint64_t g_cpuid_exits   = 0;
static uint64_t g_msr_exits     = 0;

// ---------------------------------------------------------------------------
// Small CPU helpers (MSR/CPUID come from types.h, defined in svm_asm.asm)
// ---------------------------------------------------------------------------

static inline uint64_t read_cr0(void) { uint64_t v; __asm__ volatile ("mov %%cr0, %0" : "=r"(v)); return v; }
static inline uint64_t read_cr3(void) { uint64_t v; __asm__ volatile ("mov %%cr3, %0" : "=r"(v)); return v; }
static inline uint64_t read_cr4(void) { uint64_t v; __asm__ volatile ("mov %%cr4, %0" : "=r"(v)); return v; }
static inline void write_cr0(uint64_t v) { __asm__ volatile ("mov %0, %%cr0" : : "r"(v) : "memory"); }
static inline void write_cr4(uint64_t v) { __asm__ volatile ("mov %0, %%cr4" : : "r"(v) : "memory"); }
static inline void write_cr2(uint64_t v) { __asm__ volatile ("mov %0, %%cr2" : : "r"(v) : "memory"); }
static inline uint16_t get_sel_cs(void) { uint16_t v; __asm__ volatile ("mov %%cs, %0" : "=r"(v)); return v; }
static inline uint16_t get_sel_ss(void) { uint16_t v; __asm__ volatile ("mov %%ss, %0" : "=r"(v)); return v; }
static inline uint16_t get_sel_ds(void) { uint16_t v; __asm__ volatile ("mov %%ds, %0" : "=r"(v)); return v; }
static inline uint16_t get_sel_es(void) { uint16_t v; __asm__ volatile ("mov %%es, %0" : "=r"(v)); return v; }
static inline uint16_t get_sel_fs(void) { uint16_t v; __asm__ volatile ("mov %%fs, %0" : "=r"(v)); return v; }
static inline uint16_t get_sel_gs(void) { uint16_t v; __asm__ volatile ("mov %%gs, %0" : "=r"(v)); return v; }
static inline uint16_t get_sel_tr(void) { uint16_t v; __asm__ volatile ("str %0" : "=r"(v)); return v; }

struct desc_ptr { uint16_t limit; uint64_t base; } __attribute__((packed));
static inline void get_gdtr(struct desc_ptr *p) { __asm__ volatile ("sgdt %0" : "=m"(*p)); }
static inline void get_idtr(struct desc_ptr *p) { __asm__ volatile ("sidt %0" : "=m"(*p)); }

// VMX instructions. Each returns false on VMfail (CF or ZF set).
static inline bool vmx_vmxon(uint64_t pa) {
    uint8_t cf, zf;
    __asm__ volatile ("vmxon %2\n\t setb %0\n\t setz %1"
                      : "=q"(cf), "=q"(zf) : "m"(pa) : "cc", "memory");
    return !cf && !zf;
}
static inline bool vmx_vmclear(uint64_t pa) {
    uint8_t cf, zf;
    __asm__ volatile ("vmclear %2\n\t setb %0\n\t setz %1"
                      : "=q"(cf), "=q"(zf) : "m"(pa) : "cc", "memory");
    return !cf && !zf;
}
static inline bool vmx_vmptrld(uint64_t pa) {
    uint8_t cf, zf;
    __asm__ volatile ("vmptrld %2\n\t setb %0\n\t setz %1"
                      : "=q"(cf), "=q"(zf) : "m"(pa) : "cc", "memory");
    return !cf && !zf;
}
static inline uint64_t vmread(uint32_t field) {
    uint64_t v;
    __asm__ volatile ("vmread %1, %0" : "=r"(v) : "r"((uint64_t)field) : "cc");
    return v;
}
static inline void vmwrite(uint32_t field, uint64_t v) {
    __asm__ volatile ("vmwrite %0, %1" : : "r"(v), "r"((uint64_t)field) : "cc");
}

// ---------------------------------------------------------------------------
// Availability + control adjustment
// ---------------------------------------------------------------------------

bool vmx_available(void) {
    uint32_t a, b, c, d;
    cpuid_raw(1, 0, &a, &b, &c, &d);
    if (!(c & CPUID1_ECX_VMX)) {
        kprintf("[VMX] FATAL: VMX not present in CPUID!\n");
        return false;
    }
    uint64_t fc = read_msr(MSR_IA32_FEATURE_CONTROL);
    if (!(fc & FEATURE_CONTROL_LOCK)) {
        // Unlocked: take ownership and enable VMX outside SMX, then lock.
        write_msr(MSR_IA32_FEATURE_CONTROL,
                  fc | FEATURE_CONTROL_LOCK | FEATURE_CONTROL_VMXON_OUTSIDE_SMX);
        fc = read_msr(MSR_IA32_FEATURE_CONTROL);
    }
    if (!(fc & FEATURE_CONTROL_VMXON_OUTSIDE_SMX)) {
        kprintf("[VMX] FATAL: IA32_FEATURE_CONTROL forbids VMXON!\n");
        return false;
    }
    return true;
}

static uint32_t adjust_controls(uint32_t want, uint32_t cap_msr) {
    uint64_t cap = read_msr(cap_msr);
    want |= (uint32_t)cap;                 // bits that must be 1
    want &= (uint32_t)(cap >> 32);         // bits that may be 1
    return want;
}

static void msr_bitmap_set_efer(void) {
    // MSR bitmap layout (one 4 KiB page): read-low 0..1023,
    // read-high 1024..2047, write-low 2048..3071, write-high 3072..4095.
    // IA32_EFER (0xC0000080) is in the high range at index 0x80.
    hv_memset(g_msr_bitmap, 0, sizeof(g_msr_bitmap));
    g_msr_bitmap[1024 + 0x80 / 8] |= (uint8_t)(1U << (0x80 % 8));
    g_msr_bitmap[3072 + 0x80 / 8] |= (uint8_t)(1U << (0x80 % 8));
}

// SVM VMCB attrib -> VMCS access rights: low byte is identical; the high
// nibble (AVL/L/D-B/G) moves from bits 8-11 to bits 12-15.
static uint32_t seg_access_from_attrib(uint16_t attrib) {
    return (uint32_t)(attrib & 0xFFU) | ((uint32_t)(attrib & 0xF00U) << 4);
}

static void guest_seg(uint32_t sel_f, uint32_t base_f, uint32_t limit_f, uint32_t acc_f,
                      uint16_t sel, uint64_t base, uint32_t limit, uint32_t access) {
    vmwrite(sel_f, sel);
    vmwrite(base_f, base);
    vmwrite(limit_f, limit);
    vmwrite(acc_f, access);
}

// Base of the currently loaded TSS, decoded from its GDT descriptor.
static uint64_t host_tr_base(uint64_t gdt_base, uint16_t tr_sel) {
    const uint8_t *desc = (const uint8_t *)(uintptr_t)(gdt_base + (tr_sel & 0xFFF8U));
    uint64_t lo, hi;
    lo = *(const uint64_t *)desc;
    hi = *(const uint64_t *)(desc + 8);
    return ((lo >> 16) & 0xFFFFFFULL) | (((lo >> 56) & 0xFFULL) << 24) | (hi << 32);
}

// ---------------------------------------------------------------------------
// VMCS setup. Guest state mirrors setup_guest_vmcb() in hv/main.c.
// ---------------------------------------------------------------------------

static void setup_vmcs(uint64_t entry_rip, uint64_t guest_cr3,
                       uint64_t guest_gdtr_base, uint32_t guest_gdtr_limit,
                       uint64_t guest_rsp, uint64_t eptp) {
    uint64_t vmx_basic = read_msr(MSR_IA32_VMX_BASIC);
    bool true_msrs = (vmx_basic >> 55) & 1ULL;

    // --- Control fields ---
    uint32_t pin = adjust_controls(0, true_msrs ? MSR_IA32_VMX_TRUE_PINBASED_CTLS
                                                : MSR_IA32_VMX_PINBASED_CTLS);
    uint32_t proc = adjust_controls(PROC_USE_MSR_BITMAPS | PROC_ACTIVATE_SECONDARY,
                                    true_msrs ? MSR_IA32_VMX_TRUE_PROCBASED_CTLS
                                              : MSR_IA32_VMX_PROCBASED_CTLS);
    // Unrestricted guest is required: the bzImage decompressor loads
    // CR0 without PG (0x50033) while it builds its own page tables, and
    // without UG that load raises #GP in non-root operation (guest CR0
    // must satisfy IA32_VMX_CR0_FIXED0, PG included). SVM never needed
    // an equivalent because it lets the guest own CR0 outright.
    // INVPCID is enabled because the guest kernel uses it in
    // __flush_tlb_all once PCID is active; without the control the
    // instruction raises #UD in non-root operation and the surgeon
    // (correctly) refuses to NOP anything but UD2.
    // RDTSCP (bit 3) is required too: with it clear, RDTSCP/RDPID raise
    // #UD in non-root operation, and the kernel's read_tsc uses RDTSCP
    // (it first fires in the clocksource watchdog, in IRQ context).
    uint32_t proc2 = adjust_controls(PROC2_ENABLE_EPT | PROC2_ENABLE_UNRESTRICTED_GUEST |
                                     PROC2_ENABLE_INVPCID | PROC2_ENABLE_XSAVES_XRSTORS |
                                     PROC2_RDTSCP,
                                     MSR_IA32_VMX_PROCBASED_CTLS2);
    uint32_t exitc = adjust_controls(EXIT_HOST_ADDR_SPACE_SIZE | EXIT_SAVE_IA32_EFER |
                                     EXIT_LOAD_IA32_EFER | EXIT_SAVE_IA32_PAT | EXIT_LOAD_IA32_PAT,
                                     true_msrs ? MSR_IA32_VMX_TRUE_EXIT_CTLS
                                               : MSR_IA32_VMX_EXIT_CTLS);
    uint32_t entryc = adjust_controls(ENTRY_LOAD_IA32_EFER | ENTRY_LOAD_IA32_PAT |
                                      ENTRY_IA32E_MODE_GUEST,
                                      true_msrs ? MSR_IA32_VMX_TRUE_ENTRY_CTLS
                                                : MSR_IA32_VMX_ENTRY_CTLS);
    vmwrite(VMCS_CTRL_PIN_BASED, pin);
    vmwrite(VMCS_CTRL_PROC_BASED, proc);
    vmwrite(VMCS_CTRL_PROC_BASED2, proc2);
    vmwrite(VMCS_CTRL_EXIT, exitc);
    vmwrite(VMCS_CTRL_ENTRY, entryc);

#if VMX_DEBUG_INTERCEPT_ALL
    vmwrite(VMCS_CTRL_EXCEPTION_BITMAP, 0xFFFFFFFFU);
#else
    vmwrite(VMCS_CTRL_EXCEPTION_BITMAP, EXC_BITMAP_DE | EXC_BITMAP_UD | EXC_BITMAP_DF | EXC_BITMAP_PF);
#endif
    vmwrite(VMCS_CTRL_PF_ERROR_MASK, 0);
    vmwrite(VMCS_CTRL_PF_ERROR_MATCH, 0);
    vmwrite(VMCS_CTRL_MSR_BITMAP, (uint64_t)(uintptr_t)g_msr_bitmap);
    vmwrite(VMCS_CTRL_EPTP, eptp);
    vmwrite(VMCS_CTRL_CR3_TARGET_COUNT, 0);
    // CR0: the guest owns it except ET/NE, which are host-owned via the
    // mask. Unrestricted guest exempts only PE/PG from the FIXED0 check
    // on CR0 loads; the decompressor's final mode switch loads
    // CR0 = PG|PE (0x80000001, NE=0) and would #GP. With ET/NE masked,
    // that load exits and is emulated: the real CR0 keeps ET/NE=1
    // (harmless, the standard PC state) while the read shadow shows the
    // guest the value it wrote.
    vmwrite(VMCS_CTRL_CR0_GUEST_HOST_MASK, (1ULL << 4) | (1ULL << 5));
    // CR4.VMXE is host-owned via the guest/host mask. The real guest CR4
    // must keep VMXE=1 at all times in VMX operation (IA32_VMX_CR4_FIXED0
    // = 0x2000 on the virtual CPU), but the guest kernel writes CR4 with
    // VMXE=0 (e.g. 0x20, PAE only, in the decompressor) and would #GP.
    // With bit 13 masked, such writes do not exit and do not change the
    // real bit; the read shadow shows the guest its own value (VMXE=0).
    vmwrite(VMCS_CTRL_CR4_GUEST_HOST_MASK, 1ULL << 13);
    vmwrite(VMCS_CTRL_CR0_READ_SHADOW, 0x80050033ULL);
    vmwrite(VMCS_CTRL_CR4_READ_SHADOW, 0x20ULL);
    vmwrite(VMCS_CTRL_EXIT_MSR_STORE_COUNT, 0);
    vmwrite(VMCS_CTRL_EXIT_MSR_LOAD_COUNT, 0);
    vmwrite(VMCS_CTRL_ENTRY_MSR_LOAD_COUNT, 0);
    vmwrite(VMCS_CTRL_ENTRY_INTR_INFO, 0);

    // --- Host state ---
    struct desc_ptr gdtr, idtr;
    get_gdtr(&gdtr);
    get_idtr(&idtr);
    uint16_t tr_sel = get_sel_tr();
    vmwrite(VMCS_HOST_CR0, read_cr0());
    vmwrite(VMCS_HOST_CR3, read_cr3());
    vmwrite(VMCS_HOST_CR4, read_cr4());
    vmwrite(VMCS_HOST_CS_SEL, get_sel_cs() & 0xFFF8U);
    vmwrite(VMCS_HOST_SS_SEL, get_sel_ss() & 0xFFF8U);
    vmwrite(VMCS_HOST_DS_SEL, get_sel_ds() & 0xFFF8U);
    vmwrite(VMCS_HOST_ES_SEL, get_sel_es() & 0xFFF8U);
    vmwrite(VMCS_HOST_FS_SEL, get_sel_fs() & 0xFFF8U);
    vmwrite(VMCS_HOST_GS_SEL, get_sel_gs() & 0xFFF8U);
    vmwrite(VMCS_HOST_TR_SEL, tr_sel & 0xFFF8U);
    vmwrite(VMCS_HOST_FS_BASE, read_msr(0xC0000100U));   // IA32_FS_BASE
    vmwrite(VMCS_HOST_GS_BASE, read_msr(0xC0000101U));   // IA32_GS_BASE
    vmwrite(VMCS_HOST_TR_BASE, host_tr_base(gdtr.base, tr_sel));
    vmwrite(VMCS_HOST_GDTR_BASE, gdtr.base);
    vmwrite(VMCS_HOST_IDTR_BASE, idtr.base);
    vmwrite(VMCS_HOST_IA32_PAT, 0x0007040600070406ULL);
    vmwrite(VMCS_HOST_IA32_EFER, read_msr(MSR_IA32_EFER));
    vmwrite(VMCS_HOST_IA32_SYSENTER_CS, 0);
    vmwrite(VMCS_HOST_RSP, (uint64_t)(uintptr_t)(g_exit_stack + sizeof(g_exit_stack)));
    vmwrite(VMCS_HOST_RIP, (uint64_t)(uintptr_t)vmx_exit_entry);

    // --- Guest state (mirrors the VMCB save area of the SVM build) ---
    guest_seg(VMCS_GUEST_CS_SEL, VMCS_GUEST_CS_BASE, VMCS_GUEST_CS_LIMIT, VMCS_GUEST_CS_ACCESS,
              0x08, 0, 0xFFFFFFFFU, seg_access_from_attrib(0x0A9B));
    uint32_t data_acc = seg_access_from_attrib(0x0C93);
    guest_seg(VMCS_GUEST_DS_SEL, VMCS_GUEST_DS_BASE, VMCS_GUEST_DS_LIMIT, VMCS_GUEST_DS_ACCESS,
              0x10, 0, 0xFFFFFFFFU, data_acc);
    guest_seg(VMCS_GUEST_ES_SEL, VMCS_GUEST_ES_BASE, VMCS_GUEST_ES_LIMIT, VMCS_GUEST_ES_ACCESS,
              0x10, 0, 0xFFFFFFFFU, data_acc);
    guest_seg(VMCS_GUEST_SS_SEL, VMCS_GUEST_SS_BASE, VMCS_GUEST_SS_LIMIT, VMCS_GUEST_SS_ACCESS,
              0x10, 0, 0xFFFFFFFFU, data_acc);
    guest_seg(VMCS_GUEST_FS_SEL, VMCS_GUEST_FS_BASE, VMCS_GUEST_FS_LIMIT, VMCS_GUEST_FS_ACCESS,
              0x10, 0, 0xFFFFFFFFU, data_acc);
    guest_seg(VMCS_GUEST_GS_SEL, VMCS_GUEST_GS_BASE, VMCS_GUEST_GS_LIMIT, VMCS_GUEST_GS_ACCESS,
              0x10, 0, 0xFFFFFFFFU, data_acc);
    guest_seg(VMCS_GUEST_LDTR_SEL, VMCS_GUEST_LDTR_BASE, VMCS_GUEST_LDTR_LIMIT, VMCS_GUEST_LDTR_ACCESS,
              0, 0, 0, SEG_ACCESS_UNUSABLE);
    guest_seg(VMCS_GUEST_TR_SEL, VMCS_GUEST_TR_BASE, VMCS_GUEST_TR_LIMIT, VMCS_GUEST_TR_ACCESS,
              0x18, 0, 0x67, seg_access_from_attrib(0x008B));
    vmwrite(VMCS_GUEST_GDTR_BASE, guest_gdtr_base);
    vmwrite(VMCS_GUEST_GDTR_LIMIT, guest_gdtr_limit);
    vmwrite(VMCS_GUEST_IDTR_BASE, 0);
    vmwrite(VMCS_GUEST_IDTR_LIMIT, 0);

    vmwrite(VMCS_GUEST_CR0, 0x80050033ULL);
    vmwrite(VMCS_GUEST_CR3, guest_cr3);
    // Real CR4 keeps VMXE=1 (FIXED0); the guest sees 0x20 via the read
    // shadow and the guest/host mask owns the VMXE bit (see controls).
    vmwrite(VMCS_GUEST_CR4, 0x2020ULL);
    vmwrite(VMCS_GUEST_DR7, 0x400ULL);
    vmwrite(VMCS_GUEST_IA32_EFER, 0xD01ULL);       // SCE|LME|LMA|NXE (SVME has no VMX twin)
    vmwrite(VMCS_GUEST_IA32_PAT, 0x0007040600070406ULL);
    vmwrite(VMCS_GUEST_IA32_DEBUGCTL, 0);
    vmwrite(VMCS_GUEST_IA32_SYSENTER_CS, 0);
    vmwrite(VMCS_GUEST_IA32_SYSENTER_ESP, 0);
    vmwrite(VMCS_GUEST_IA32_SYSENTER_EIP, 0);
    vmwrite(VMCS_GUEST_INTR_STATE, 0);
    vmwrite(VMCS_GUEST_ACTIVITY_STATE, 0);
    vmwrite(VMCS_GUEST_SMBASE, 0);
    vmwrite(VMCS_GUEST_PENDING_DBG_EXCEPTIONS, 0);
    vmwrite(VMCS_GUEST_RSP, guest_rsp);
    vmwrite(VMCS_GUEST_RIP, entry_rip);
    vmwrite(VMCS_GUEST_RFLAGS, 0x2ULL);
    vmwrite(VMCS_GUEST_VMCS_LINK_PTR, 0xFFFFFFFFFFFFFFFFULL);
}

// ---------------------------------------------------------------------------
// Exit handling
// ---------------------------------------------------------------------------

static void advance_rip(void) {
    vmwrite(VMCS_GUEST_RIP, vmread(VMCS_GUEST_RIP) + vmread(VMCS_RO_EXIT_INSTR_LEN));
}

static uint32_t guest_cpl(void) {
    return (uint32_t)((vmread(VMCS_GUEST_SS_ACCESS) >> 5) & 3ULL);
}

// Store a guest GP register by its architectural number (see frame_reg).
static void frame_set_reg(VmxFrame *f, uint32_t reg, uint64_t v) {
    switch (reg) {
    case 0:  f->rax = v; break;
    case 1:  f->g.rcx = v; break;
    case 2:  f->g.rdx = v; break;
    case 3:  f->g.rbx = v; break;
    case 4:  vmwrite(VMCS_GUEST_RSP, v); break;
    case 5:  f->g.rbp = v; break;
    case 6:  f->g.rsi = v; break;
    case 7:  f->g.rdi = v; break;
    case 8:  f->g.r8 = v; break;
    case 9:  f->g.r9 = v; break;
    case 10: f->g.r10 = v; break;
    case 11: f->g.r11 = v; break;
    case 12: f->g.r12 = v; break;
    case 13: f->g.r13 = v; break;
    case 14: f->g.r14 = v; break;
    default: f->g.r15 = v; break;
    }
}

// Fetch a guest GP register by its architectural number (as encoded in
// the CR-access exit qualification). RSP lives in the VMCS, not the frame.
static uint64_t frame_reg(VmxFrame *f, uint32_t reg) {
    switch (reg) {
    case 0:  return f->rax;
    case 1:  return f->g.rcx;
    case 2:  return f->g.rdx;
    case 3:  return f->g.rbx;
    case 4:  return vmread(VMCS_GUEST_RSP);
    case 5:  return f->g.rbp;
    case 6:  return f->g.rsi;
    case 7:  return f->g.rdi;
    case 8:  return f->g.r8;
    case 9:  return f->g.r9;
    case 10: return f->g.r10;
    case 11: return f->g.r11;
    case 12: return f->g.r12;
    case 13: return f->g.r13;
    case 14: return f->g.r14;
    default: return f->g.r15;
    }
}

static void reinject_exception(uint32_t vector, uint32_t type, bool has_err, uint32_t err) {
    // Empirically established form on this nested-KVM host: type 3 for
    // hardware exceptions, and the deliver-error-code bit is REQUIRED
    // for #PF (dropping it, or using type 2, makes VM entry fail with
    // VM-instruction error 7). See INTR_TYPE_HW_EXCEPTION in vmx.h.
    uint32_t info = INTR_INFO_VALID | (vector & INTR_INFO_VECTOR_MASK) |
                    (type << INTR_INFO_TYPE_SHIFT);
    if (has_err) info |= INTR_INFO_ERROR_VALID;
    vmwrite(VMCS_CTRL_ENTRY_INTR_INFO, info);
    vmwrite(VMCS_CTRL_ENTRY_EXCEPTION_ERROR, err);
    vmwrite(VMCS_CTRL_ENTRY_INSTR_LEN, 0);
}

// Software exceptions (INT3) need a valid VM-entry instruction length;
// reinject_exception() writes 0, which VM entry rejects (instr_err=7),
// and the exit-reported type (6) is not a valid entry type either.
// Inject as a software exception with the exit instruction length.
static void reinject_software_exception(uint32_t vector) {
    uint64_t ilen = vmread(VMCS_RO_EXIT_INSTR_LEN);
    if (ilen == 0 || ilen > 15) ilen = 1;
    uint32_t info = INTR_INFO_VALID | (vector & INTR_INFO_VECTOR_MASK) |
                    (INTR_TYPE_SW_EXCEPTION << INTR_INFO_TYPE_SHIFT);
    vmwrite(VMCS_CTRL_ENTRY_INTR_INFO, info);
    vmwrite(VMCS_CTRL_ENTRY_EXCEPTION_ERROR, 0);
    vmwrite(VMCS_CTRL_ENTRY_INSTR_LEN, ilen);
}

// Gather everything the surgeon needs from the VMCS + exit frame.
// (surgeon_vmx.c never touches VMREAD itself.)
static void fill_fault_info(VmxFrame *f, VmxFaultInfo *info, uint32_t vector,
                            uint64_t err, uint64_t cr2) {
    hv_memset(info, 0, sizeof(*info));
    info->vector = vector;
    info->error_code = err;
    info->cr2 = cr2;
    info->rip_gva = vmread(VMCS_GUEST_RIP);
    info->guest_cr3 = vmread(VMCS_GUEST_CR3);
    info->rsp = vmread(VMCS_GUEST_RSP);
    info->rax = f->rax;
    info->rflags = vmread(VMCS_GUEST_RFLAGS);
    info->cpl = guest_cpl();
}

// Dump the full guest state + the virtual CPU's FIXED constraints after a
// VM-entry failure (exit reason bit 31). Entry checks do not identify the
// offending field, so this is the bisect tool for first-launch debugging.
static void dump_entry_failure(void) {
    static const struct { const char *name; uint32_t sel, base, limit, acc; } segs[] = {
        { "CS",   VMCS_GUEST_CS_SEL,   VMCS_GUEST_CS_BASE,   VMCS_GUEST_CS_LIMIT,   VMCS_GUEST_CS_ACCESS },
        { "SS",   VMCS_GUEST_SS_SEL,   VMCS_GUEST_SS_BASE,   VMCS_GUEST_SS_LIMIT,   VMCS_GUEST_SS_ACCESS },
        { "DS",   VMCS_GUEST_DS_SEL,   VMCS_GUEST_DS_BASE,   VMCS_GUEST_DS_LIMIT,   VMCS_GUEST_DS_ACCESS },
        { "ES",   VMCS_GUEST_ES_SEL,   VMCS_GUEST_ES_BASE,   VMCS_GUEST_ES_LIMIT,   VMCS_GUEST_ES_ACCESS },
        { "FS",   VMCS_GUEST_FS_SEL,   VMCS_GUEST_FS_BASE,   VMCS_GUEST_FS_LIMIT,   VMCS_GUEST_FS_ACCESS },
        { "GS",   VMCS_GUEST_GS_SEL,   VMCS_GUEST_GS_BASE,   VMCS_GUEST_GS_LIMIT,   VMCS_GUEST_GS_ACCESS },
        { "LDTR", VMCS_GUEST_LDTR_SEL, VMCS_GUEST_LDTR_BASE, VMCS_GUEST_LDTR_LIMIT, VMCS_GUEST_LDTR_ACCESS },
        { "TR",   VMCS_GUEST_TR_SEL,   VMCS_GUEST_TR_BASE,   VMCS_GUEST_TR_LIMIT,   VMCS_GUEST_TR_ACCESS },
    };
    kprintf("[VMX] CR0_FIXED0=0x%lx FIXED1=0x%lx CR4_FIXED0=0x%lx FIXED1=0x%lx\n",
            read_msr(MSR_IA32_VMX_CR0_FIXED0), read_msr(MSR_IA32_VMX_CR0_FIXED1),
            read_msr(MSR_IA32_VMX_CR4_FIXED0), read_msr(MSR_IA32_VMX_CR4_FIXED1));
    kprintf("[VMX] GUEST CR0=0x%lx CR3=0x%lx CR4=0x%lx EFER=0x%lx DR7=0x%lx RFLAGS=0x%lx\n",
            vmread(VMCS_GUEST_CR0), vmread(VMCS_GUEST_CR3), vmread(VMCS_GUEST_CR4),
            vmread(VMCS_GUEST_IA32_EFER), vmread(VMCS_GUEST_DR7), vmread(VMCS_GUEST_RFLAGS));
    kprintf("[VMX] GUEST RIP=0x%lx RSP=0x%lx PAT=0x%lx DEBUGCTL=0x%lx ACT=0x%lx INTR=0x%lx\n",
            vmread(VMCS_GUEST_RIP), vmread(VMCS_GUEST_RSP), vmread(VMCS_GUEST_IA32_PAT),
            vmread(VMCS_GUEST_IA32_DEBUGCTL), vmread(VMCS_GUEST_ACTIVITY_STATE),
            vmread(VMCS_GUEST_INTR_STATE));
    kprintf("[VMX] GDTR base=0x%lx limit=0x%lx IDTR base=0x%lx limit=0x%lx ENTRY=0x%lx PROC=0x%lx PROC2=0x%lx EPTP=0x%lx\n",
            vmread(VMCS_GUEST_GDTR_BASE), vmread(VMCS_GUEST_GDTR_LIMIT),
            vmread(VMCS_GUEST_IDTR_BASE), vmread(VMCS_GUEST_IDTR_LIMIT),
            vmread(VMCS_CTRL_ENTRY), vmread(VMCS_CTRL_PROC_BASED),
            vmread(VMCS_CTRL_PROC_BASED2), vmread(VMCS_CTRL_EPTP));
    for (unsigned i = 0; i < sizeof(segs) / sizeof(segs[0]); i++) {
        kprintf("[VMX] %s sel=0x%lx base=0x%lx limit=0x%lx ar=0x%lx\n", segs[i].name,
                vmread(segs[i].sel), vmread(segs[i].base),
                vmread(segs[i].limit), vmread(segs[i].acc));
    }
}

// Keep the guest-mode fields consistent before every resume. The guest
// (decompressor, then the extracted kernel's startup code) walks through
// long mode -> paging off -> 32-bit protected mode and back, changing
// CR0.PG and EFER.LME without any exit (CR0/CR4 masks are 0). EFER.LMA
// is processor status on hardware (active iff LME=1 and CR0.PG=1), but
// in the VMCS field it can go stale across those transitions, and the
// "IA32e-mode guest" entry control must always agree with it, or the
// next VM entry fails with reason 33. Recompute both from the saved
// guest CR0/EFER on every exit.
static void sync_guest_mode(void) {
    uint64_t cr0  = vmread(VMCS_GUEST_CR0);
    uint64_t efer = vmread(VMCS_GUEST_IA32_EFER);
    bool lma = (efer & (1ULL << 8)) && (cr0 & (1ULL << 31));   // LME && PG
    uint64_t want_efer = lma ? (efer | (1ULL << 10)) : (efer & ~(1ULL << 10));
    if (want_efer != efer) vmwrite(VMCS_GUEST_IA32_EFER, want_efer);
    uint64_t entry = vmread(VMCS_CTRL_ENTRY);
    uint64_t want_entry = lma ? (entry | ENTRY_IA32E_MODE_GUEST)
                              : (entry & ~ENTRY_IA32E_MODE_GUEST);
    if (want_entry != entry) vmwrite(VMCS_CTRL_ENTRY, want_entry);
}

int vmx_handle_exit(VmxFrame *f) {
    uint32_t reason_field = (uint32_t)vmread(VMCS_RO_EXIT_REASON);
    uint32_t reason = reason_field & 0xFFFFU;
    if (reason_field & 0x80000000U) {
        kprintf("[VMX] FATAL: VM-entry failure reason=%u instr_err=%lu RIP=0x%lx\n",
                reason, (uint64_t)(uint32_t)vmread(VMCS_RO_VM_INSTRUCTION_ERROR),
                vmread(VMCS_GUEST_RIP));
        dump_entry_failure();
        return 1;
    }
    sync_guest_mode();

    switch (reason) {
    case EXIT_REASON_EXCEPTION_NMI: {
        uint32_t info = (uint32_t)vmread(VMCS_RO_EXIT_INTR_INFO);
        uint32_t vector = info & INTR_INFO_VECTOR_MASK;
        uint32_t type = (info >> INTR_INFO_TYPE_SHIFT) & 7U;
        bool has_err = (info & INTR_INFO_ERROR_VALID) != 0;
        uint32_t err = (uint32_t)vmread(VMCS_RO_EXIT_INTR_ERROR);

        kprintf("[VMX] EXC vec=%u type=%u err=0x%x RIP=0x%lx RSP=0x%lx qual=0x%lx CPL=%u\n",
                vector, type, err, vmread(VMCS_GUEST_RIP), vmread(VMCS_GUEST_RSP),
                vmread(VMCS_RO_EXIT_QUALIFICATION), guest_cpl());
#if VMX_DEBUG_INTERCEPT_ALL
        {
            uint64_t gcr3 = vmread(VMCS_GUEST_CR3);
            uint8_t ibytes[16];
            uint64_t sq[4] = {0, 0, 0, 0};
            bool ok_i = guest_read_gva(gcr3, vmread(VMCS_GUEST_RIP), ibytes, sizeof(ibytes));
            bool ok_s = guest_read_gva(gcr3, vmread(VMCS_GUEST_RSP), sq, sizeof(sq));
            kprintf("[VMX] EXC CR3=0x%lx GDTR=0x%lx/0x%lx IDTR=0x%lx/0x%lx bytes@RIP(%s)=",
                    gcr3, vmread(VMCS_GUEST_GDTR_BASE), vmread(VMCS_GUEST_GDTR_LIMIT),
                    vmread(VMCS_GUEST_IDTR_BASE), vmread(VMCS_GUEST_IDTR_LIMIT),
                    ok_i ? "ok" : "ng");
            if (ok_i) for (unsigned i = 0; i < sizeof(ibytes); i++) kprintf(" %02x", ibytes[i]);
            kprintf(" stack(%s)=0x%lx 0x%lx 0x%lx 0x%lx\n", ok_s ? "ok" : "ng",
                    sq[0], sq[1], sq[2], sq[3]);
            kprintf("[VMX] EXC RAX=0x%lx RBX=0x%lx RCX=0x%lx RDX=0x%lx RSI=0x%lx RDI=0x%lx RBP=0x%lx\n",
                    f->rax, f->g.rbx, f->g.rcx, f->g.rdx, f->g.rsi, f->g.rdi, f->g.rbp);
        }
#endif

        if (vector == 14) {   // #PF
            uint64_t cr2 = vmread(VMCS_RO_EXIT_QUALIFICATION);
            if (guest_cpl() != 0 || cr2 >= 0x1000ULL) {
                g_pf_reinjected++;
                write_cr2(cr2);   // VMCS has no CR2 field; the guest reads the real one
                reinject_exception(14, INTR_TYPE_HW_EXCEPTION, true, err);
                return 0;
            }
            VmxFaultInfo info;
            fill_fault_info(f, &info, 14, err, cr2);
            int r = surgeon_vmx_handle_fault(&info, &f->g);
            if (r == VMX_SURGEON_HALT) return 1;
            if (r == VMX_SURGEON_PASS) {
                g_pf_reinjected++;
                write_cr2(cr2);
                reinject_exception(14, INTR_TYPE_HW_EXCEPTION, true, err);
            }
            // VMX_SURGEON_PATCHED: resume at the same RIP, the guest
            // re-executes the patched instruction bytes.
            return 0;
        }
        if (vector == 6 || vector == 0) {   // #UD / #DE
            if (guest_cpl() != 0) {
                reinject_exception(vector, INTR_TYPE_HW_EXCEPTION, false, 0);
                return 0;
            }
            VmxFaultInfo info;
            fill_fault_info(f, &info, vector, 0, 0);
            int r = surgeon_vmx_handle_fault(&info, &f->g);
            if (r == VMX_SURGEON_HALT) return 1;
            if (r == VMX_SURGEON_PASS) reinject_exception(vector, INTR_TYPE_HW_EXCEPTION, false, 0);
            return 0;
        }
        if (vector == 8) {   // #DF: nothing sane to hand back to
            kprintf("[VMX] FATAL: guest #DF at RIP=0x%lx RSP=0x%lx GDTR=0x%lx/0x%lx IDTR=0x%lx/0x%lx\n",
                    vmread(VMCS_GUEST_RIP), vmread(VMCS_GUEST_RSP),
                    vmread(VMCS_GUEST_GDTR_BASE), vmread(VMCS_GUEST_GDTR_LIMIT),
                    vmread(VMCS_GUEST_IDTR_BASE), vmread(VMCS_GUEST_IDTR_LIMIT));
            return 1;
        }
#if VMX_DEBUG_INTERCEPT_ALL
        kprintf("[VMX] DEBUG: unexpected exception vec=%u has_err=%u (reinjecting, diagnostic run)\n",
                vector, has_err ? 1U : 0U);
#endif
        if (vector == 3) reinject_software_exception(vector);
        else reinject_exception(vector, type, has_err, err);
        return 0;
    }

    case EXIT_REASON_CPUID: {
        g_cpuid_exits++;
        uint32_t leaf = (uint32_t)f->rax;
        uint32_t sub = (uint32_t)f->g.rcx;
        uint32_t a, b, c, d;
        if (leaf == 0x40000000U) {
            a = 0x40000000U;
            b = 0x676E6952U;   // "Ring"
            c = 0x72755331U;   // "1Sur"
            d = 0x6E6F6567U;   // "geon"
        } else {
            cpuid_raw(leaf, sub, &a, &b, &c, &d);
            if (leaf == 1U) c &= ~CPUID1_ECX_VMX;          // hide VMX (twin of the SVM bit)
            if (leaf == 0x80000001U) c &= ~(1U << 2);       // hide SVM, as the SVM build did
        }
        f->rax = a;
        f->g.rbx = b;
        f->g.rcx = c;
        f->g.rdx = d;
        advance_rip();
        return 0;
    }

    case EXIT_REASON_MSR_READ:
    case EXIT_REASON_MSR_WRITE: {
        g_msr_exits++;
        bool is_write = (reason == EXIT_REASON_MSR_WRITE);
        uint32_t msr = (uint32_t)f->g.rcx;
        if (msr == MSR_IA32_EFER) {
            if (!is_write) {
                uint64_t v = vmread(VMCS_GUEST_IA32_EFER);
                f->rax = (uint32_t)v;
                f->g.rdx = (uint32_t)(v >> 32);
            } else {
                uint64_t v = ((uint64_t)(uint32_t)f->g.rdx << 32) | (uint32_t)f->rax;
                // LMA is read-only status (active iff LME && CR0.PG);
                // sync_guest_mode recomputes it, so store the guest's
                // value with LMA masked out and let the sync set it.
                vmwrite(VMCS_GUEST_IA32_EFER, v & ~(1ULL << 10));
                sync_guest_mode();
            }
        } else {
            // Only EFER is bitmap-intercepted, so this is unreachable in
            // practice; mirror the SVM build's native pass-through anyway.
            if (!is_write) {
                uint64_t v = read_msr(msr);
                f->rax = (uint32_t)v;
                f->g.rdx = (uint32_t)(v >> 32);
            } else {
                uint64_t v = ((uint64_t)(uint32_t)f->g.rdx << 32) | (uint32_t)f->rax;
                write_msr(msr, v);
            }
        }
        advance_rip();
        return 0;
    }

    case EXIT_REASON_CR_ACCESS: {
        uint64_t qual = vmread(VMCS_RO_EXIT_QUALIFICATION);
        uint32_t cr   = (uint32_t)(qual & 0xFU);
        uint32_t type = (uint32_t)((qual >> 4) & 0x3U);
        uint32_t reg  = (uint32_t)((qual >> 8) & 0xFU);
        // Exit qualification access type: 0 = MOV to CR (write),
        // 1 = MOV from CR (read), 2 = CLTS, 3 = LMSW.
        if (type == 0 && (cr == 0 || cr == 4)) {   // write touching host-owned bits
            uint64_t v = frame_reg(f, reg);
            uint32_t field  = (cr == 0) ? VMCS_GUEST_CR0 : VMCS_GUEST_CR4;
            uint32_t shadow = (cr == 0) ? VMCS_CTRL_CR0_READ_SHADOW : VMCS_CTRL_CR4_READ_SHADOW;
            uint64_t mask   = (cr == 0) ? ((1ULL << 4) | (1ULL << 5)) : (1ULL << 13);
            uint64_t cur = vmread(field);
            vmwrite(shadow, v);
            vmwrite(field, (v & ~mask) | (cur & mask));
            sync_guest_mode();   // CR0.PG may have flipped the LMA state
            advance_rip();
            return 0;
        }
        if (type == 1 && (cr == 0 || cr == 4)) {   // read: answer from the read shadow
            uint32_t shadow = (cr == 0) ? VMCS_CTRL_CR0_READ_SHADOW : VMCS_CTRL_CR4_READ_SHADOW;
            frame_set_reg(f, reg, vmread(shadow));
            advance_rip();
            return 0;
        }
        kprintf("[VMX] FATAL: unhandled CR access qual=0x%lx RIP=0x%lx\n",
                qual, vmread(VMCS_GUEST_RIP));
        return 1;
    }

    case EXIT_REASON_XSETBV: {
        // XSETBV always exits in non-root operation; the kernel uses it
        // to program XCR0 during xstate setup. Emulate it: only XCR0 is
        // addressable, the value must keep the x87 bit and stay within
        // the host-supported feature mask (CPUID 0xD.0 EAX:EDX). XCR0 is
        // not part of the VMCS, so executing the write here programs the
        // physical register the guest will keep using; the HV itself is
        // built without SSE/AVX and never touches xstate.
        uint32_t idx = (uint32_t)f->g.rcx;
        uint64_t val = ((uint64_t)(uint32_t)f->g.rdx << 32) | (uint32_t)f->rax;
        uint32_t ha, hb, hc, hd;
        cpuid_raw(0xD, 0, &ha, &hb, &hc, &hd);
        uint64_t host_mask = ((uint64_t)hd << 32) | ha;
        if (idx != 0 || (val & ~host_mask) != 0 || (val & 1ULL) == 0 ||
            (((val & 0x4ULL) != 0) && ((val & 0x2ULL) == 0))) {   // AVX requires SSE
            reinject_exception(13, INTR_TYPE_HW_EXCEPTION, false, 0);
            return 0;
        }
        __asm__ volatile ("xsetbv" : : "c"(idx), "a"((uint32_t)val), "d"((uint32_t)(val >> 32)));
        advance_rip();
        return 0;
    }

    case EXIT_REASON_VMCALL: {
        // NOTE for the guest side: the original crash module issues the
        // AMD VMMCALL instruction, which does not raise this VM-exit on
        // Intel. The VMX verification guest must use VMCALL instead
        // (see PORTING.md, "guest-side trap").
        uint64_t cmd = f->rax;
        if (cmd == 0x53555247ULL) {          // "SURG": status
            f->rax = 0x4F4B5F52494E4731ULL;  // "1GNIR_OK" (same as SVM build)
            f->g.rbx = surgeon_vmx_get_heal_count();
            f->g.rcx = 1;                    // l1_cores: BSP only in this port
            f->g.rdx = surgeon_vmx_llm_is_ready() ? 1 : 0;   // llm_ready
            kprintf("[VMCALL] Status: heals=%u l1_cores=1 llm_ready=%u llm_applied=%u llm_rejected=%u pf_pass=%lu\n",
                    surgeon_vmx_get_heal_count(),
                    surgeon_vmx_llm_is_ready() ? 1U : 0U,
                    surgeon_vmx_get_llm_applied(),
                    surgeon_vmx_get_llm_rejected(), g_pf_reinjected);
        } else if (cmd == 0x53555248ULL) {   // "SURH": HUD redraw
            surgeon_vmx_redraw_hud();
            f->rax = 0;
        } else if (cmd == 0x53555249ULL) {   // "SURI": context hint at RBX (GVA)
            VmxContextHint hint;
            if (guest_read_gva(vmread(VMCS_GUEST_CR3), f->g.rbx, &hint, sizeof(hint))) {
                surgeon_vmx_set_hint(&hint);
                f->rax = 0;
            } else {
                f->rax = 1;
            }
        }
        advance_rip();
        return 0;
    }

    case EXIT_REASON_EPT_VIOLATION: {
        uint64_t qual = vmread(VMCS_RO_EXIT_QUALIFICATION);
        uint64_t gpa = vmread(VMCS_GUEST_PHYSICAL_ADDR);
        kprintf("[EPT] ISOLATION VIOLATION! GPA=0x%016lx qual=0x%lx RIP=0x%016lx CPL=%u\n",
                gpa, qual, vmread(VMCS_GUEST_RIP), guest_cpl());
        return 1;
    }

    case EXIT_REASON_HLT:
        advance_rip();   // not enabled in the control fields; stay safe
        return 0;

    case EXIT_REASON_TRIPLE_FAULT:
        kprintf("[VMX] FATAL: triple fault at RIP=0x%lx\n", vmread(VMCS_GUEST_RIP));
        return 1;

    default:
        kprintf("[VMX] Unhandled VM-exit reason=%u RIP=0x%016lx\n",
                reason, vmread(VMCS_GUEST_RIP));
        return 1;
    }
}

void vmx_resume_failed(void) {
    kprintf("[VMX] FATAL: VMRESUME failed, instr_err=%lu\n",
            (uint64_t)(uint32_t)vmread(VMCS_RO_VM_INSTRUCTION_ERROR));
    for (;;) __asm__ volatile ("hlt");
}

// ---------------------------------------------------------------------------
// Entry point: VMXON -> VMCS -> VMLAUNCH -> exit loop (in the asm stub)
// ---------------------------------------------------------------------------

void vmx_run_guest(uint64_t entry_rip, uint64_t boot_params_pa,
                   uint64_t guest_cr3, uint64_t guest_gdtr_base,
                   uint32_t guest_gdtr_limit, uint64_t guest_rsp,
                   uint64_t eptp) {
    if (!vmx_available()) return;

    // CR0/CR4 must satisfy the FIXED0/FIXED1 constraints while VMX is on.
    uint64_t cr0 = (read_cr0() | read_msr(MSR_IA32_VMX_CR0_FIXED0)) & read_msr(MSR_IA32_VMX_CR0_FIXED1);
    write_cr0(cr0);
    uint64_t cr4 = (read_cr4() | read_msr(MSR_IA32_VMX_CR4_FIXED0)) & read_msr(MSR_IA32_VMX_CR4_FIXED1);
    write_cr4(cr4 | CR4_VMXE);

    // The HV emulates the guest's XSETBV, which means executing XSETBV
    // in root mode -- and that is only legal with CR4.OSXSAVE set in the
    // HV's own CR4 (the boot CR4 does not set it). Without it the first
    // guest XSETBV faults inside the handler and resets the machine.
    // OSFXSR/OSXMMEXCPT go with it. CPUID 1 ECX bit 26 = XSAVE present.
    {
        uint32_t a, b, c, d;
        cpuid_raw(1, 0, &a, &b, &c, &d);
        if (c & (1U << 26)) {
            uint64_t hcr4 = read_cr4() | (1ULL << 9) | (1ULL << 10) | (1ULL << 18);
            write_cr4(hcr4 & read_msr(MSR_IA32_VMX_CR4_FIXED1));
        }
    }

    uint32_t rev_id = (uint32_t)(read_msr(MSR_IA32_VMX_BASIC) & 0x7FFFFFFFULL);
    hv_memset(g_vmxon_region, 0, sizeof(g_vmxon_region));
    *(uint32_t *)g_vmxon_region = rev_id;
    if (!vmx_vmxon((uint64_t)(uintptr_t)g_vmxon_region)) {
        kprintf("[VMX] FATAL: VMXON failed!\n");
        return;
    }
    kprintf("[VMX] VMXON ok (rev=%u)\n", rev_id);

    hv_memset(g_vmcs_region, 0, sizeof(g_vmcs_region));
    *(uint32_t *)g_vmcs_region = rev_id;
    uint64_t vmcs_pa = (uint64_t)(uintptr_t)g_vmcs_region;
    if (!vmx_vmclear(vmcs_pa) || !vmx_vmptrld(vmcs_pa)) {
        kprintf("[VMX] FATAL: VMCLEAR/VMPTRLD failed!\n");
        return;
    }

    msr_bitmap_set_efer();
    setup_vmcs(entry_rip, guest_cr3, guest_gdtr_base, guest_gdtr_limit, guest_rsp, eptp);

    VmxFrame frame;
    hv_memset(&frame, 0, sizeof(frame));
    frame.g.rsi = boot_params_pa;

    kprintf("[VMX] Entering VMLAUNCH -> Linux startup_64 @ RIP=0x%lx RSI=0x%lx CR3=0x%lx\n",
            entry_rip, boot_params_pa, guest_cr3);
    int rc = vmx_run(&frame);
    if (rc < 0) {
        kprintf("[VMX] FATAL: VMLAUNCH failed, instr_err=%lu\n",
                (uint64_t)(uint32_t)vmread(VMCS_RO_VM_INSTRUCTION_ERROR));
        return;
    }
    kprintf("[VMX] Hypervisor halted cleanly (heals=%lu pf_pass=%lu cpuid=%lu msr=%lu).\n",
            (uint64_t)surgeon_vmx_get_heal_count(), g_pf_reinjected, g_cpuid_exits, g_msr_exits);
}
