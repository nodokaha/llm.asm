#pragma once
#include "types.h"

// ---------------------------------------------------------------------------
// Intel VMX definitions for the Ring -1 Kernel Surgeon port (Stage 1).
// Counterpart of the original hv/svm.h: where SVM exposes a memory-resident
// VMCB, VMX exposes the VMCS only through VMREAD/VMWRITE, so this header is
// mostly field encodings plus small access helpers (implemented in vmx.c).
// ---------------------------------------------------------------------------

// VMX capability / control MSRs
#define MSR_IA32_FEATURE_CONTROL   0x0000003AU
#define MSR_IA32_VMX_BASIC         0x00000480U
#define MSR_IA32_VMX_PINBASED_CTLS 0x00000481U
#define MSR_IA32_VMX_PROCBASED_CTLS 0x00000482U
#define MSR_IA32_VMX_EXIT_CTLS     0x00000483U
#define MSR_IA32_VMX_ENTRY_CTLS    0x00000484U
#define MSR_IA32_VMX_MISC          0x00000485U
#define MSR_IA32_VMX_CR0_FIXED0    0x00000486U
#define MSR_IA32_VMX_CR0_FIXED1    0x00000487U
#define MSR_IA32_VMX_CR4_FIXED0    0x00000488U
#define MSR_IA32_VMX_CR4_FIXED1    0x00000489U
#define MSR_IA32_VMX_PROCBASED_CTLS2 0x0000048BU
#define MSR_IA32_VMX_EPT_VPID_CAP  0x0000048CU
#define MSR_IA32_VMX_TRUE_PINBASED_CTLS   0x0000048DU
#define MSR_IA32_VMX_TRUE_PROCBASED_CTLS  0x0000048EU
#define MSR_IA32_VMX_TRUE_EXIT_CTLS       0x0000048FU
#define MSR_IA32_VMX_TRUE_ENTRY_CTLS      0x00000490U

#define MSR_IA32_EFER              0xC0000080U

#define FEATURE_CONTROL_LOCK       (1ULL << 0)
#define FEATURE_CONTROL_VMXON_OUTSIDE_SMX (1ULL << 2)

#define CR4_VMXE                   (1ULL << 13)

// CPUID.1:ECX feature bits we care about
#define CPUID1_ECX_VMX             (1U << 5)

// ---------------------------------------------------------------------------
// VMCS field encodings (Intel SDM Vol. 3, Appendix B)
// ---------------------------------------------------------------------------

// 16-bit guest-state fields
#define VMCS_GUEST_ES_SEL          0x00000800U
#define VMCS_GUEST_CS_SEL          0x00000802U
#define VMCS_GUEST_SS_SEL          0x00000804U
#define VMCS_GUEST_DS_SEL          0x00000806U
#define VMCS_GUEST_FS_SEL          0x00000808U
#define VMCS_GUEST_GS_SEL          0x0000080AU
#define VMCS_GUEST_LDTR_SEL        0x0000080CU
#define VMCS_GUEST_TR_SEL          0x0000080EU
#define VMCS_GUEST_INTR_STATUS     0x00000810U
#define VMCS_GUEST_PML_INDEX       0x00000812U
// 16-bit host-state fields
#define VMCS_HOST_ES_SEL           0x00000C00U
#define VMCS_HOST_CS_SEL           0x00000C02U
#define VMCS_HOST_SS_SEL           0x00000C04U
#define VMCS_HOST_DS_SEL           0x00000C06U
#define VMCS_HOST_FS_SEL           0x00000C08U
#define VMCS_HOST_GS_SEL           0x00000C0AU
#define VMCS_HOST_TR_SEL           0x00000C0CU
// 16-bit control fields
#define VMCS_CTRL_VPID             0x00000000U
#define VMCS_CTRL_POSTED_INTR_NOTIF_VECTOR 0x00000002U
#define VMCS_CTRL_EPTP_INDEX       0x00000004U

// 64-bit control fields
#define VMCS_CTRL_IO_BITMAP_A      0x00002000U
#define VMCS_CTRL_IO_BITMAP_B      0x00002002U
#define VMCS_CTRL_MSR_BITMAP       0x00002004U
#define VMCS_CTRL_EXIT_MSR_STORE_ADDR 0x00002006U
#define VMCS_CTRL_EXIT_MSR_LOAD_ADDR  0x00002008U
#define VMCS_CTRL_ENTRY_MSR_LOAD_ADDR 0x0000200AU
#define VMCS_CTRL_EXECUTIVE_VMCS_PTR  0x0000200CU
#define VMCS_CTRL_TSC_OFFSET       0x00002010U
#define VMCS_CTRL_VAPIC_ADDR       0x00002012U
#define VMCS_CTRL_APIC_ACCESS_ADDR 0x00002014U
#define VMCS_CTRL_POSTED_INTR_DESC_ADDR 0x00002016U
#define VMCS_CTRL_VMFUNC_CTLS      0x00002018U
#define VMCS_CTRL_EPTP             0x0000201AU
#define VMCS_CTRL_EOI_EXIT_BITMAP0 0x0000201CU
#define VMCS_CTRL_EOI_EXIT_BITMAP1 0x0000201EU
#define VMCS_CTRL_EOI_EXIT_BITMAP2 0x00002020U
#define VMCS_CTRL_EOI_EXIT_BITMAP3 0x00002022U
#define VMCS_CTRL_EPTP_LIST_ADDR   0x00002024U
#define VMCS_CTRL_VMREAD_BITMAP_ADDR 0x00002026U
#define VMCS_CTRL_VMWRITE_BITMAP_ADDR 0x00002028U
#define VMCS_CTRL_VIRT_EXC_INFO_ADDR  0x0000202AU
#define VMCS_CTRL_XSS_EXITING_BITMAP  0x0000202CU
#define VMCS_CTRL_ENCLS_EXITING_BITMAP 0x0000202EU
#define VMCS_CTRL_TSC_MULTIPLIER   0x00002032U
// 64-bit read-only fields
#define VMCS_GUEST_PHYSICAL_ADDR   0x00002400U
// 64-bit guest-state fields
#define VMCS_GUEST_VMCS_LINK_PTR   0x00002800U
#define VMCS_GUEST_IA32_DEBUGCTL   0x00002802U
#define VMCS_GUEST_IA32_PAT        0x00002804U
#define VMCS_GUEST_IA32_EFER       0x00002806U
#define VMCS_GUEST_IA32_PERF_GLOBAL_CTRL 0x00002808U
#define VMCS_GUEST_PDPTE0          0x0000280AU
#define VMCS_GUEST_PDPTE1          0x0000280CU
#define VMCS_GUEST_PDPTE2          0x0000280EU
#define VMCS_GUEST_PDPTE3          0x00002810U
#define VMCS_GUEST_IA32_BNDCFGS    0x00002812U
#define VMCS_GUEST_IA32_RTIT_CTL   0x00002814U
#define VMCS_GUEST_IA32_PKRS       0x00002818U
// 64-bit host-state fields
#define VMCS_HOST_IA32_PAT         0x00002C00U
#define VMCS_HOST_IA32_EFER        0x00002C02U
#define VMCS_HOST_IA32_PERF_GLOBAL_CTRL 0x00002C04U
#define VMCS_HOST_IA32_PKRS        0x00002C06U

// 32-bit control fields
#define VMCS_CTRL_PIN_BASED        0x00004000U
#define VMCS_CTRL_PROC_BASED       0x00004002U
#define VMCS_CTRL_EXCEPTION_BITMAP 0x00004004U
#define VMCS_CTRL_PF_ERROR_MASK    0x00004006U
#define VMCS_CTRL_PF_ERROR_MATCH   0x00004008U
#define VMCS_CTRL_CR3_TARGET_COUNT 0x0000400AU
#define VMCS_CTRL_EXIT             0x0000400CU
#define VMCS_CTRL_EXIT_MSR_STORE_COUNT 0x0000400EU
#define VMCS_CTRL_EXIT_MSR_LOAD_COUNT  0x00004010U
#define VMCS_CTRL_ENTRY            0x00004012U
#define VMCS_CTRL_ENTRY_MSR_LOAD_COUNT 0x00004014U
#define VMCS_CTRL_ENTRY_INTR_INFO  0x00004016U
#define VMCS_CTRL_ENTRY_EXCEPTION_ERROR 0x00004018U
#define VMCS_CTRL_ENTRY_INSTR_LEN  0x0000401AU
#define VMCS_CTRL_TPR_THRESHOLD    0x0000401CU
#define VMCS_CTRL_PROC_BASED2      0x0000401EU
#define VMCS_CTRL_PLE_GAP          0x00004020U
#define VMCS_CTRL_PLE_WINDOW       0x00004022U
// 32-bit read-only fields
#define VMCS_RO_VM_INSTRUCTION_ERROR 0x00004400U
#define VMCS_RO_EXIT_REASON        0x00004402U
#define VMCS_RO_EXIT_INTR_INFO     0x00004404U
#define VMCS_RO_EXIT_INTR_ERROR    0x00004406U
#define VMCS_RO_IDT_VECTORING_INFO 0x00004408U
#define VMCS_RO_IDT_VECTORING_ERROR 0x0000440AU
#define VMCS_RO_EXIT_INSTR_LEN     0x0000440CU
#define VMCS_RO_EXIT_INSTR_INFO    0x0000440EU
// 32-bit guest-state fields
#define VMCS_GUEST_ES_LIMIT        0x00004800U
#define VMCS_GUEST_CS_LIMIT        0x00004802U
#define VMCS_GUEST_SS_LIMIT        0x00004804U
#define VMCS_GUEST_DS_LIMIT        0x00004806U
#define VMCS_GUEST_FS_LIMIT        0x00004808U
#define VMCS_GUEST_GS_LIMIT        0x0000480AU
#define VMCS_GUEST_LDTR_LIMIT      0x0000480CU
#define VMCS_GUEST_TR_LIMIT        0x0000480EU
#define VMCS_GUEST_GDTR_LIMIT      0x00004810U
#define VMCS_GUEST_IDTR_LIMIT      0x00004812U
#define VMCS_GUEST_ES_ACCESS       0x00004814U
#define VMCS_GUEST_CS_ACCESS       0x00004816U
#define VMCS_GUEST_SS_ACCESS       0x00004818U
#define VMCS_GUEST_DS_ACCESS       0x0000481AU
#define VMCS_GUEST_FS_ACCESS       0x0000481CU
#define VMCS_GUEST_GS_ACCESS       0x0000481EU
#define VMCS_GUEST_LDTR_ACCESS     0x00004820U
#define VMCS_GUEST_TR_ACCESS       0x00004822U
#define VMCS_GUEST_INTR_STATE      0x00004824U
#define VMCS_GUEST_ACTIVITY_STATE  0x00004826U
#define VMCS_GUEST_INTERRUPTIBILITY 0x00004824U
#define VMCS_GUEST_SMBASE          0x00004828U
#define VMCS_GUEST_IA32_SYSENTER_CS 0x0000482AU
#define VMCS_GUEST_VMX_PREEMPTION_TIMER 0x0000482EU
// 32-bit host-state fields
#define VMCS_HOST_IA32_SYSENTER_CS 0x00004C00U

// Natural-width control fields
#define VMCS_CTRL_CR0_GUEST_HOST_MASK 0x00006000U
#define VMCS_CTRL_CR4_GUEST_HOST_MASK 0x00006002U
#define VMCS_CTRL_CR0_READ_SHADOW  0x00006004U
#define VMCS_CTRL_CR4_READ_SHADOW  0x00006006U
#define VMCS_CTRL_CR3_TARGET0      0x00006008U
#define VMCS_CTRL_CR3_TARGET1      0x0000600AU
#define VMCS_CTRL_CR3_TARGET2      0x0000600CU
#define VMCS_CTRL_CR3_TARGET3      0x0000600EU
// Natural-width read-only fields
#define VMCS_RO_EXIT_QUALIFICATION 0x00006400U
#define VMCS_RO_IO_RCX             0x00006402U
#define VMCS_RO_IO_RSI             0x00006404U
#define VMCS_RO_IO_RDI             0x00006406U
#define VMCS_RO_IO_RIP             0x00006408U
#define VMCS_RO_GUEST_LINEAR_ADDR  0x0000640AU
// Natural-width guest-state fields
#define VMCS_GUEST_CR0             0x00006800U
#define VMCS_GUEST_CR3             0x00006802U
#define VMCS_GUEST_CR4             0x00006804U
#define VMCS_GUEST_ES_BASE         0x00006806U
#define VMCS_GUEST_CS_BASE         0x00006808U
#define VMCS_GUEST_SS_BASE         0x0000680AU
#define VMCS_GUEST_DS_BASE         0x0000680CU
#define VMCS_GUEST_FS_BASE         0x0000680EU
#define VMCS_GUEST_GS_BASE         0x00006810U
#define VMCS_GUEST_LDTR_BASE       0x00006812U
#define VMCS_GUEST_TR_BASE         0x00006814U
#define VMCS_GUEST_GDTR_BASE       0x00006816U
#define VMCS_GUEST_IDTR_BASE       0x00006818U
#define VMCS_GUEST_DR7             0x0000681AU
#define VMCS_GUEST_RSP             0x0000681CU
#define VMCS_GUEST_RIP             0x0000681EU
#define VMCS_GUEST_RFLAGS          0x00006820U
#define VMCS_GUEST_PENDING_DBG_EXCEPTIONS 0x00006822U
#define VMCS_GUEST_IA32_SYSENTER_ESP 0x00006824U
#define VMCS_GUEST_IA32_SYSENTER_EIP 0x00006826U
#define VMCS_GUEST_IA32_S_CET      0x00006828U
#define VMCS_GUEST_SSP             0x0000682AU
#define VMCS_GUEST_IA32_INTR_SSP_TABLE_ADDR 0x0000682CU
// Natural-width host-state fields
#define VMCS_HOST_CR0              0x00006C00U
#define VMCS_HOST_CR3              0x00006C02U
#define VMCS_HOST_CR4              0x00006C04U
#define VMCS_HOST_FS_BASE          0x00006C06U
#define VMCS_HOST_GS_BASE          0x00006C08U
#define VMCS_HOST_TR_BASE          0x00006C0AU
#define VMCS_HOST_GDTR_BASE        0x00006C0CU
#define VMCS_HOST_IDTR_BASE        0x00006C0EU
#define VMCS_HOST_IA32_SYSENTER_ESP 0x00006C10U
#define VMCS_HOST_IA32_SYSENTER_EIP 0x00006C12U
#define VMCS_HOST_RSP              0x00006C14U
#define VMCS_HOST_RIP              0x00006C16U
#define VMCS_HOST_IA32_S_CET       0x00006C18U
#define VMCS_HOST_SSP              0x00006C1AU
#define VMCS_HOST_IA32_INTR_SSP_TABLE_ADDR 0x00006C1CU

// ---------------------------------------------------------------------------
// Control-field bits used in Stage 1
// ---------------------------------------------------------------------------

// Primary processor-based controls
#define PROC_ACTIVATE_SECONDARY    (1ULL << 31)
#define PROC_USE_MSR_BITMAPS       (1ULL << 28)
#define PROC_CR3_LOAD_EXITING      (1ULL << 15)
#define PROC_CR3_STORE_EXITING     (1ULL << 14)
#define PROC_MOV_DR_EXITING        (1ULL << 23)
#define PROC_UNCOND_IO_EXITING     (1ULL << 24)
#define PROC_USE_IO_BITMAPS        (1ULL << 25)
#define PROC_RDTSC_EXITING         (1ULL << 12)
#define PROC_HLT_EXITING           (1ULL << 7)

// Secondary processor-based controls
#define PROC2_ENABLE_EPT           (1ULL << 1)
#define PROC2_ENABLE_VPID          (1ULL << 5)
#define PROC2_ENABLE_UNRESTRICTED_GUEST (1ULL << 7)
#define PROC2_RDTSCP               (1ULL << 3)
#define PROC2_ENABLE_INVPCID       (1ULL << 12)
#define PROC2_ENABLE_XSAVES_XRSTORS (1ULL << 20)

// VM-exit controls
#define EXIT_SAVE_IA32_EFER        (1ULL << 20)
#define EXIT_LOAD_IA32_EFER        (1ULL << 21)
#define EXIT_HOST_ADDR_SPACE_SIZE  (1ULL << 9)
#define EXIT_SAVE_IA32_PAT         (1ULL << 18)
#define EXIT_LOAD_IA32_PAT         (1ULL << 19)

// VM-entry controls
#define ENTRY_LOAD_IA32_EFER       (1ULL << 15)
#define ENTRY_LOAD_IA32_PAT        (1ULL << 14)
#define ENTRY_IA32E_MODE_GUEST     (1ULL << 9)

// Exception bitmap bits (same numbering as vectors)
#define EXC_BITMAP_DE              (1U << 0)
#define EXC_BITMAP_UD              (1U << 6)
#define EXC_BITMAP_DF              (1U << 8)
#define EXC_BITMAP_PF              (1U << 14)

// VM-exit reasons (basic)
#define EXIT_REASON_EXCEPTION_NMI  0
#define EXIT_REASON_TRIPLE_FAULT   2
#define EXIT_REASON_CPUID          10
#define EXIT_REASON_HLT            12
#define EXIT_REASON_INVLPG         14
#define EXIT_REASON_RDTSC          16
#define EXIT_REASON_VMCALL         18
#define EXIT_REASON_CR_ACCESS      28
#define EXIT_REASON_MSR_READ       31
#define EXIT_REASON_MSR_WRITE      32
#define EXIT_REASON_EPT_VIOLATION  48
#define EXIT_REASON_EPT_MISCONFIG  49
#define EXIT_REASON_XSETBV         55

// VM-entry interruption information (also IDT-vectoring / exit interruption
// information share this layout)
#define INTR_INFO_VECTOR_MASK      0xFFU
#define INTR_INFO_TYPE_SHIFT       8
// VM-entry interruption types. NOTE: on this nested-KVM host the CPU
// reports hardware-exception exits (e.g. #PF) with type 3 in the exit
// interruption-information field, and VM entry REJECTS type 2 for a
// reinjected #PF (VM-instruction error 7) while accepting type 3 --
// observed empirically on the verification laptop (2026-12-01). The
// values below therefore match the environment, not the SDM table:
// NMI is unused here, HW exception = 3 as reported/accepted.
#define INTR_TYPE_EXTERNAL         0U
#define INTR_TYPE_NMI              1U
#define INTR_TYPE_HW_EXCEPTION     3U
#define INTR_TYPE_SW_EXCEPTION     5U
#define INTR_INFO_ERROR_VALID      (1U << 11)
#define INTR_INFO_VALID            (1U << 31)

// Guest segment access-rights (VMCS format): bit layout differs from the
// SVM VMCB attrib field, so conversion happens when guest state is loaded.
//   bits 0-3: type, bit 4: S, bits 5-6: DPL, bit 7: P,
//   bit 12: AVL, bit 13: L, bit 14: D/B, bit 15: G, bit 16: unusable.
#define SEG_ACCESS_UNUSABLE        (1U << 16)

// ---------------------------------------------------------------------------
// EPT (counterpart of AMD NPT in hv/npt.c)
// ---------------------------------------------------------------------------

#define EPT_R                      (1ULL << 0)
#define EPT_W                      (1ULL << 1)
#define EPT_X                      (1ULL << 2)
#define EPT_MT_SHIFT               3
#define EPT_MT_UC                  0ULL
#define EPT_MT_WB                  6ULL
#define EPT_IGNORE_PAT             (1ULL << 6)
#define EPT_LARGE_PAGE             (1ULL << 7)
#define EPT_ACCESSED               (1ULL << 8)
#define EPT_DIRTY                  (1ULL << 9)

// EPTP: PML4 physical address | memory type WB | page-walk length (4 levels
// -> value 3) in bits 3-5.
#define EPTP_WB                    (6ULL << 0)
#define EPTP_WALK_LEN_4            (3ULL << 3)

// ---------------------------------------------------------------------------
// Guest register block: VMCS does not hold GPRs, so the VM-exit assembly
// stub saves/restores them in this struct (same layout as the original
// GuestRegs so surgeon.c can be reused unchanged).
// ---------------------------------------------------------------------------

typedef struct {
    uint64_t rbx;
    uint64_t rcx;
    uint64_t rdx;
    uint64_t rsi;
    uint64_t rdi;
    uint64_t rbp;
    uint64_t r8;
    uint64_t r9;
    uint64_t r10;
    uint64_t r11;
    uint64_t r12;
    uint64_t r13;
    uint64_t r14;
    uint64_t r15;
} GuestRegs;

// Register frame exchanged with the VM-exit assembly stub. The memory layout
// is fixed by hv/vmx_asm.asm: GuestRegs (rbx..r15) first, then rax, which
// SVM kept inside the VMCB but VMX leaves to the host stub.
typedef struct {
    GuestRegs g;
    uint64_t  rax;
} VmxFrame;

// Implemented in vmx.c / vmx_asm.asm
bool vmx_available(void);
// VMXON, VMCS setup and the VM-exit loop for one Linux guest (scalar form of
// LinuxGuestInit plus the EPTP from ept_init). Returns only when the guest
// is halted (fatal exit, EPT isolation violation, HALT_FOR_DUMP later on).
void vmx_run_guest(uint64_t entry_rip, uint64_t boot_params_pa,
                   uint64_t guest_cr3, uint64_t guest_gdtr_base,
                   uint32_t guest_gdtr_limit, uint64_t guest_rsp,
                   uint64_t eptp);
// Assembly entry points (hv/vmx_asm.asm).
int  vmx_run(VmxFrame *initial_frame);  // 0 = guest halted by handler, -1 = VMLAUNCH failed
extern void vmx_exit_entry(void);       // VMCS HOST_RIP target

// EPT & guest memory helpers (ept.c) -- signatures mirror npt.c helpers,
// except that ept_init returns the EPTP value (table address + WB +
// walk length), ready for VMCS_CTRL_EPTP.
uint64_t ept_init(uint64_t fb_addr, uint64_t fb_size);
void ept_invalidate(uint64_t eptp);
void host_ensure_mapped(uint64_t phys_addr, uint64_t size);
bool guest_gva_to_gpa(uint64_t guest_cr3, uint64_t gva, uint64_t *gpa_out);
bool guest_read_gva(uint64_t guest_cr3, uint64_t gva, void *dst, size_t len);
bool guest_write_gva(uint64_t guest_cr3, uint64_t gva, const void *src, size_t len);

// x86-64 instruction length decoder (shared with the original tree).
int x86_decode_len(const uint8_t *code, int max_len);

// ---------------------------------------------------------------------------
// Surgeon (hv/surgeon_vmx.c): deterministic oracle/fallback + gated LLM
//
// Everything the surgeon needs about a fault, gathered by vmx.c from the
// VMCS and the VM-exit frame (the surgeon itself never touches VMREAD).
// ---------------------------------------------------------------------------

typedef struct {
    uint32_t vector;        // 14 (#PF), 6 (#UD) or 0 (#DE)
    uint64_t error_code;
    uint64_t cr2;           // #PF fault address (exit qualification)
    uint64_t rip_gva;
    uint64_t guest_cr3;
    uint64_t rsp;
    uint64_t rax;
    uint64_t rflags;
    uint32_t cpl;
} VmxFaultInfo;

// Return values of surgeon_vmx_handle_fault().
#define VMX_SURGEON_PASS    0   // re-inject the exception into the guest
#define VMX_SURGEON_PATCHED 1   // patch applied+verified: resume at same RIP
#define VMX_SURGEON_HALT    2   // unsafe state: halt the guest

// Context hint from the guest crash module, layout-identical to
// R1ContextHint in svm.h (packed, 368 bytes, magic "R1HT"). A separate
// typedef because svm.h and vmx.h must never be included together
// (both define GuestRegs).
typedef struct __attribute__((packed)) {
    uint32_t magic;        // 0x52314854 ("R1HT")
    uint32_t lock_held;
    uint32_t irq_ctx;
    uint32_t side_effect;
    uint32_t extable;
    uint32_t bug_warn;
    uint32_t stack_ok;
    uint32_t obs_complete;
    char     sym[48];
    char     contract[192];
    char     log_tail[96];
} VmxContextHint;

int      surgeon_vmx_handle_fault(const VmxFaultInfo *info, GuestRegs *regs);
uint32_t surgeon_vmx_get_heal_count(void);
// LLM integration (Stage 2 HV): init probes the NVDIMM .r1m window and
// returns false (deterministic fallback) when no model is present.
bool     surgeon_vmx_llm_init(void);
bool     surgeon_vmx_llm_is_ready(void);
uint32_t surgeon_vmx_get_llm_applied(void);
uint32_t surgeon_vmx_get_llm_rejected(void);
void     surgeon_vmx_set_hint(const VmxContextHint *hint);
void     surgeon_vmx_redraw_hud(void);
