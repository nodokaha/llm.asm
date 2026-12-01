// ============================================================================
// hv/surgeon_vmx.c — Stage 1 deterministic surgeon for the Intel VMX port
//
// The VMX counterpart of the Stage 1 path described in ARCHITECTURE.md
// ("surgeon_decide_patch() deterministically, exact-length NOP sled
// verified by x86_decode_len()"). The shipped hv/surgeon.c does NOT
// contain that function: it is the Stage 3 pipeline, hard-wired to the
// VMCB register model, the LLM engine, SMP dispatch and XSAVE state, and
// without a model it decides HALT_FOR_DUMP for everything. Porting it
// wholesale would drag all of Stage 2/3 into Stage 1, so this file is a
// fresh, small implementation of the same guest-visible contract:
//
//   * Called only for CPL-0 #PF (CR2 < 0x1000), #UD and #DE — the caller
//     in vmx.c has already re-injected everything else.
//   * Reads the faulting instruction through the guest page tables,
//     decodes its exact length, writes the patch through the same walk
//     (host-side writes land directly in guest physical RAM, so guest
//     CR0.WP and read-only .text PTEs do not block them, exactly like
//     the SVM build), verifies the patch by reading it back, and asks
//     for a plain VMRESUME at the same RIP: the guest re-executes the
//     patched bytes and continues.
//
// Deterministic decision table (no LLM, no heuristics beyond this):
//   #PF  -> exact-length NOP sled over the faulting instruction
//   #UD  -> NOP sled, but only for ud2 (0F 0B); any other CPL-0 #UD is
//           passed to Linux untouched
//   #DE  -> only for DIV/IDIV (F6/F7 with ModRM reg 6/7): 31 C0
//           (xor eax,eax) + NOP padding to the exact length. A pure NOP
//           sled would leave the numerator in RAX, but the crash
//           module's contract for this scenario is quotient = 0
//           ("SURVIVED #DE ... quotient=%u (expected 0)"), so the
//           deterministic patch must zero the quotient register.
//   hint with extable=1 -> PASS_TO_LINUX (the guest's own _ASM_EXTABLE
//           fixup owns that fault; the original pipeline passes these
//           through as well)
//   undecodable instruction / untranslatable RIP / failed write or
//   verify -> PASS_TO_LINUX for decode/translate failures (nothing was
//           touched), HALT for write/verify failures (state is unsure)
//
// The early-boot futex cmpxchg probe guard is copied from surgeon.c:
// a #PF at CR2=0 on F0/3E 0F B1 with no context hint active is Linux
// probing, not a crash, and is passed through silently.
// ============================================================================
#include "vmx.h"
#include "fb.h"

static uint32_t g_event_count = 0;
static uint32_t g_heal_count  = 0;
static bool     g_hint_active = false;
static VmxContextHint g_hint;

typedef struct {
    bool     valid;
    uint32_t event_num;
    char     fault_name[32];
    uint32_t cpl;
    uint64_t cr2;
    uint64_t rip_gva;
    uint64_t rip_gpa;
    uint8_t  orig_bytes[16];
    uint8_t  insn_len;
    uint8_t  patch_bytes[16];
    uint8_t  patch_len;
    char     action[24];
    char     diagnosis[160];
} LastVerdict;

static LastVerdict g_last;

uint32_t surgeon_vmx_get_heal_count(void) {
    return g_heal_count;
}

void surgeon_vmx_set_hint(const VmxContextHint *hint) {
    if (hint && hint->magic == 0x52314854U) {   // "R1HT", same as SVM build
        hv_memcpy(&g_hint, hint, sizeof(g_hint));
        g_hint_active = true;
    } else {
        g_hint_active = false;
    }
}

void surgeon_vmx_redraw_hud(void) {
    if (!g_last.valid) return;
    fb_draw_ai_verdict_hud(
        g_last.event_num, g_last.fault_name, g_last.cpl, g_last.cr2,
        g_last.rip_gva, g_last.rip_gpa, g_last.orig_bytes, g_last.insn_len,
        g_last.patch_bytes, g_last.patch_len, g_last.action, g_last.diagnosis,
        1, 0, 0);   // n_cores = 1 (BSP only), no LLM elapsed/tokens
}

// Decide the patch bytes for a decoded faulting instruction.
// Returns patch length (>0) to apply, or 0 to pass the fault to Linux.
static int decide_patch(uint32_t vector, const uint8_t *orig, int ilen, uint8_t *patch) {
    for (int i = 0; i < ilen; i++) patch[i] = 0x90;   // default: NOP sled

    if (vector == 14) {          // #PF: skip the faulting access entirely
        return ilen;
    }
    if (vector == 6) {           // #UD: only ud2 is a healable trap
        if (ilen == 2 && orig[0] == 0x0F && orig[1] == 0x0B) return ilen;
        return 0;
    }
    if (vector == 0) {           // #DE: only DIV/IDIV, quotient must become 0
        // Skip legacy prefixes and an optional REX to find F6/F7 + ModRM.
        int pos = 0;
        while (pos < ilen) {
            uint8_t b = orig[pos];
            if (b == 0x66 || b == 0x67 || b == 0xF0 || b == 0xF2 || b == 0xF3 ||
                b == 0x2E || b == 0x36 || b == 0x3E || b == 0x26 ||
                b == 0x64 || b == 0x65) { pos++; continue; }
            break;
        }
        if (pos < ilen && (orig[pos] & 0xF0) == 0x40) pos++;   // REX
        if (pos + 1 < ilen && (orig[pos] == 0xF6 || orig[pos] == 0xF7)) {
            uint8_t reg = (orig[pos + 1] >> 3) & 7;
            if (reg == 6 || reg == 7) {                        // /6 DIV, /7 IDIV
                if (ilen < 2) return 0;
                patch[0] = 0x31;                               // xor eax,eax
                patch[1] = 0xC0;
                return ilen;                                   // rest stays NOP
            }
        }
        return 0;
    }
    return 0;
}

int surgeon_vmx_handle_fault(const VmxFaultInfo *info, GuestRegs *regs) {
    uint64_t rip_gpa = 0;
    if (!guest_gva_to_gpa(info->guest_cr3, info->rip_gva, &rip_gpa)) {
        kprintf("[SURGEON-VMX] Cannot translate RIP GVA 0x%016lx\n", info->rip_gva);
        return VMX_SURGEON_PASS;
    }
    uint8_t orig_bytes[16];
    hv_memset(orig_bytes, 0, sizeof(orig_bytes));
    if (!guest_read_gva(info->guest_cr3, info->rip_gva, orig_bytes, 15)) {
        if (!guest_read_gva(info->guest_cr3, info->rip_gva, orig_bytes, 2)) {
            return VMX_SURGEON_PASS;
        }
    }
    // Consume a pending context hint, like surgeon.c does.
    VmxContextHint hint;
    bool have_hint = g_hint_active;
    if (have_hint) {
        hv_memcpy(&hint, &g_hint, sizeof(hint));
        g_hint_active = false;
    } else {
        hv_memset(&hint, 0, sizeof(hint));
    }

    // Linux's own exception-table fixup owns extable-covered faults.
    if (have_hint && hint.extable) {
        kprintf("[SURGEON-VMX] extable hint (%s) — passing to Linux fixup\n", hint.sym);
        return VMX_SURGEON_PASS;
    }

    // Early-boot futex cmpxchg probe: not a crash, pass silently.
    if (!have_hint && info->vector == 14 && info->cr2 == 0 &&
        (orig_bytes[0] == 0x3E || orig_bytes[0] == 0xF0) &&
        orig_bytes[1] == 0x0F && orig_bytes[2] == 0xB1) {
        return VMX_SURGEON_PASS;
    }

    int ilen = x86_decode_len(orig_bytes, 15);
    if (ilen <= 0 || ilen > 15) return VMX_SURGEON_PASS;

    uint8_t patch_bytes[16];
    hv_memset(patch_bytes, 0, sizeof(patch_bytes));
    int plen = decide_patch(info->vector, orig_bytes, ilen, patch_bytes);
    if (plen <= 0) {
        kprintf("[SURGEON-VMX] vec=%u at RIP 0x%016lx is not a healable pattern — passing to Linux\n",
                info->vector, info->rip_gva);
        return VMX_SURGEON_PASS;
    }

    g_event_count++;
    const char *fname = (info->vector == 14) ? "#PF (PAGE FAULT)" :
                        (info->vector == 0)  ? "#DE (DIV BY ZERO)" :
                        (info->vector == 6)  ? "#UD (INVALID OP)" : "#EXCP";

    char hex_orig[64];
    size_t hpos = 0;
    for (int i = 0; i < ilen && hpos + 4 < sizeof(hex_orig); i++) {
        hpos += (size_t)hv_snprintf(hex_orig + hpos, sizeof(hex_orig) - hpos,
                                    "%s%02x", i ? " " : "", orig_bytes[i]);
    }

    kprintf("\n====================================================================\n");
    kprintf("[RING -1 SURGEON-VMX] INTERCEPT #%u: %s (vec=%u cpl=%u cr2=0x%lx)\n",
            g_event_count, fname, info->vector, info->cpl, info->cr2);
    kprintf("[RING -1 SURGEON-VMX] RIP_GVA=0x%016lx RIP_GPA=0x%016lx ORIG(%dB)=%s RAX=0x%lx RBX=0x%lx RCX=0x%lx RDX=0x%lx\n",
            info->rip_gva, rip_gpa, ilen, hex_orig,
            info->rax, regs->rbx, regs->rcx, regs->rdx);
    if (have_hint) {
        kprintf("[RING -1 SURGEON-VMX] HINT: %s — %s\n", hint.sym, hint.contract);
    }
    fb_draw_thinking_hud(g_event_count, fname, info->rip_gva, orig_bytes,
                         (uint8_t)ilen, 1, NULL);

    if (!guest_write_gva(info->guest_cr3, info->rip_gva, patch_bytes, (size_t)plen)) {
        kprintf("[RING -1 SURGEON-VMX] FATAL: patch write failed — halting guest safely\n");
        return VMX_SURGEON_HALT;
    }

    // Verify by reading the bytes back before resuming the guest.
    uint8_t verify[16];
    hv_memset(verify, 0, sizeof(verify));
    if (!guest_read_gva(info->guest_cr3, info->rip_gva, verify, (size_t)plen)) {
        kprintf("[RING -1 SURGEON-VMX] FATAL: patch verify read failed — halting guest safely\n");
        return VMX_SURGEON_HALT;
    }
    for (int i = 0; i < plen; i++) {
        if (verify[i] != patch_bytes[i]) {
            kprintf("[RING -1 SURGEON-VMX] FATAL: patch verify mismatch at +%d — halting guest safely\n", i);
            return VMX_SURGEON_HALT;
        }
    }

    g_heal_count++;
    kprintf("[RING -1 SURGEON-VMX] VERIFIED & APPLIED PATCH (%d B) -> RESUMING GUEST!\n", plen);
    kprintf("====================================================================\n");

    g_last.valid = true;
    g_last.event_num = g_event_count;
    hv_snprintf(g_last.fault_name, sizeof(g_last.fault_name), "%s", fname);
    g_last.cpl = info->cpl;
    g_last.cr2 = info->cr2;
    g_last.rip_gva = info->rip_gva;
    g_last.rip_gpa = rip_gpa;
    hv_memcpy(g_last.orig_bytes, orig_bytes, (size_t)ilen);
    g_last.insn_len = (uint8_t)ilen;
    hv_memcpy(g_last.patch_bytes, patch_bytes, (size_t)plen);
    g_last.patch_len = (uint8_t)plen;
    hv_snprintf(g_last.action, sizeof(g_last.action), "PATCH_BYTES");
    hv_snprintf(g_last.diagnosis, sizeof(g_last.diagnosis),
                "Stage 1 deterministic patch (no LLM): %s",
                (info->vector == 0) ? "xor eax,eax + NOP padding (quotient=0)"
                                    : "exact-length NOP sled");
    surgeon_vmx_redraw_hud();
    return VMX_SURGEON_PATCHED;
}
