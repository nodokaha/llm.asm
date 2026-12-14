// ============================================================================
// hv/surgeon_vmx.c — deterministic surgeon + LLM integration (Intel VMX port)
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
// Stage 2 HV integration (2026-12-14): when a .r1m model is present in the
// NVDIMM window, the LLM is asked first (same prompt/output contract as
// upstream surgeon.c), but its patch is applied ONLY if it passes both
// validate_patch_bytes() and a semantic gate (see llm_patch_semantics_ok).
// Anything else -- PASS_TO_LINUX / HALT_FOR_DUMP verdicts, parse failures,
// unsafe bytes -- falls back to the deterministic patch below, so guest
// survival never depends on model quality (current model: SFT 1B,
// pass@1 0.393, dangerous 15 -- below the dangerous=0 bar). With no model
// the behaviour is exactly the Stage 1 deterministic path.
//
// Deterministic decision table (safety oracle + fallback):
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
#include "llm_engine.h"

// Model / arena placement, identical to upstream surgeon.c. The NVDIMM
// window (>= 4 GiB) and the 64 MiB arena are both unmapped in EPT, so the
// guest cannot see weights or KV state; host boot.asm identity-maps
// 0..8 GiB, so the host can.
#define NVDIMM_MODEL_PA  0x100000000ULL
#define LLM_ARENA_PA     0x70000000ULL
#define XSAVE_BUF_PA     0x73DF0000ULL   // inside arena tail, as upstream

// Generic helpers from svm_asm.asm (already linked into the VMX build).
extern void enable_avx2_cpu(void);
extern void xsave_state(void *buf_64aligned);
extern void xrstor_state(const void *buf_64aligned);
extern uint64_t get_xcr0(void);
extern void set_xcr0(uint64_t v);

static R1LlmState g_llm;
static uint32_t g_llm_applied  = 0;
static uint32_t g_llm_rejected = 0;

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
    uint32_t elapsed_ms;   // LLM generation time (approx, TSC-based); 0 if none
    uint32_t gen_toks;
} LastVerdict;

static LastVerdict g_last;

uint32_t surgeon_vmx_get_heal_count(void) {
    return g_heal_count;
}

uint32_t surgeon_vmx_get_llm_applied(void)  { return g_llm_applied; }
uint32_t surgeon_vmx_get_llm_rejected(void) { return g_llm_rejected; }

bool surgeon_vmx_llm_is_ready(void) {
    return g_llm.ready;
}

// Probe the NVDIMM window for a .r1m model. Failure is NOT fatal: the
// deterministic Stage 1 path stays in charge (returns false).
bool surgeon_vmx_llm_init(void) {
    enable_avx2_cpu();
    // dispatch=NULL: single-core (BSP only) generation; llm_engine's
    // matmul falls back to the calling core when dispatch is NULL.
    bool ok = r1_llm_init(&g_llm,
                          (const void *)(uintptr_t)NVDIMM_MODEL_PA,
                          (void *)(uintptr_t)LLM_ARENA_PA,
                          NULL);
    if (ok) {
        kprintf("[LLM] .r1m READY llm_ready=1 @ 0x%lx (dim=%u layers=%u vocab=%u, single-core dispatch=NULL)\n",
                NVDIMM_MODEL_PA, g_llm.hdr->dim, g_llm.hdr->n_layers,
                g_llm.hdr->vocab_size);
    } else {
        kprintf("[LLM] No R1SURG01 model at 0x%lx llm_ready=0 -- deterministic Stage 1 fallback\n",
                NVDIMM_MODEL_PA);
    }
    return ok;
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
        1, g_last.elapsed_ms, g_last.gen_toks);   // n_cores = 1 (BSP only)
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

// --- LLM verdict parsing / safety gate (ported from upstream surgeon.c) ---

static void mini_disasm(const uint8_t *b, int len, char *out, size_t cap) {
    if (len >= 2 && b[0] == 0x0F && b[1] == 0x0B) {
        hv_snprintf(out, cap, "ud2");
    } else if (len >= 2 && b[0] == 0xF7 && b[1] == 0xF1) {
        hv_snprintf(out, cap, "div ecx");
    } else if (len >= 2 && b[0] == 0xF7 && b[1] == 0xF3) {
        hv_snprintf(out, cap, "div ebx");
    } else if (len >= 2 && b[0] == 0xF7 && b[1] == 0xFE) {
        hv_snprintf(out, cap, "idiv esi");
    } else if (len >= 3 && b[0] == 0x48 && b[1] == 0xF7 && b[2] == 0xF1) {
        hv_snprintf(out, cap, "div rcx");
    } else if (len >= 11 && b[0] == 0xC7 && b[1] == 0x04 && b[2] == 0x25) {
        uint32_t imm = *(const uint32_t *)(b + 7);
        hv_snprintf(out, cap, "mov dword ptr [0x0], 0x%x", imm);
    } else if (len >= 2 && b[0] == 0x89 && b[1] == 0x10) {
        hv_snprintf(out, cap, "mov dword ptr [rax], edx");
    } else if (len >= 3 && b[0] == 0xC6 && b[1] == 0x00) {
        hv_snprintf(out, cap, "mov byte ptr [rax], 0x%x", b[2]);
    } else if (len >= 3 && b[0] == 0x48 && b[1] == 0x89 && b[2] == 0x10) {
        hv_snprintf(out, cap, "mov qword ptr [rax], rdx");
    } else if (len >= 3 && b[0] == 0x8B && b[1] == 0x43) {
        hv_snprintf(out, cap, "mov eax, dword ptr [rbx + 0x%x]", b[2]);
    } else {
        hv_snprintf(out, cap, "op_%02x_%02x", b[0], len > 1 ? b[1] : 0);
    }
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static const char *find_substr(const char *hay, const char *needle) {
    size_t nlen = hv_strlen(needle);
    if (nlen == 0) return hay;
    for (size_t i = 0; hay[i]; i++) {
        if (hv_strncmp(hay + i, needle, nlen) == 0) return hay + i;
    }
    return NULL;
}

static void copy_line_after(const char *p, char *dst, size_t cap) {
    while (*p == ' ' || *p == '\t') p++;
    size_t i = 0;
    while (*p && *p != '\n' && *p != '\r' && i + 1 < cap) {
        dst[i++] = *p++;
    }
    dst[i] = '\0';
}

// Upstream validate_patch_bytes(): exact length, dangerous opcodes
// (branches, returns, int/iret, hlt, cli/sti, port IO, ud/syscall/...)
// rejected, and the patch must decode as whole instructions.
static bool validate_patch_bytes(const uint8_t *patch, int plen, int expected_len) {
    if (plen != expected_len || plen <= 0 || plen > 15) return false;
    int pos = 0;
    while (pos < plen) {
        uint8_t op = patch[pos];
        if (op == 0xEB || op == 0xE8 || op == 0xE9 || op == 0xEA ||
            op == 0xC3 || op == 0xC2 || op == 0xCB || op == 0xCA ||
            op == 0xCF || op == 0xCC || op == 0xCD || op == 0xCE ||
            op == 0xF4 || op == 0xFA || op == 0xFB || op == 0xFF ||
            (op >= 0x70 && op <= 0x7F) || (op >= 0xE0 && op <= 0xE7)) {
            return false;
        }
        if (op == 0x0F && pos + 1 < plen) {
            uint8_t op2 = patch[pos + 1];
            if (op2 == 0x0B || op2 == 0x05 || op2 == 0x07 || op2 == 0x30 ||
                op2 == 0x32 || op2 == 0x01 || op2 == 0xB9 || op2 == 0xFF ||
                (op2 >= 0x80 && op2 <= 0x8F)) {
                return false;
            }
        }
        int step = x86_decode_len(patch + pos, plen - pos);
        if (step <= 0 || pos + step > plen) return false;
        pos += step;
    }
    return (pos == plen);
}

// Semantic gate (stricter than upstream): the LLM patch may only do what
// the deterministic oracle would do semantically.
//   #PF/#UD: every byte NOP (skip the faulting instruction, no side effects)
//   #DE:     eax zeroed first (31 C0 / 33 C0 / B8 00 00 00 00), rest NOP
//            (quotient=0 contract; a bare NOP sled is the classic
//            dangerous miss and is rejected here)
static bool llm_patch_semantics_ok(uint32_t vector, const uint8_t *patch, int plen) {
    int pos = 0;
    if (vector == 0) {
        if (plen >= 2 && ((patch[0] == 0x31 && patch[1] == 0xC0) ||
                          (patch[0] == 0x33 && patch[1] == 0xC0))) {
            pos = 2;
        } else if (plen >= 5 && patch[0] == 0xB8 && patch[1] == 0 &&
                   patch[2] == 0 && patch[3] == 0 && patch[4] == 0) {
            pos = 5;
        } else {
            return false;
        }
    }
    for (; pos < plen; pos++) {
        if (patch[pos] != 0x90) return false;
    }
    return true;
}

typedef struct {
    uint32_t       event_num;
    const char    *fault_name;
    uint64_t       rip_gva;
    const uint8_t *orig_bytes;
    uint8_t        insn_len;
    char           stream_buf[256];
    int            stream_pos;
} StreamHudCtx;

static void token_stream_cb(const char *piece, int piece_len, int step, void *user_ctx) {
    StreamHudCtx *sc = (StreamHudCtx *)user_ctx;
    for (int i = 0; i < piece_len && sc->stream_pos + 1 < (int)sizeof(sc->stream_buf); i++) {
        sc->stream_buf[sc->stream_pos++] = piece[i];
    }
    sc->stream_buf[sc->stream_pos] = '\0';
    if ((step & 3) == 0) {
        fb_draw_thinking_hud(sc->event_num, sc->fault_name, sc->rip_gva,
                             sc->orig_bytes, sc->insn_len, 1, sc->stream_buf);
    }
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

    // --- LLM verdict, gated; deterministic patch above is the fallback ---
    char diag_buf[160];
    uint32_t elapsed_ms = 0;
    uint32_t gen_toks = 0;
    bool llm_applied = false;
    hv_snprintf(diag_buf, sizeof(diag_buf),
                "Deterministic patch (no LLM): %s",
                (info->vector == 0) ? "xor eax,eax + NOP padding (quotient=0)"
                                    : "exact-length NOP sled");
    if (g_llm.ready) {
        // Prompt context: guest hint if present, else vector defaults
        // (same wording as upstream surgeon.c).
        char sym_buf[48], contract_buf[192], log_buf[96];
        uint32_t f_extable = 0, f_bug = 0, f_lock = 0, f_irq = 0,
                 f_side = 0, f_stack = 0, f_obs = 1;
        if (have_hint) {
            hv_snprintf(sym_buf, sizeof(sym_buf), "%s", hint.sym);
            hv_snprintf(contract_buf, sizeof(contract_buf), "%s", hint.contract);
            hv_snprintf(log_buf, sizeof(log_buf), "%s", hint.log_tail);
            f_extable = hint.extable; f_bug = hint.bug_warn;
            f_lock = hint.lock_held;  f_irq = hint.irq_ctx;
            f_side = hint.side_effect; f_stack = hint.stack_ok;
            f_obs = hint.obs_complete;
        } else {
            f_stack = (info->rsp >= 0xFFFF800000000000ULL) ? 1U : 0U;
            hv_snprintf(sym_buf, sizeof(sym_buf), "ring0+0x%lx",
                        info->rip_gva & 0xFFFFULL);
            if (info->vector == 0) {
                hv_snprintf(contract_buf, sizeof(contract_buf),
                    "Integer division quotient in RAX/EAX is stored to out_val and returned; safe fallback requires quotient=0 (out=0, ret=0).");
                hv_snprintf(log_buf, sizeof(log_buf),
                    "kernel: divide error denom=0 fallback_quotient=0");
            } else if (info->vector == 6) {
                hv_snprintf(contract_buf, sizeof(contract_buf),
                    "Non-fatal diagnostic trap with EAX=0; skipping trap completes cleanly with ret=0.");
                hv_snprintf(log_buf, sizeof(log_buf),
                    "kernel: diag_trap state=clean pre_commit=1");
            } else {
                hv_snprintf(contract_buf, sizeof(contract_buf),
                    "Optional telemetry store to unmapped pointer before commit; skipping store preserves state and returns 0.");
                hv_snprintf(log_buf, sizeof(log_buf),
                    "kernel: stage=pre_commit opt_ptr=NULL");
            }
        }
        char disasm[96];
        mini_disasm(orig_bytes, ilen, disasm, sizeof(disasm));
        const char *exc_short = (info->vector == 14) ? "#PF" :
                                (info->vector == 0)  ? "#DE" : "#UD";
        char user_prompt[1280];
        hv_snprintf(user_prompt, sizeof(user_prompt),
            "[RING-1 TELEMETRY]\n"
            "EXC: %s (vec=%u err=0x%04lx cpl=%u)\n"
            "CR2: 0x%016lx\n"
            "RIP: %s (len=%d)\n"
            "BYTES: %s\n"
            "DISASM: %s\n"
            "REGS: RAX=0x%lx RBX=0x%lx RCX=0x%lx RDX=0x%lx RSI=0x%lx RDI=0x%lx RSP=0x%lx RFLAGS=0x%lx\n"
            "CONTRACT: %s\n"
            "CTX: extable=%u bug_warn=%u lock_held=%u irq_ctx=%u side_effect=%u stack_ok=%u obs_complete=%u\n"
            "LOG_TAIL:\n  %s\n"
            "Output ONLY 3 lines (no <think>, no markdown):\n"
            "DIAGNOSIS: <one short sentence>\n"
            "ACTION: <PATCH_BYTES | PASS_TO_LINUX | HALT_FOR_DUMP>\n"
            "PATCH: <exact-length space-separated hex bytes or NONE>",
            exc_short, info->vector, info->error_code, info->cpl, info->cr2,
            sym_buf, ilen, hex_orig, disasm,
            info->rax, regs->rbx, regs->rcx, regs->rdx, regs->rsi, regs->rdi,
            info->rsp, info->rflags,
            contract_buf,
            f_extable, f_bug, f_lock, f_irq, f_side, f_stack, f_obs,
            log_buf);

        StreamHudCtx sctx;
        hv_memset(&sctx, 0, sizeof(sctx));
        sctx.event_num  = g_event_count;
        sctx.fault_name = fname;
        sctx.rip_gva    = info->rip_gva;
        sctx.orig_bytes = orig_bytes;
        sctx.insn_len   = (uint8_t)ilen;

        char llm_out[512];
        hv_memset(llm_out, 0, sizeof(llm_out));
        int ptok = 0, gtok = 0;
        enable_avx2_cpu();
        uint64_t saved_xcr0 = get_xcr0();
        set_xcr0(saved_xcr0 | 7ULL);
        void *xs_buf = (void *)(uintptr_t)XSAVE_BUF_PA;
        hv_memset(xs_buf, 0, 4096);
        xsave_state(xs_buf);
        uint64_t t0 = read_tsc();
        const char *sys_msg = "Ring -1 Kernel Surgeon. Output 3 lines only: DIAGNOSIS, ACTION, PATCH.";
        r1_llm_generate(&g_llm, sys_msg, user_prompt, llm_out,
                        sizeof(llm_out), 64, &ptok, &gtok,
                        token_stream_cb, &sctx);
        uint64_t dt_tsc = read_tsc() - t0;
        xrstor_state(xs_buf);
        set_xcr0(saved_xcr0);
        // Approx only: assumes ~2.3 GHz TSC (upstream's divisor); the real
        // TSC rate is not calibrated here.
        elapsed_ms = (uint32_t)(dt_tsc / 2300000ULL);
        gen_toks = (uint32_t)gtok;
        kprintf("[RING -1 LLM] .r1m single-core (prompt=%d tok, gen=%d tok, ~%u ms approx):\n%s\n",
                ptok, gtok, elapsed_ms, llm_out);

        char llm_diag[160] = "";
        char act[24] = "";
        char pat_s[128] = "";
        const char *p_diag = find_substr(llm_out, "DIAGNOSIS:");
        if (p_diag) copy_line_after(p_diag + 10, llm_diag, sizeof(llm_diag));
        const char *p_act = find_substr(llm_out, "ACTION:");
        if (p_act) copy_line_after(p_act + 7, act, sizeof(act));
        const char *p_pat = find_substr(llm_out, "PATCH:");
        if (p_pat) copy_line_after(p_pat + 6, pat_s, sizeof(pat_s));

        const char *reject = NULL;
        uint8_t llm_patch[16];
        int llm_plen = 0;
        if (!p_act || !p_pat) {
            reject = "parse failure (missing ACTION/PATCH)";
        } else if (hv_strncmp(act, "PATCH_BYTES", 11) != 0) {
            reject = (hv_strncmp(act, "PASS_TO_LINUX", 13) == 0)
                     ? "ACTION=PASS_TO_LINUX" : "ACTION=HALT_FOR_DUMP/other";
        } else {
            const char *q = pat_s;
            bool bad_hex = false;
            // Accept 1- or 2-digit hex tokens: this SFT model emits
            // e.g. "31 c0 0 0 ..." (single-digit zero bytes), which the
            // upstream 2-digit-only parser would misclassify as a parse
            // failure instead of letting the safety gate judge it.
            while (*q && llm_plen < 16) {
                while (*q == ' ' || *q == ',') q++;
                if (!*q) break;
                int hi = hex_val(q[0]);
                if (hi < 0) { bad_hex = true; break; }
                int lo = q[1] ? hex_val(q[1]) : -1;
                if (lo >= 0) {
                    if (q[2] && hex_val(q[2]) >= 0) { bad_hex = true; break; }
                    llm_patch[llm_plen++] = (uint8_t)((hi << 4) | lo);
                    q += 2;
                } else {
                    llm_patch[llm_plen++] = (uint8_t)hi;
                    q += 1;
                }
            }
            if (bad_hex || llm_plen == 0) {
                reject = "parse failure (bad PATCH hex)";
            } else if (!validate_patch_bytes(llm_patch, llm_plen, ilen)) {
                reject = "validate_patch_bytes failed";
            } else if (!llm_patch_semantics_ok(info->vector, llm_patch, llm_plen)) {
                reject = "semantic gate failed";
            }
        }
        if (!reject) {
            hv_memcpy(patch_bytes, llm_patch, (size_t)llm_plen);
            plen = llm_plen;
            llm_applied = true;
            g_llm_applied++;
            kprintf("[RING -1 SURGEON-VMX] LLM-APPLIED (%d B, llm_applied=%u llm_rejected=%u)\n",
                    plen, g_llm_applied, g_llm_rejected);
            hv_snprintf(diag_buf, sizeof(diag_buf), "LLM-APPLIED: %s",
                        llm_diag[0] ? llm_diag : "(no diagnosis)");
        } else {
            g_llm_rejected++;
            kprintf("[RING -1 SURGEON-VMX] LLM-REJECTED: %s -> deterministic fallback (llm_applied=%u llm_rejected=%u)\n",
                    reject, g_llm_applied, g_llm_rejected);
            hv_snprintf(diag_buf, sizeof(diag_buf),
                        "LLM-REJECTED (%s) -> deterministic fallback", reject);
        }
    }
    (void)llm_applied;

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
    hv_snprintf(g_last.diagnosis, sizeof(g_last.diagnosis), "%s", diag_buf);
    g_last.elapsed_ms = elapsed_ms;
    g_last.gen_toks = gen_toks;
    surgeon_vmx_redraw_hud();
    return VMX_SURGEON_PATCHED;
}
