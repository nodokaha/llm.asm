// ============================================================================
// hv/main_vmx.c — Intel VMX entry point: the hv_main() of the Stage 1 port
//
// Counterpart of hv/main.c (AMD SVM). Same overall flow, with every
// SVM-specific step replaced by its VMX twin and everything Stage 1 does
// not have dropped:
//
//   main.c (SVM)                          main_vmx.c (VMX, this file)
//   ------------------------------------  ----------------------------------
//   svm_check_and_enable()                vmx_available() in vmx.c
//                                         (VMXON itself happens inside
//                                          vmx_run_guest, next to VMCS setup)
//   npt_init() -> NPT root PA             ept_init() -> EPTP value
//   setup_guest_vmcb() + VMRUN loop       vmx_run_guest() in vmx.c
//   r1_smp_init(24)                       -- dropped: BSP only (single core)
//   surgeon_llm_init()                    surgeon_vmx_llm_init(): .r1m in
//                                         the NVDIMM window, dispatch=NULL;
//                                         no model -> deterministic fallback
//   surgeon_handle_fault() in exit loop   -- inside vmx.c, calling
//                                         surgeon_vmx_handle_fault()
//
// The guest-visible contract is unchanged: mb2_parse / fb_init /
// linux_prepare_guest are the original files, and Linux is entered at
// startup_64 with boot_params in RSI (vmx_run_guest seeds the VmxFrame).
//
// Build note: this file provides hv_main(), so the VMX build (Makefile.vmx)
// links main_vmx.o INSTEAD OF main.o, never both.
// ============================================================================
#include "types.h"
#include "fb.h"
#include "vmx.h"
#include "linux_boot.h"

void hv_main(uint64_t magic, uint64_t mbi_addr) {
    serial_init();
    kprintf("\n====================================================================\n");
    kprintf("  RING -1 KERNEL SURGEON (Bare-Metal Intel VMX + gated .r1m LLM)\n");
    kprintf("====================================================================\n");

    BootAssets assets;
    if (!mb2_parse(magic, mbi_addr, &assets)) {
        kprintf("[HV] FATAL: Multiboot2 parse failed!\n");
        return;
    }

    uint64_t fb_size = (uint64_t)assets.fb.pitch * assets.fb.height;
    if (assets.fb.addr != 0) host_ensure_mapped(assets.fb.addr, fb_size);
    fb_init(&assets.fb);
    assets.fb = g_fb;

    // LLM probe (non-fatal): with a .r1m in the NVDIMM window the LLM
    // verdict is gated before applying; without one we run the exact
    // Stage 1 deterministic path.
    bool llm_ok = surgeon_vmx_llm_init();
    kprintf("[HV] LLM %s (single-core, safety-gated; deterministic fallback always armed)\n",
            llm_ok ? "READY" : "absent -- deterministic fallback only");
    // BSP only; banner shows LLM-active vs fallback from the real probe.
    fb_draw_boot_banner(1, llm_ok);

    if (!vmx_available()) return;

    uint64_t eptp = ept_init(g_fb.addr, fb_size);
    kprintf("[EPT] 4-level EPT ready, EPTP=0x%lx (Isolated: HV arena 0x200000..0x3FFFFF, LLM arena 0x70000000..0x73FFFFFF)\n",
            eptp);

    LinuxGuestInit guest_init;
    if (!linux_prepare_guest(&assets, &guest_init)) {
        kprintf("[HV] FATAL: linux_prepare_guest failed!\n");
        return;
    }

    // VMXON -> VMCS setup -> VMLAUNCH -> VM-exit loop, all inside vmx.c.
    // Returns only when the guest is halted (fatal exit / EPT violation).
    vmx_run_guest(guest_init.entry_rip, guest_init.boot_params_pa,
                  guest_init.guest_cr3, guest_init.guest_gdtr_base,
                  guest_init.guest_gdtr_limit, guest_init.guest_rsp,
                  eptp);

    kprintf("[HV] Hypervisor halted cleanly (VMX, llm_ready=%u llm_applied=%u llm_rejected=%u).\n",
            surgeon_vmx_llm_is_ready() ? 1U : 0U,
            surgeon_vmx_get_llm_applied(), surgeon_vmx_get_llm_rejected());
}
