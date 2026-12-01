// ============================================================================
// hv/ept.c — Intel EPT: the VMX counterpart of hv/npt.c
//
// Same isolation contract as the NPT build:
//   * 0..4 GiB is identity-mapped for the guest with 2 MiB pages.
//   * The Ring -1 arena (0x200000..0x3FFFFF) and the LLM arena
//     (0x70000000..0x73FFFFFF) are NOT present: every permission bit is
//     clear, so any guest access raises an EPT violation VM-exit.
//   * Anything at/above 4 GiB (NVDIMM model weights) stays unmapped.
//
// EPT differences from NPT that matter here:
//   * Permissions are R/W/X bits (0x7 = full) and are required at every
//     table level; a bare table pointer without them is a misconfiguration.
//   * Each leaf carries a memory type: WB for RAM, UC for the MMIO /
//     framebuffer range (0x80000000..0xFFFFFFFF per the memory map in
//     ARCHITECTURE.md). NPT had no per-entry type and leaned on g_pat.
//   * ept_init() returns the EPTP value (PML4 | WB | walk-length 3),
//     ready to be written into the VMCS, not a bare table address.
// ============================================================================
#include "vmx.h"

#define HV_ARENA_START   0x00200000ULL
#define HV_ARENA_END     0x00400000ULL
#define LLM_ARENA_START  0x70000000ULL
#define LLM_ARENA_END    0x74000000ULL
#define MMIO_START       0x80000000ULL

// Host page-table entries (the HV's own tables from hv/boot.asm) use the
// classic P/W/PS bits; these are NOT EPT entries.
#define PT_P   (1ULL << 0)
#define PT_W   (1ULL << 1)
#define PT_PS  (1ULL << 7)

extern uint64_t host_pml4[512];
extern uint64_t host_pdpt[512];
extern uint64_t host_pd[8][512];
extern uint64_t host_pd_high[512];

static uint64_t ept_pml4[512]    __attribute__((aligned(4096)));
static uint64_t ept_pdpt[512]    __attribute__((aligned(4096)));
static uint64_t ept_pd[4][512]   __attribute__((aligned(4096)));
static uint64_t ept_pd_high[512] __attribute__((aligned(4096)));

#define EPT_RWX      (EPT_R | EPT_W | EPT_X)
#define EPT_LEAF_WB  (EPT_RWX | (EPT_MT_WB << EPT_MT_SHIFT) | EPT_LARGE_PAGE)
#define EPT_LEAF_UC  (EPT_RWX | (EPT_MT_UC << EPT_MT_SHIFT) | EPT_LARGE_PAGE)

// Host-side helper shared with the SVM build (boot.asm identity-maps
// 0..8 GiB, so this only matters for a framebuffer above that).
void host_ensure_mapped(uint64_t phys_addr, uint64_t size) {
    if (phys_addr + size <= 0x200000000ULL) return; // boot.asm maps 0..8 GiB!
    uint64_t gb_idx = (phys_addr >> 30) & 0x1FFULL;
    uint64_t base_1g = phys_addr & ~0x3FFFFFFFULL;
    for (uint64_t i = 0; i < 512; i++) {
        host_pd_high[i] = (base_1g + (i << 21)) | PT_P | PT_W | PT_PS;
    }
    host_pdpt[gb_idx] = (uint64_t)(uintptr_t)host_pd_high | PT_P | PT_W;
    flush_host_tlb();
}

// Flush cached EPT translations. Stage 1 builds the tables once before
// VMLAUNCH, when nothing is cached yet; this is for later steps that edit
// entries at runtime (type 1 = single-context invalidation).
struct invept_desc { uint64_t eptp; uint64_t reserved; };
void ept_invalidate(uint64_t eptp) {
    struct invept_desc desc;
    desc.eptp = eptp;
    desc.reserved = 0;
    // AT&T operand order is memory first: INVEPT desc(m128), type(r64).
    // (Register-first, as in Intel syntax, fails GAS with an operand
    // size mismatch — found by the first build check, 2026-12-01.)
    __asm__ volatile ("invept %0, %1" : : "m"(desc), "r"((uint64_t)1) : "cc", "memory");
}

uint64_t ept_init(uint64_t fb_addr, uint64_t fb_size) {
    hv_memset(ept_pml4, 0, sizeof(ept_pml4));
    hv_memset(ept_pdpt, 0, sizeof(ept_pdpt));
    hv_memset(ept_pd, 0, sizeof(ept_pd));
    hv_memset(ept_pd_high, 0, sizeof(ept_pd_high));

    ept_pml4[0] = (uint64_t)(uintptr_t)ept_pdpt | EPT_RWX;

    // Map ONLY 0..4 GiB to the guest (the model arena above stays unmapped).
    for (uint64_t g = 0; g < 4; g++) {
        ept_pdpt[g] = (uint64_t)(uintptr_t)ept_pd[g] | EPT_RWX;
        for (uint64_t i = 0; i < 512; i++) {
            uint64_t pa = (g << 30) | (i << 21);
            if ((pa >= HV_ARENA_START && pa < HV_ARENA_END) ||
                (pa >= LLM_ARENA_START && pa < LLM_ARENA_END)) {
                ept_pd[g][i] = 0; // Isolated Ring -1 memory: no R/W/X at all
            } else if (pa >= MMIO_START) {
                ept_pd[g][i] = pa | EPT_LEAF_UC;
            } else {
                ept_pd[g][i] = pa | EPT_LEAF_WB;
            }
        }
    }

    if (fb_addr != 0 && (fb_addr + fb_size) > 0x100000000ULL) {
        host_ensure_mapped(fb_addr, fb_size);
        uint64_t gb_idx = (fb_addr >> 30) & 0x1FFULL;
        uint64_t base_1g = fb_addr & ~0x3FFFFFFFULL;
        for (uint64_t i = 0; i < 512; i++) {
            ept_pd_high[i] = (base_1g + (i << 21)) | EPT_LEAF_UC;
        }
        ept_pdpt[gb_idx] = (uint64_t)(uintptr_t)ept_pd_high | EPT_RWX;
    }

    return (uint64_t)(uintptr_t)ept_pml4 | EPTP_WB | EPTP_WALK_LEN_4;
}

// ---------------------------------------------------------------------------
// Guest page-table walking. The guest's own tables are plain x86-64 paging
// structures in both builds, so these helpers mirror hv/npt.c unchanged.
// ---------------------------------------------------------------------------

bool guest_gva_to_gpa(uint64_t guest_cr3, uint64_t gva, uint64_t *gpa_out) {
    uint64_t pml4_pa = guest_cr3 & 0x000FFFFFFFFFF000ULL;
    uint64_t i4 = (gva >> 39) & 0x1FFULL;
    uint64_t i3 = (gva >> 30) & 0x1FFULL;
    uint64_t i2 = (gva >> 21) & 0x1FFULL;
    uint64_t i1 = (gva >> 12) & 0x1FFULL;

    if (pml4_pa >= 0x100000000ULL) return false;
    uint64_t pml4e = ((const uint64_t *)(uintptr_t)pml4_pa)[i4];
    if (!(pml4e & PT_P)) return false;

    uint64_t pdpt_pa = pml4e & 0x000FFFFFFFFFF000ULL;
    if (pdpt_pa >= 0x100000000ULL) return false;
    uint64_t pdpte = ((const uint64_t *)(uintptr_t)pdpt_pa)[i3];
    if (!(pdpte & PT_P)) return false;
    if (pdpte & PT_PS) {
        *gpa_out = (pdpte & 0x000FFFFFC0000000ULL) | (gva & 0x3FFFFFFFULL);
        return true;
    }

    uint64_t pd_pa = pdpte & 0x000FFFFFFFFFF000ULL;
    if (pd_pa >= 0x100000000ULL) return false;
    uint64_t pde = ((const uint64_t *)(uintptr_t)pd_pa)[i2];
    if (!(pde & PT_P)) return false;
    if (pde & PT_PS) {
        *gpa_out = (pde & 0x000FFFFFFFE00000ULL) | (gva & 0x1FFFFFULL);
        return true;
    }

    uint64_t pt_pa = pde & 0x000FFFFFFFFFF000ULL;
    if (pt_pa >= 0x100000000ULL) return false;
    uint64_t pte = ((const uint64_t *)(uintptr_t)pt_pa)[i1];
    if (!(pte & PT_P)) return false;

    *gpa_out = (pte & 0x000FFFFFFFFFF000ULL) | (gva & 0xFFFULL);
    return true;
}

bool guest_read_gva(uint64_t guest_cr3, uint64_t gva, void *dst, size_t len) {
    uint8_t *out = (uint8_t *)dst;
    for (size_t i = 0; i < len; i++) {
        uint64_t gpa = 0;
        if (!guest_gva_to_gpa(guest_cr3, gva + i, &gpa)) return false;
        if (gpa >= 0x100000000ULL) return false;
        out[i] = *(const volatile uint8_t *)(uintptr_t)gpa;
    }
    return true;
}

bool guest_write_gva(uint64_t guest_cr3, uint64_t gva, const void *src, size_t len) {
    const uint8_t *in = (const uint8_t *)src;
    for (size_t i = 0; i < len; i++) {
        uint64_t gpa = 0;
        if (!guest_gva_to_gpa(guest_cr3, gva + i, &gpa)) return false;
        if (gpa >= 0x100000000ULL) return false;
        *(volatile uint8_t *)(uintptr_t)gpa = in[i];
    }
    return true;
}
