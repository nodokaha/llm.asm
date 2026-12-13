# AMD RDNA2 (gfx1032, RX 6600) Linux-static bring-up over raw amdkfd ioctls.
# Pure NASM + ld; llvm-mc is used only by verify-isa to check encodings.

NASM      := nasm
LD        := ld
BUILD     := build
NASMFLAGS := -Werror -f elf64 -I.
LDFLAGS   := -static -nostdlib --gc-sections -s -z noexecstack

.PHONY: all clean test-hello test-gemv test-gemv-k bench-bw verify-isa

# Full engine: the sm86/dense host (CLI, GGUF loader, tokenizer, sampler) with
# this directory's gpu_model.asm in place of the NVIDIA backend.
DENSE     := ../sm86/dense
SHARED    := ../../../shared
ENGFLAGS  := $(NASMFLAGS) -I$(DENSE)/ -I../../runtime/http-server/ -I$(SHARED)/
KERNELS   := gemv_q8_kernel.inc gemv_q4k_kernel.inc gemv_q5k_kernel.inc gemv_q6k_kernel.inc gemv_iq4xs_kernel.inc rmsnorm_kernel.inc qkrope_kernel.inc \
             attn_kernel.inc swiglu_kernel.inc argmax_kernel.inc copy_kernel.inc
ENG_OBJS  := $(BUILD)/kfd.o $(BUILD)/gpu_model.o $(BUILD)/kquant_host.o $(BUILD)/main.o $(BUILD)/gguf_loader.o \
             $(BUILD)/tokenizer_gguf.o $(BUILD)/sampling.o $(BUILD)/syscalls.o \
             $(BUILD)/tokenizer.o $(BUILD)/pretok.o $(BUILD)/math.o

all: $(BUILD)/test_hello $(BUILD)/test_bw $(BUILD)/test_gemv $(BUILD)/test_gemv_k $(BUILD)/asm-llm-rdna2

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/kfd.o: kfd.asm kfd_consts.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_hello.o: test_hello.asm kfd_consts.inc rdna2.inc hello_kernel.inc copy_kernel.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_hello: $(BUILD)/kfd.o $(BUILD)/test_hello.o
	$(LD) $(LDFLAGS) -o $@ $^

$(BUILD)/test_bw.o: test_bw.asm kfd_consts.inc rdna2.inc bw_kernel.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_bw: $(BUILD)/kfd.o $(BUILD)/test_bw.o
	$(LD) $(LDFLAGS) -o $@ $^

$(BUILD)/test_gemv.o: test_gemv.asm kfd_consts.inc rdna2.inc gemv_q8_kernel.inc copy_kernel.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_gemv: $(BUILD)/kfd.o $(BUILD)/test_gemv.o
	$(LD) $(LDFLAGS) -o $@ $^

$(BUILD)/test_gemv_k.o: test_gemv_k.asm kfd_consts.inc rdna2.inc gemv_q4k_kernel.inc gemv_q5k_kernel.inc gemv_q6k_kernel.inc gemv_iq4xs_kernel.inc copy_kernel.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_gemv_k: $(BUILD)/kfd.o $(BUILD)/test_gemv_k.o
	$(LD) $(LDFLAGS) -o $@ $^

test-gemv-k: $(BUILD)/test_gemv_k
	$(BUILD)/test_gemv_k

test-gemv: $(BUILD)/test_gemv
	$(BUILD)/test_gemv

bench-bw: $(BUILD)/test_bw
	$(BUILD)/test_bw

test-hello: $(BUILD)/test_hello
	$(BUILD)/test_hello

verify-isa:
	./verify_isa.sh

clean:
	rm -rf $(BUILD)

$(BUILD)/gpu_model.o: gpu_model.asm kfd_consts.inc rdna2.inc $(KERNELS) | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/main.o: $(DENSE)/main.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -DRDNA2 -o $@ $<

$(BUILD)/kquant_host.o: kquant_host.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<


$(BUILD)/gguf_loader.o: $(DENSE)/gguf_loader.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -DRDNA2 -o $@ $<

$(BUILD)/tokenizer_gguf.o: $(DENSE)/tokenizer_gguf.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/sampling.o: $(DENSE)/sampling.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/pretok.o: $(SHARED)/pretok.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/math.o: $(SHARED)/math.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/asm-llm-rdna2: $(ENG_OBJS)
	$(LD) $(LDFLAGS) -o $@ $(ENG_OBJS)
