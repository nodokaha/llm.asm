# ARMv8-A system emulation on QEMU virt. No Linux runtime in the guest.
ifneq ($(shell uname -m),aarch64)
CROSS_COMPILE ?= aarch64-linux-gnu-
endif
PHASE1 := ../../01-qwen3-inference/arm64
SHARED := ../../shared/arm64
OBJECTS := boot kernel smp main transformer syscalls attention math matmul
vpath %.S $(PHASE1) $(SHARED)

.PHONY: all run test
all: build/kernel.elf

build:
	mkdir -p $@

build/%.o: %.S $(PHASE1)/constants.inc | build
	$(CROSS_COMPILE)as -march=armv8-a --fatal-warnings --defsym BAREMETAL=1 -I$(PHASE1) -o $@ $<

build/kernel.elf: $(OBJECTS:%=build/%.o) linker.ld
	$(CROSS_COMPILE)ld --fatal-warnings -T linker.ld --wrap=matmul_q8_0_range -o $@ $(filter %.o,$^)

MODEL ?= ../../models/qwen3-0.6b-q8_0.asmbin
CPUS ?= 1
TOKENS ?= 1,2
COUNT ?= 8
run: build/kernel.elf
	python3 run.py "$(MODEL)" --cpus "$(CPUS)" --tokens "$(TOKENS)" -n "$(COUNT)"

test: build/kernel.elf
	$(MAKE) -C $(PHASE1) all
	cd ../.. && python3 -B 02-baremetal-os/arm64/test_boot.py
