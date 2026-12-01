# Makefile for the VMX crash-test module (surgeon_crash_vmx.c).
# Lives in its own directory on purpose: kbuild reads the file named
# exactly "Makefile" in the module dir, so a "Makefile.vmx" next to the
# upstream module would silently build the VMMCALL version instead.
# KDIR must match the guest kernel (vmlinuz) used in the verification ISO.
obj-m += surgeon_crash_vmx.o
KDIR ?= /lib/modules/5.15.0-185-generic/build

all:
	$(MAKE) -C $(KDIR) M=$(CURDIR) modules

clean:
	$(MAKE) -C $(KDIR) M=$(CURDIR) clean
