# smshift - runtime SM re-allocation for NVIDIA Hopper.
# Requires CUDA (tested with 12.6) and the driver library (libcuda).
CC ?= gcc
CUDA ?= /usr/local/cuda
NVCC ?= $(CUDA)/bin/nvcc
PYTHON ?= python3
ARCH ?= sm_90
NVJET_ARCH ?= sm_90a
CFLAGS ?= -O2 -Wall -Wextra -Werror -Iinclude
NVFLAGS ?= -O2 -arch=$(ARCH) -Iinclude
NVJET_NVFLAGS ?= -O2 -arch=$(NVJET_ARCH) -Iinclude
BUILD := build

.PHONY: all lib nvjet pdl test tools examples check check-nvjet check-pdl clean

all: lib nvjet pdl test tools examples

lib: $(BUILD)/libsmshift.so $(BUILD)/libsmshift.a

nvjet: $(BUILD)/libsmshift_nvjet_preload.so $(BUILD)/libsmshift_nvjet.so $(BUILD)/test_cluster_sibling

pdl: $(BUILD)/libsmshift_pdl.so

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/smshift.o: src/smshift.cu include/smshift.h | $(BUILD)
	$(NVCC) $(NVFLAGS) -Xcompiler -fPIC -c $< -o $@

$(BUILD)/libsmshift.so: $(BUILD)/smshift.o
	$(NVCC) -shared -o $@ $< -lcuda

$(BUILD)/libsmshift.a: $(BUILD)/smshift.o
	ar rcs $@ $<

$(BUILD)/libsmshift_nvjet_preload.so: src/nvjet_yield.c include/smshift_nvjet.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -shared $< -o $@ -ldl -lpthread

$(BUILD)/libsmshift_pdl.so: src/smshift_pdl.c include/smshift_pdl.h src/smshift_pdl.map | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -shared -Wl,--version-script=src/smshift_pdl.map $< -o $@ -ldl -lpthread

$(BUILD)/libsmshift_nvjet.so: src/nvjet_grow.cu include/smshift_nvjet.h | $(BUILD)
	$(NVCC) $(NVJET_NVFLAGS) -Xcompiler -fPIC --shared $< -o $@ -lcuda -ldl

$(BUILD)/test_cluster_sibling: tests/test_cluster_sibling.cu | $(BUILD)
	$(NVCC) $(NVJET_NVFLAGS) $< -o $@ -lcuda

test: $(BUILD)/test_smshift
$(BUILD)/test_smshift: tests/test_smshift.cu $(BUILD)/libsmshift.a
	$(NVCC) $(NVFLAGS) -o $@ $< $(BUILD)/libsmshift.a -lcuda

tools: $(BUILD)/tpcmap
$(BUILD)/tpcmap: tools/tpcmap.cu $(BUILD)/libsmshift.a
	$(NVCC) $(NVFLAGS) -o $@ $< $(BUILD)/libsmshift.a -lcuda

examples: $(BUILD)/pd_demo
$(BUILD)/pd_demo: examples/pd_demo.cu $(BUILD)/libsmshift.a
	$(NVCC) $(NVFLAGS) -o $@ $< $(BUILD)/libsmshift.a -lcuda

# Runs on the GPU: topology map, then the migration tests.
check: lib test tools
	$(BUILD)/tpcmap
	$(BUILD)/test_smshift fence
	$(BUILD)/test_smshift churn

# Runs closed-source cuBLASLt nvjet tests on the GPU (requires PyTorch).
check-nvjet: nvjet
	$(BUILD)/test_cluster_sibling
	env LD_PRELOAD=$(CURDIR)/$(BUILD)/libsmshift_nvjet_preload.so $(PYTHON) python/smshift_nvjet.py
	env LD_PRELOAD=$(CURDIR)/$(BUILD)/libsmshift_nvjet_preload.so $(PYTHON) tests/test_nvjet_reject.py
	env LD_PRELOAD=$(CURDIR)/$(BUILD)/libsmshift_nvjet_preload.so $(PYTHON) tests/test_nvjet_masked_grow.py

# Runs Hopper PDL QMD co-residency, CUDA Graph, profiler, and cuBLASLt tests on the GPU.
check-pdl: pdl
	env LD_PRELOAD=$(CURDIR)/$(BUILD)/libsmshift_pdl.so $(PYTHON) tests/test_pdl_coexist.py

clean:
	rm -rf $(BUILD)
