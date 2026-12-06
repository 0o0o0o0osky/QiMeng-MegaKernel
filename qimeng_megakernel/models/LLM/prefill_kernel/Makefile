# Shared CUDA C++20 + cuBLAS + BF16 SDPA prefill extension for all LLMs.
# Supports Llama-3.2 (1B/3B), Qwen3 (0.6B), Qwen2.5 (3B), and Qwen1.5-MoE (A2.7B).
# Build:
#   make QIMENG_PYTHON=/path/to/python            # default: GPU=auto (detects A100 vs H100)
#   make GPU=A100 QIMENG_PYTHON=/path/to/python   # Ampere (sm_80 + compute_80 PTX)
#   make GPU=H100 QIMENG_PYTHON=/path/to/python   # Hopper (sm_90a)

ifdef CUDA_HOME
NVCC ?= $(CUDA_HOME)/bin/nvcc
else
NVCC ?= nvcc
endif
PYTHON ?= python3
QIMENG_PYTHON ?= $(PYTHON)
GPU ?= auto

MODULE ?= qimeng_llm_prefill_kernel
SRC := prefill_kernel.cu
GPU_STAMP := .gpu_target

ifneq ($(MAKECMDGOALS),clean)
ifeq ($(GPU),auto)
  GPU := $(shell $(QIMENG_PYTHON) -c 'import torch; c = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (9, 0); print("A100" if c == (8, 0) else "H100")' 2>/dev/null || echo H100)
endif

ifeq ($(GPU),H100)
  GPU_FLAGS := -gencode=arch=compute_90a,code=sm_90a
else ifeq ($(GPU),A100)
  GPU_FLAGS := -gencode=arch=compute_80,code=[compute_80,sm_80]
else
  $(error Unsupported GPU=$(GPU); expected auto, H100, or A100)
endif

ifneq ($(strip $(shell cat $(GPU_STAMP) 2>/dev/null)),$(GPU))
.PHONY: $(GPU_STAMP)
endif
DEPS := Makefile $(GPU_STAMP) $(wildcard *.cuh)

EXT_SUFFIX := $(shell $(QIMENG_PYTHON) -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
TARGET := $(MODULE)$(EXT_SUFFIX)
PY_INC := $(shell $(QIMENG_PYTHON) -c 'import sysconfig; print("-I" + sysconfig.get_path("include"))')
PYBIND_INC := $(shell $(QIMENG_PYTHON) -c 'import pybind11; print("-I" + pybind11.get_include())' 2>/dev/null || true)
TORCH_INC := $(shell $(QIMENG_PYTHON) -c 'from torch.utils.cpp_extension import include_paths; print(" ".join("-I" + p for p in include_paths()))')
TORCH_LIB_DIR := $(shell $(QIMENG_PYTHON) -c 'from torch.utils.cpp_extension import library_paths; print(library_paths()[0])')
TORCH_ABI := $(shell $(QIMENG_PYTHON) -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')

NVCCFLAGS := -std=c++20 -O3 -DNDEBUG \
             $(GPU_FLAGS) \
             -D_GLIBCXX_USE_CXX11_ABI=$(TORCH_ABI) \
             -DMK_PREFILL_MODULE_NAME=$(MODULE) \
             -DMK_PREFILL_GPU_TARGET=\"$(GPU)\" \
             --expt-relaxed-constexpr \
             -Xcudafe=--diag_suppress=3189 \
             -Xcompiler=-fPIC -Xcompiler=-Wno-psabi -Xcompiler=-fno-strict-aliasing \
             -Xptxas=-O3 -lineinfo \
             -I. $(PYBIND_INC) $(TORCH_INC) $(PY_INC) \
             -shared \
             -L$(TORCH_LIB_DIR) -Xlinker=-rpath,$(TORCH_LIB_DIR) \
             -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_cuda -ltorch_python \
             -lcudart
NVCCFLAGS += $(NVCCFLAGS_EXTRA)
endif

.PHONY: all clean
all: $(TARGET)

$(GPU_STAMP):
	@printf '%s\n' '$(GPU)' > $@

$(TARGET): $(SRC) $(DEPS)
	$(NVCC) $(NVCCFLAGS) $(SRC) -o $@

clean:
	rm -f $(MODULE)*.so qimeng_llama3_2_1b_h100_prefill_kernel*.so $(GPU_STAMP)
