# Pi0 H100 Whole-Model Persistent MegaKernel (SM90)
#
# Usage:
#   make QIMENG_PYTHON=<python>
#   make build-watchdog   # enables debug barrier/mbarrier timeout traps (-UNDEBUG)

ifdef CUDA_HOME
NVCC ?= $(CUDA_HOME)/bin/nvcc
else
NVCC ?= nvcc
endif
PYTHON ?= python3
QIMENG_PYTHON ?= $(PYTHON)
MK_INCLUDE_DIR ?= $(shell $(QIMENG_PYTHON) -c "import pathlib; p=pathlib.Path('.').resolve(); h=[d/'include' for d in (p,*p.parents) if (d/'include'/'megakernel'/'common'/'barrier.cuh').is_file()]; print(h[0] if h else pathlib.Path(__import__('qimeng_megakernel').__file__).resolve().parent/'include')")
GPU ?= H100

ifeq ($(GPU),H100)
  GPU_FLAGS := -gencode=arch=compute_90a,code=sm_90a
else
  $(error Unsupported GPU=$(GPU); expected H100)
endif

MK_MODULE_NAME ?= qimeng_pi0_h100_kernel
EXT_SUFFIX := $(shell $(QIMENG_PYTHON) -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
TARGET := $(MK_MODULE_NAME)$(EXT_SUFFIX)
SRC := mk.cu

PY_INC := $(shell $(QIMENG_PYTHON) -c "import sysconfig; print('-I' + sysconfig.get_path('include'))")
PYBIND_INC := $(shell $(QIMENG_PYTHON) -c "import pybind11; print('-I' + pybind11.get_include())" 2>/dev/null || true)
TORCH_INC := $(shell $(QIMENG_PYTHON) -c "import torch.utils.cpp_extension as e; print(' '.join('-I' + p for p in e.include_paths()))")
TORCH_LIB := $(shell $(QIMENG_PYTHON) -c "import torch.utils.cpp_extension as e; print(' '.join('-L' + p for p in e.library_paths()))")
TORCH_RPATH := $(shell $(QIMENG_PYTHON) -c "import torch.utils.cpp_extension as e; print(' '.join('-Xlinker=-rpath,' + p for p in e.library_paths()))")
TORCH_ABI := $(shell $(QIMENG_PYTHON) -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))")
PY_LDFLAGS := $(shell $(QIMENG_PYTHON) -c "import sysconfig; print('-L' + (sysconfig.get_config_var('LIBDIR') or '') + ' ' + (sysconfig.get_config_var('LIBS') or ''))")

# Resolve the shared WGMMA header's relative includes to these local headers.
NVCCFLAGS := -O3 -std=c++20 $(GPU_FLAGS) -DNDEBUG \
    --use_fast_math --expt-extended-lambda --expt-relaxed-constexpr \
    -Xcompiler=-fPIC -Xcompiler=-Wno-psabi -Xcompiler=-fno-strict-aliasing \
    -Xptxas=--verbose -Xptxas=--warn-on-spills -Xptxas=-O3 \
    -lineinfo -shared \
    -D_GLIBCXX_USE_CXX11_ABI=$(TORCH_ABI) -DMK_MODULE_NAME=$(MK_MODULE_NAME) \
    -I. -Iinclude -I$(MK_INCLUDE_DIR) -Iinclude/gemm $(PY_INC) $(PYBIND_INC) $(TORCH_INC) \
    $(TORCH_LIB) $(TORCH_RPATH) $(PY_LDFLAGS) \
    -ltorch_python -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -lcuda

DEPS := Makefile $(wildcard *.cu *.cuh ops/*.cu include/*.cuh include/*/*.cuh) \
    $(addprefix $(MK_INCLUDE_DIR)/megakernel/,common/barrier.cuh sm90/mbarrier.cuh sm90/wgmma_tma.cuh)

.PHONY: all clean build-watchdog

all: $(TARGET)

$(TARGET): $(SRC) $(DEPS)
	$(NVCC) $(NVCCFLAGS) $(NVCCFLAGS_EXTRA) $(SRC) -o $@

clean:
	rm -f $(MK_MODULE_NAME)*.so

build-watchdog:
	$(MAKE) -B NVCCFLAGS_EXTRA="$(NVCCFLAGS_EXTRA) -UNDEBUG" all
