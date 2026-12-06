# Qwen2.5-3B A100 instruction-queue multi-batch decode kernel (B=2..16)
#
# Usage:
#   make QIMENG_PYTHON=/path/to/python
#   make build-watchdog   # enables debug barrier timeout traps (-UNDEBUG)

ifdef CUDA_HOME
NVCC ?= $(CUDA_HOME)/bin/nvcc
else
NVCC ?= nvcc
endif
PYTHON ?= python3
QIMENG_PYTHON ?= $(PYTHON)
CONDA_ENV ?= qimeng_megakernel

ifndef GPU
GPU := A100
endif

ifeq ($(GPU),A100)
  GPU_FLAGS := -arch=sm_80
else
  $(error Unsupported GPU=$(GPU); expected A100)
endif

MK_MODULE_NAME ?= qimeng_qwen2_5_3b_a100_multi_batch_kernel
EXT_SUFFIX := $(shell $(QIMENG_PYTHON) -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
TARGET := $(MK_MODULE_NAME)$(EXT_SUFFIX)
SRC := mk.cu

MK_INCLUDE_DIR ?= $(shell $(QIMENG_PYTHON) -c "import pathlib; p=pathlib.Path('.').resolve(); h=[d/'include' for d in (p,*p.parents) if (d/'include'/'megakernel'/'common'/'barrier.cuh').is_file()]; print(h[0] if h else pathlib.Path(__import__('qimeng_megakernel').__file__).resolve().parent/'include')")
PY_INC := $(shell $(QIMENG_PYTHON) -c "import sysconfig; print('-I' + sysconfig.get_path('include'))")
PYBIND_INC := $(shell $(QIMENG_PYTHON) -c "import pybind11; print('-I' + pybind11.get_include())" 2>/dev/null || true)
TORCH_INC := $(shell $(QIMENG_PYTHON) -c "import torch.utils.cpp_extension as e; print(' '.join('-I' + p for p in e.include_paths()))")
TORCH_LIB := $(shell $(QIMENG_PYTHON) -c "import torch.utils.cpp_extension as e; print(' '.join('-L' + p for p in e.library_paths()))")
TORCH_RPATH := $(shell $(QIMENG_PYTHON) -c "import torch.utils.cpp_extension as e; print(' '.join('-Xlinker=-rpath,' + p for p in e.library_paths()))")
TORCH_ABI := $(shell $(QIMENG_PYTHON) -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))")
PY_LDFLAGS := $(shell $(QIMENG_PYTHON) -c "import sysconfig; print('-L' + (sysconfig.get_config_var('LIBDIR') or '') + ' ' + (sysconfig.get_config_var('LIBS') or ''))")

NVCCFLAGS := -O3 -std=c++20 $(GPU_FLAGS) -DNDEBUG -DPROJECTION_K_LOOP_UNROLL=4 \
    --use_fast_math --expt-extended-lambda --expt-relaxed-constexpr \
    -Xcompiler=-fPIC -Xcompiler=-Wno-psabi -Xcompiler=-fno-strict-aliasing \
    -Xptxas=--verbose -Xptxas=--warn-on-spills -Xptxas=-O3 \
    -diag-suppress=3189 -lineinfo -shared \
    -D_GLIBCXX_USE_CXX11_ABI=$(TORCH_ABI) -DMK_MODULE_NAME=$(MK_MODULE_NAME) \
    -I. -Iinclude -I$(MK_INCLUDE_DIR) $(PY_INC) $(PYBIND_INC) $(TORCH_INC) \
    $(TORCH_LIB) $(TORCH_RPATH) $(PY_LDFLAGS) \
    -ltorch_python -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -lcuda

DEPS := Makefile $(wildcard *.cu *.cuh include/*.cuh include/*/*.cuh) \
    $(addprefix $(MK_INCLUDE_DIR)/megakernel/common/,tensor_view.cuh embed_argmax.cuh barrier.cuh executor.cuh torch_helpers.cuh warp_projection.cuh) \
    $(MK_INCLUDE_DIR)/megakernel/sm80/mb_attention.cuh

.PHONY: all clean build-with-env build-watchdog

all: $(TARGET)

$(TARGET): $(SRC) $(DEPS)
	$(NVCC) $(NVCCFLAGS) $(NVCCFLAGS_EXTRA) $(SRC) -o $@

clean:
	rm -f $(MK_MODULE_NAME)*.so

build-with-env:
	bash -c 'eval "$$(conda shell.bash hook)" && conda activate $(CONDA_ENV) && $(MAKE) all'

build-watchdog:
	$(MAKE) -B NVCCFLAGS_EXTRA="$(NVCCFLAGS_EXTRA) -UNDEBUG" all
