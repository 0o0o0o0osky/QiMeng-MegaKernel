# Pi0 H100 Schedule

Layout mirrors `models/LLM/.../decode_schedule/`, named `schedule` for whole-model VLA execution:

- `fused/` — untiled PyTorch reference ops (baseline-to-fused verification)
- `instructions/instruction_defs.py` — typed instruction definitions compiled by `instructions/unified_compiler.py` into `kernel/instruction_list.cuh` opcodes
- `instructions/python_vm.py` — tiled Python VM handlers (fused-to-PyVM verification)
- `instructions/scheduler.py` — shape-specialized instruction emitters
- `globs.py` / `pi0_config.py` / `mk_kernel.py` — global tensor pack, config, and single-DSO kernel loader

Kernels live in `../kernel/`.
