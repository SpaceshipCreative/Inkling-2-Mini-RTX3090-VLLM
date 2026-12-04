# Inkling-2-Mini on RTX 3090 (Ampere `sm_86`) — Custom vLLM + Vendored Humming Kernels

Fork of [`vllm-project/vllm`](https://github.com/vllm-project/vllm) with [`vllm-project/humming`](https://github.com/vllm-project/humming) vendored in-tree at [`third_party/humming/`](third_party/humming/) for custom `sm_86` (2× RTX 3090 NVLink / 48 GB VRAM) kernel development for `thinkingmachines/Inkling-2-Mini`.

## Upstream Base Revisions

- **vLLM (`upstream/main`)**: `020d3b0e423668e10d3e5db82eb05bb7bf86412e` (includes Inkling 2 Mini PR `#69028` and Ampere/Ada SM80/SM86/SM89 PR `#69165`).
- **Humming (`vllm-project/humming`, `main`)**: `75285ba9bfeea405649c4cf1b61171657c539e22` vendored under `third_party/humming/` (Apache-2.0).

## How In-Tree Humming Works

`vllm/utils/import_utils.py` (`ensure_vendored_humming_on_path`) and `vllm/utils/humming.py` automatically prepend `third_party/humming` to `sys.path` when running from a source/editable checkout, so edits to Humming's CUDA `.cuh` templates and SM8x heuristics take effect immediately on the next JIT compile (Humming hashes `.cuh` mtimes in `humming/jit/compiler.py`).

- Set `VLLM_USE_EXTERNAL_HUMMING=1` to bypass the vendored copy and use an externally installed `humming-kernels` package.
- For non-editable / container builds, install the vendored package directly:
  ```bash
  pip install --no-deps -e third_party/humming
  ```

## Key `sm_86` Inkling-2-Mini & Humming Kernel Files

- **vLLM Inkling 2 MoE & Humming wiring**:
  - `vllm/models/inkling2/nvidia/moe.py` — dispatches SM86 NVFP4 & MXFP8 routed experts to `HummingExperts`.
  - `vllm/models/inkling2/nvidia/ops/moe_sm90.py` — `HummingExperts`, router selection (`_select_kernel`), and BF16 SwiGLU (`_swiglu_kernel`).
  - `vllm/models/inkling2/nvidia/ops/moe_humming.py` — `HummingNVFP4Experts` helper.
  - `vllm/models/inkling2/nvidia/ops/attention.py`, `conv_mix.py`, `dspark.py`, `allreduce.py` — attention, short-conv/loop glue, DSpark drafter, and TP/NVLink collectives.
- **Vendored Humming SM86 JIT CUDA Kernels (`third_party/humming/humming/`)**:
  - `tune/sm8x.py` — `Sm80Heuristics` / `Sm86Heuristics` tile shapes, decode tiles, `evict_weights_first`.
  - `include/humming/kernel/humming.cuh` — main GEMM / indexed-MoE kernel template.
  - `include/humming/mma/wmma.cuh` — Ampere `mma.sync` warp-level tensor core instructions.
  - `include/humming/memory/` — `cp.async` G2S/S2R loaders & pipelines.
  - `include/humming/datatype/` — register-level NVFP4 (`e2m1`), FP8 (`e4m3`), and block-scale dequantization.
  - `include/humming/epilogue/` — epilogue & split-K reduction.

## Notable Upstream SM86 PRs to Watch / Cherry-Pick

- `vllm-project/vllm#71435` — one-launch cooperative MoE routing on SM86 (`-4.9%` decode TPOT).
- `vllm-project/vllm#71589` — pass routed rows as `valid_shape_m` in Humming NVFP4 experts.
- `vllm-project/vllm#71732` — narrow SM86 Humming expert tiles at low token counts (`-1.5%` to `-2.5%` decode TPOT).
