# MicroTVM-ARTIQN-Crazyflie

This repository is a clean, minimal project snapshot for taking an IQN/ARTIQN-style
policy from TVM lowering experiments toward Bitcraze Crazyflie AI-deck deployment.

It is intentionally not a copy of the full TVM source tree, Python virtual
environment, Docker cache, model checkpoint directory, or GAP8 build output. The
repository keeps only the custom pass, deployment scripts, runtime-free C wrapper,
and the current AI-deck GAP8 first-run firmware sources.

## Repository Layout

```text
tvm_pass/
  fuse_head_epilogue.cc

deploy/
  optimize_static_relax_constants.py
  prepare_gap8_first_run.py

artifacts_v2/
  direct_model_wrapper/
    model_run.c/.h
    model_weights.c/.h
    test_model_run.c
    direct_model_wrapper_report.*
    test_output.txt

  gap8_first_run/iqn_gap8_first_run/
    Makefile
    iqn_gap8_main.c
    model_run.c/.h
    model_weights.c/.h
    gap8_validation_vectors.h
    generate_gap8_validation_vectors.py

docs/
  results_summary.md
  gap8_bringup_log.md
```

## Project Goal

The target system is Crazyflie plus AI-deck 1.1:

- Crazyflie STM32 remains the flight controller.
- AI-deck GAP8 is the model inference target.
- The current deployment path is runtime-free C inference on GAP8, not TVM runtime
  execution on the deck.
- The policy input/output ABI is fixed-shape `state7 -> action12`.

## TVM / TIR Work

`tvm_pass/fuse_head_epilogue.cc` is a custom static-shape `s_tir` transform pass
for fusing linear-layer epilogues. It targets matmul/add/ReLU style kernels and
removes intermediate buffers such as `matmul_intermediate` and
`T_add_intermediate` when the shape pattern is known statically.

`deploy/optimize_static_relax_constants.py` contains the static Relax-constant
optimization workflow used before wrapper generation. `deploy/prepare_gap8_first_run.py`
packages the direct wrapper into the GAP8 example skeleton.

## Performance Snapshot

The current reports record:

- Static Relax-constant optimization:
  - baseline mean: `1.65151913 ms`
  - optimized mean: `1.04662503 ms`
  - speedup: `1.57794729x`
  - max absolute error: about `1.53e-5`

- All-linear TIR rewrite experiment:
  - baseline mean: `19.02898645 ms`
  - optimized mean: `1.75173719 ms`
  - speedup: `10.86292311x`
  - full-model max/mean absolute error: `0.0`

The purpose of this repository is to preserve the deployment-relevant outputs of
that work without vendoring the full experimental workspace.

## Runtime-Free C Wrapper

`artifacts_v2/direct_model_wrapper/` contains the PC-side direct pointer wrapper:

- no TVM runtime dependency
- no DLTensor dependency
- no `malloc`
- scalar C implementation of the fixed IQN graph
- static-shape ABI: `model_run(state7, action12)`
- helper argmax API for `action12`

The recorded PC validation result is:

- `max_abs_err: 1.90734863e-06`
- `mean_abs_err: 7.94728578e-07`
- `argmax_action: 5`

## GAP8 Deployment State

The current GAP8 first-run firmware lives in
`artifacts_v2/gap8_first_run/iqn_gap8_first_run/`.

Important implementation details:

- GAP8 output uses the Bitcraze CPX console path via `cpxInit()` and
  `cpxPrintToConsole(LOG_TO_CRTP, ...)`.
- Validation runs automatically on boot.
- Validation compares fixed `state7` vectors against generated PC/reference
  `action12` values and expected argmax values.
- Errors are printed as scaled integer micro-units, for example
  `max_abs_u1e6=...`, to avoid relying on float formatting over the deck console.
- The model weights are streamed from `model_weights.bin` through ReadFS instead
  of compiling the full 2.17 MiB weight table into GAP8 L2 `.rodata`.

`model_weights.bin` is generated and intentionally not committed. Regenerate it
from the direct wrapper before building the GAP8 image:

```bash
cd artifacts_v2/gap8_first_run/iqn_gap8_first_run
python3 generate_gap8_validation_vectors.py
```

For the Bitcraze AI-deck example tree, copy or overlay this directory into:

```text
aideck-gap8-examples/examples/other/iqn_gap8_first_run
```

Then build with the Bitcraze Docker image:

```bash
docker run --rm \
  -v /path/to/aideck-gap8-examples:/module \
  bitcraze/aideck:latest \
  tools/build/make-example examples/other/iqn_gap8_first_run image
```

Flash target used during bring-up:

```bash
cfloader flash \
  /path/to/aideck-gap8-examples/examples/other/iqn_gap8_first_run/BUILD/GAP8_V2/GCC_RISCV_FREERTOS/target.board.devices.flash.img \
  deck-bcAI:gap8-fw \
  -w "radio://0/80/2M"
```

See `docs/gap8_bringup_log.md` for the latest hardware bring-up notes.
