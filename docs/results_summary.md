# Results Summary

This file summarizes the measurements and validation checkpoints preserved in
this repository.

## Direct Pointer Wrapper

Source:

```text
artifacts_v2/direct_model_wrapper/
```

Recorded result:

| Item | Value |
| --- | ---: |
| `params_loaded` | `True` |
| `direct_pointer_api` | `True` |
| `requires_tvm_runtime` | `False` |
| `requires_dltensor` | `False` |
| `requires_malloc` | `False` |
| `compile_success` | `True` |
| `run_success` | `True` |
| `max_abs_err` | `1.90734863e-06` |
| `mean_abs_err` | `7.94728578e-07` |
| `argmax_action` | `5` |

Implemented graph pieces:

- `state[7] -> head[512]`
- fixed tau midpoint grid and cosine basis
- cosine embedding path `[32,64] -> [32,512]`
- elementwise head/cos embedding multiply
- two hidden linear/ReLU layers
- output linear layer `[32,512] -> [32,12]`
- mean over `num_taus` to produce `action[12]`
- argmax over `action[12]`

## Static Relax-Constant Optimization

Script:

```text
deploy/optimize_static_relax_constants.py
```

Recorded performance:

| Metric | Value |
| --- | ---: |
| baseline mean | `1.65151913 ms` |
| optimized mean | `1.04662503 ms` |
| speedup | `1.57794729x` |
| max absolute error | about `1.52587891e-05` |
| mean absolute error | about `7.273e-07` |

## All-Linear TIR Rewrite Experiment

The broader experimental workspace recorded an all-linear rewrite result with the
custom static TIR pass.

| Metric | Value |
| --- | ---: |
| baseline mean | `19.02898645 ms` |
| optimized mean | `1.75173719 ms` |
| speedup | `10.86292311x` |
| full-model max absolute error | `0.0` |
| full-model mean absolute error | `0.0` |

Rewritten functions included:

- `fused_matmul1_add1_relu1`
- `fused_matmul2_add1_relu1`
- `fused_matmul3_add2`
- `fused_matmul_add_relu`

## GAP8 First-Run Validation

Source:

```text
artifacts_v2/gap8_first_run/iqn_gap8_first_run/
```

Firmware behavior:

- initializes the AI-deck CPX console path
- mounts `model_weights.bin` from ReadFS
- binds GAP8 weight reads through `model_weights_init(...)`
- runs fixed validation vectors on boot
- prints compact lines:

```text
IQN_VALIDATION_START
IQN_TEST 0 max_abs_u1e6=... mean_abs_u1e6=... argmax=... expected=... PASS
IQN_VALIDATION_DONE pass=X/Y max_abs_overall_u1e6=... PASS
```

Validation threshold:

- `max_abs_err < 1e-3`
- expected argmax must match `model_argmax12(action12)`
- every `action12` value must be finite

Current hardware state:

- official Bitcraze `hello_world_gap8` build passed
- official `hello_world_gap8` flash passed
- IQN GAP8 firmware image build passed
- IQN GAP8 firmware flash returned exit code `0`
- host-side cflib console connection succeeded, but the validation report was not
  yet visible on the host capture

Therefore the deployment code is preserved here, while final host-visible GAP8
validation capture remains the next hardware verification item.
