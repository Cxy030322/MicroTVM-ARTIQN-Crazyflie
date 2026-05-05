# GAP8 Bring-Up Log

Target hardware:

- Crazyflie plus AI-deck 1.1
- Crazyflie STM32 is the flight controller
- AI-deck GAP8 is the inference target
- radio URI used during bring-up: `radio://0/80/2M`

## Confirmed Environment

- Docker in WSL works.
- Bitcraze Docker image path works for official GAP8 examples.
- `cfloader` works from the WSL environment.
- Crazyradio USB forwarding into WSL works.
- cflib can connect to the Crazyflie using `radio://0/80/2M`.

Observed cflib connection/capture lifecycle:

```text
[OPENING LINK] radio://0/80/2M
[CONNECTED] radio://0/80/2M
[DISCONNECTED] radio://0/80/2M
```

## Official Bitcraze Baseline

The official `hello_world_gap8` example was used as the baseline bring-up check.

Confirmed:

- official `hello_world_gap8` build passed
- official `hello_world_gap8` was flashed to `deck-bcAI:gap8-fw`
- flash command returned exit code `0`

This established that the Docker build path, GAP8 image format, deck flashing
path, Crazyradio forwarding, and `cfloader` path were working.

## IQN GAP8 Firmware

The IQN first-run firmware is based on:

```text
artifacts_v2/gap8_first_run/iqn_gap8_first_run/
```

The firmware includes:

- `iqn_gap8_main.c`
- `model_run.c/.h`
- `model_weights.c/.h`
- `gap8_validation_vectors.h`
- generated `model_weights.bin` at build time

The Makefile adds the Bitcraze CPX sources:

```make
APP_SRCS += ../../../lib/cpx/src/com.c
APP_SRCS += ../../../lib/cpx/src/cpx.c
APP_INC += ../../../lib/cpx/inc
```

The GAP8 application initializes CPX and prints through:

```c
cpxInit();
cpxPrintToConsole(LOG_TO_CRTP, "...\\n");
```

## Weight Storage Decision

The PC direct wrapper stores about 2.17 MiB of weights as C arrays. Putting that
full table into GAP8 L2 `.rodata` overflows the target memory, so the GAP8
first-run variant uses:

- `model_weights.bin`
- ReadFS
- row/block weight streaming through `model_weights_init(...)`

`model_weights.bin` is a generated build input and is intentionally excluded from
git.

## Current Validation Status

Confirmed:

- IQN GAP8 firmware build passed.
- IQN GAP8 firmware flash returned exit code `0`.
- Python/cflib could open and close the Crazyflie link.

Not yet confirmed:

- host-visible GAP8 validation report capture

Expected report shape:

```text
IQN_VALIDATION_START
IQN_TEST 0 max_abs_u1e6=... mean_abs_u1e6=... argmax=... expected=... PASS
IQN_TEST 1 max_abs_u1e6=... mean_abs_u1e6=... argmax=... expected=... PASS
IQN_VALIDATION_DONE pass=5/5 max_abs_overall_u1e6=... PASS
```

The current Step 1 status is: build and flash path passed, but final
host-visible validation capture is still pending.

## Useful Commands

Build the GAP8 image from the Bitcraze example tree:

```bash
docker run --rm \
  -v /home/cxy/work/TVM/aideck-gap8-examples:/module \
  bitcraze/aideck:latest \
  tools/build/make-example examples/other/iqn_gap8_first_run image
```

Expected image path:

```text
/home/cxy/work/TVM/aideck-gap8-examples/examples/other/iqn_gap8_first_run/BUILD/GAP8_V2/GCC_RISCV_FREERTOS/target.board.devices.flash.img
```

Flash command used during bring-up:

```bash
/home/cxy/tvm_venv/bin/cfloader flash \
  /home/cxy/work/TVM/aideck-gap8-examples/examples/other/iqn_gap8_first_run/BUILD/GAP8_V2/GCC_RISCV_FREERTOS/target.board.devices.flash.img \
  deck-bcAI:gap8-fw \
  -w "radio://0/80/2M"
```

If WSL USB permissions need refreshing before using Crazyradio:

```bash
DEV=$(lsusb | awk '/1915:7777/ {gsub(":", "", $4); print "/dev/bus/usb/" $2 "/" $4}')
sudo chmod a+rw "$DEV"
```
