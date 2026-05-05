#!/usr/bin/env python3
"""Generate an AI-deck/GAP8 first-run porting package.

This script intentionally does not modify the TVM source tree or the existing
direct model wrapper. It creates a bring-up package under artifacts_v2.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts_v2"
DIRECT_WRAPPER = ARTIFACTS / "direct_model_wrapper"
PORTING_PREP = ARTIFACTS / "aideck_porting_prep"
OUT_DIR = ARTIFACTS / "gap8_first_run"
SKELETON_DIR = OUT_DIR / "iqn_gap8_first_run"

CORE_MODEL_FILES = [
    "model_run.c",
    "model_run.h",
    "model_weights.c",
    "model_weights.h",
]

OFFICIAL_SOURCES = {
    "hello_world": "https://www.bitcraze.io/documentation/repository/aideck-gap8-examples/master/examples/hello-world/",
    "gap8_development": "https://www.bitcraze.io/documentation/repository/aideck-gap8-examples/master/guides/step-by-step-gap8-development/",
    "flashing": "https://www.bitcraze.io/documentation/repository/aideck-gap8-examples/master/development/flashing/",
    "getting_started": "https://www.bitcraze.io/documentation/tutorials/getting-started-with-aideck/",
    "ai_deck_product": "https://www.bitcraze.io/products/ai-deck/",
}


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def command_available(command: str) -> bool:
    return shutil.which(command) is not None


def module_available(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def probe_crazyradio() -> dict[str, Any]:
    """Best-effort USB probe only; WSL pass-through can still fail at flash time."""

    result: dict[str, Any] = {
        "checked": True,
        "detected": False,
        "method": "not_checked",
        "usb_device_tree_present": Path("/dev/bus/usb").exists(),
        "note": "This is only a local probe. WSL USB pass-through and permissions can still prevent Crazyradio access.",
    }

    lsusb = shutil.which("lsusb")
    if not lsusb:
        result["method"] = "lsusb_not_available"
        return result

    try:
        completed = subprocess.run(
            [lsusb],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        result["method"] = "lsusb_failed"
        result["error"] = str(exc)
        return result

    output = completed.stdout + completed.stderr
    needles = ["Bitcraze", "Crazyradio", "1915:"]
    matches = [line for line in output.splitlines() if any(needle in line for needle in needles)]
    result["method"] = "lsusb"
    result["detected"] = bool(matches)
    result["matches"] = matches
    return result


def check_environment() -> dict[str, Any]:
    docker_path = shutil.which("docker")
    cfloader_path = shutil.which("cfloader")
    cfloader_module = module_available("cfloader")
    direct_wrapper_found = DIRECT_WRAPPER.is_dir() and all(
        (DIRECT_WRAPPER / name).is_file() for name in CORE_MODEL_FILES
    )

    return {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(ROOT),
        "docker_available": docker_path is not None,
        "docker_path": docker_path,
        "cfloader_available": cfloader_path is not None or cfloader_module,
        "cfloader_path": cfloader_path,
        "python_cfloader_module_available": cfloader_module,
        "python_executable": sys.executable,
        "direct_wrapper_path": str(DIRECT_WRAPPER),
        "direct_wrapper_found": direct_wrapper_found,
        "core_model_files": {
            name: (DIRECT_WRAPPER / name).is_file() for name in CORE_MODEL_FILES
        },
        "aideck_porting_prep_path": str(PORTING_PREP),
        "aideck_porting_prep_found": PORTING_PREP.is_dir(),
        "crazyradio_probe": probe_crazyradio(),
    }


def official_hello_world_doc() -> str:
    return f"""# Official AI-deck GAP8 hello_world bring-up

This first-run package is for AI-deck 1.1 on a Crazyflie, with the GAP8 on the
AI-deck. The first hardware step must be the official Bitcraze
`hello_world_gap8` example, not the IQN model.

Official references:

- Hello World Example: {OFFICIAL_SOURCES["hello_world"]}
- Step by step GAP8 development: {OFFICIAL_SOURCES["gap8_development"]}
- GAP8 flashing: {OFFICIAL_SOURCES["flashing"]}
- Getting started with the AI deck: {OFFICIAL_SOURCES["getting_started"]}

## 1. Clone the official examples

```bash
git clone https://github.com/bitcraze/aideck-gap8-examples.git
cd aideck-gap8-examples
```

Use this repository as the build root. The example paths below assume the
current directory is the root of `aideck-gap8-examples`.

## 2. Prepare the Docker build image

Bitcraze documents the GAP8 development environment through Docker. If you have
already created `aideck-with-autotiler`, reuse it. Otherwise the official flow is:

```bash
docker run --rm -it --name myAiDeckContainer bitcraze/aideck
cd /gap_sdk
source configs/ai_deck.sh
make autotiler
```

In a second terminal on the host:

```bash
docker commit myAiDeckContainer aideck-with-autotiler
```

Then exit the container:

```bash
exit
```

Note: the current IQN direct wrapper does not use the autotiler, but keeping the
same Docker image as the official examples reduces first-run variables.

## 3. Build official hello_world_gap8 first

```bash
docker run --rm -v ${{PWD}}:/module aideck-with-autotiler tools/build/make-example examples/other/hello_world_gap8 image
```

The expected GAP8 flash image is:

```text
examples/other/hello_world_gap8/BUILD/GAP8_V2/GCC_RISCV_FREERTOS/target.board.devices.flash.img
```

## 4. Flash with cfloader and Crazyradio PA

Replace `<CRAZYFLIE_URI>` with your Crazyflie radio URI, for example
`radio://0/80/2M` or `radio://0/80/2M/E7E7E7E7E7`.

```bash
python -m cfloader flash examples/other/hello_world_gap8/BUILD/GAP8_V2/GCC_RISCV_FREERTOS/target.board.devices.flash.img deck-bcAI:gap8-fw -w <CRAZYFLIE_URI>
```

Equivalent official command shape:

```bash
cfloader flash [binary] deck-bcAI:gap8-fw -w [CRAZYFLIE_URI]
```

## 5. Check CFclient console output

Connect to the Crazyflie in CFclient and open the Console tab. The expected
signal is a repeated GAP8 CPX console line:

```text
CPX: GAP8: Hello World
```

Some official pages show `CPX: GAP8: Hello world`; treat either capitalization
as the same successful hello-world signal.

## 6. WSL and Crazyradio warning

Do not assume Crazyradio USB access works from WSL. If `cfloader` cannot see the
radio or flashing fails before it really starts, run the flash step from one of:

- Windows CFclient/cfloader with USB access to Crazyradio PA
- Native Ubuntu
- Ubuntu VM with explicit USB pass-through

## 7. GAP8 bootloader warning

If `cfloader` hangs at 4% or 99%, Bitcraze documents this as a symptom of an old
GAP8 bootloader. AI-deck 1.1 Rev D or newer normally already has the bootloader,
but older decks may need a JTAG bootloader restore.

Do not try to rely on WSL for the JTAG bootloader restore. Bitcraze recommends
native Linux or a VM for the JTAG path.
"""


def iqn_main_c() -> str:
    return """/*
 * IQN GAP8 first-run entry point for Bitcraze AI-deck 1.1.
 *
 * This is a direct-pointer smoke test. It intentionally does not use TVM
 * runtime objects, DLTensor, malloc, or dynamic allocation.
 */

#include "pmsis.h"
#include "bsp/bsp.h"
#include "cpx.h"

#include "model_run.h"
#include "model_weights.h"

static int float_to_milli(float value)
{
    float scaled = value * 1000.0f;
    if (scaled >= 0.0f)
    {
        return (int)(scaled + 0.5f);
    }
    return (int)(scaled - 0.5f);
}

static void print_action_value(int index, float value)
{
    int milli = float_to_milli(value);
    const char *sign = "";

    if (milli < 0)
    {
        sign = "-";
        milli = -milli;
    }

    cpxPrintToConsole(
        LOG_TO_CRTP,
        "IQN action12[%d]=%s%d.%03d\\n",
        index,
        sign,
        milli / 1000,
        milli % 1000);
}

static void start_iqn_gap8_first_run(void)
{
    static const float state7[MODEL_STATE_SIZE] = {
        0.0f,
        0.0f,
        0.0f,
        0.0f,
        0.0f,
        0.0f,
        0.0f,
    };
    static float action12[MODEL_ACTION_SIZE];

    pi_bsp_init();
    cpxInit();

    cpxPrintToConsole(LOG_TO_CRTP, "IQN GAP8 first run: start\\n");

    model_run(state7, action12);
    int argmax = model_argmax12(action12);

    for (int i = 0; i < MODEL_ACTION_SIZE; ++i)
    {
        print_action_value(i, action12[i]);
    }

    cpxPrintToConsole(LOG_TO_CRTP, "IQN argmax=%d\\n", argmax);
    cpxPrintToConsole(LOG_TO_CRTP, "IQN GAP8 first run: done\\n");

    while (1)
    {
        pi_time_wait_us(1000 * 1000);
    }
}

int main(void)
{
    return pmsis_kickoff((void *)start_iqn_gap8_first_run);
}
"""


def iqn_makefile() -> str:
    return """io=uart
PMSIS_OS = freertos

APP = iqn_gap8_first_run

# Copy this directory to:
#   aideck-gap8-examples/examples/other/iqn_gap8_first_run
# The CPX paths below are relative to that location.
APP_SRCS += iqn_gap8_main.c
APP_SRCS += model_run.c
APP_SRCS += model_weights.c
APP_SRCS += ../../../lib/cpx/src/com.c
APP_SRCS += ../../../lib/cpx/src/cpx.c

APP_INC += .
APP_INC += ../../../lib/cpx/inc

APP_CFLAGS += -O3 -g
APP_CFLAGS += -DconfigUSE_TIMERS=1 -DINCLUDE_xTimerPendFunctionCall=1

# model_run.c calls cosf(). Depending on the GAP SDK/libc configuration,
# linking may need libm. If the linker reports an unresolved cosf symbol,
# try enabling the next line or use the GAP SDK's documented math linkage.
# APP_LDFLAGS += -lm

include $(RULES_DIR)/pmsis_rules.mk
"""


def copy_sources_sh() -> str:
    return """#!/usr/bin/env bash
set -euo pipefail

SRC="/home/cxy/work/TVM/deploy/artifacts_v2/direct_model_wrapper"
DST="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for name in model_run.c model_run.h model_weights.c model_weights.h; do
  cp "${SRC}/${name}" "${DST}/${name}"
done

echo "Copied model wrapper sources into ${DST}"
"""


def iqn_readme() -> str:
    return f"""# IQN GAP8 first-run skeleton

This directory is a first-run GAP8 project skeleton for AI-deck 1.1. It is only
for compile/link/console bring-up after the official `hello_world_gap8` example
has already worked on the real Crazyflie + AI-deck.

Official references:

- Hello World Example: {OFFICIAL_SOURCES["hello_world"]}
- GAP8 flashing: {OFFICIAL_SOURCES["flashing"]}
- AI-deck product specs: {OFFICIAL_SOURCES["ai_deck_product"]}

## What this skeleton does

- Initializes `pi_bsp_init()`.
- Initializes `cpxInit()`.
- Builds a fixed `state7` test input.
- Calls `model_run(state7, action12)`.
- Calls `model_argmax12(action12)`.
- Prints `action12` and `argmax` to CFclient via `cpxPrintToConsole(LOG_TO_CRTP, ...)`.
- Does not use `malloc`.
- Does not depend on TVM runtime or DLTensor.

The printed action values use fixed-point integer formatting to avoid adding a
separate float-printf variable during the first hardware run.

## Source copy step

The prepare script copies one snapshot of the model wrapper sources into this
directory. To refresh them later, run this from this directory:

```bash
./copy_sources.sh
```

It copies these files from:

```text
/home/cxy/work/TVM/deploy/artifacts_v2/direct_model_wrapper/
```

into this skeleton directory:

```text
model_run.c
model_run.h
model_weights.c
model_weights.h
```

## Where to place this project

Do not build it from the TVM tree. Copy the whole directory into the official
examples repository:

```bash
cp -a /home/cxy/work/TVM/deploy/artifacts_v2/gap8_first_run/iqn_gap8_first_run \\
  /path/to/aideck-gap8-examples/examples/other/
```

Then build from the `aideck-gap8-examples` repository root:

```bash
docker run --rm -v ${{PWD}}:/module aideck-with-autotiler tools/build/make-example examples/other/iqn_gap8_first_run image
```

Expected image:

```text
examples/other/iqn_gap8_first_run/BUILD/GAP8_V2/GCC_RISCV_FREERTOS/target.board.devices.flash.img
```

Flash template:

```bash
python -m cfloader flash examples/other/iqn_gap8_first_run/BUILD/GAP8_V2/GCC_RISCV_FREERTOS/target.board.devices.flash.img deck-bcAI:gap8-fw -w <CRAZYFLIE_URI>
```

## Expected risks

- `model_run.c` calls `cosf()`. If the link fails on `cosf`, try the commented
  `APP_LDFLAGS += -lm` line in the Makefile or follow the GAP SDK math-linking
  convention used by the local Docker image.
- The float32 weights are about 2.17 MiB. AI-deck HyperFlash/HyperRAM capacity
  is large enough for the data, but the current skeleton does not solve section
  placement into external memory.
- A first link attempt may fail with `.rodata` or L2 overflow. That is expected
  evidence for the next step: section placement and external-memory handling.
"""


def memory_report() -> str:
    return f"""# Memory and linking risk report

This report is for the IQN direct wrapper in:

```text
{DIRECT_WRAPPER}
```

## Current static model size

- Current float32 weights: about 2.17 MiB.
- Source-level estimate from the existing prep:
  - `static_weight_size_bytes`: 2,275,376
  - `static_weight_size_mib`: 2.169968
  - `total_static_const_data_mib`: 2.170406

## AI-deck memory reality

Bitcraze lists AI-deck 1.1 external memory as 512 Mbit HyperFlash and
64 Mbit HyperRAM:

```text
{OFFICIAL_SOURCES["ai_deck_product"]}
```

That external capacity is enough to store the float32 weights.

The GAP8 internal L2/L1 memory cannot hold the full model weights at once. GAP8
executes from L2 after boot/loading, and a naive build that places all `const`
weights into internal `.rodata`/L2 may overflow during link or image generation.

## First-run policy

For this first run, the goal is only:

1. Build the official `hello_world_gap8`.
2. Flash it via `deck-bcAI:gap8-fw`.
3. Confirm `CPX: GAP8: Hello World` in CFclient.
4. Try to compile/link `iqn_gap8_first_run`.

If the IQN build/link fails with `.rodata` or L2 overflow, that is the expected
next data point. The next step would be section placement and external
HyperFlash/HyperRAM handling, not more TVM pass work.

## Do not change model numeric policy here

- Do not suggest int8 as the next step. The previous PTQ policy accuracy was
  unacceptable.
- Do not make float16 the mainline workaround for this stage. External storage
  capacity is already enough, and float16 does not solve the issue of placing a
  complete model into GAP8 internal L2.

## Link risks

- `model_run.c` includes `<math.h>` and calls `cosf()`.
- If `cosf` is unresolved, try `APP_LDFLAGS += -lm` or the GAP SDK math-linking
  convention used by the Bitcraze Docker image.
- If the link fails before `cosf`, inspect the map/linker output first for
  `.rodata`, L2, or flash-image placement errors.
"""


def commands_doc() -> str:
    return f"""# Commands to run

Run these steps from the root of the official `aideck-gap8-examples` repository
unless a command says otherwise.

Official references:

- Hello World Example: {OFFICIAL_SOURCES["hello_world"]}
- GAP8 flashing: {OFFICIAL_SOURCES["flashing"]}
- Getting started with AI-deck: {OFFICIAL_SOURCES["getting_started"]}

## 1. Clone examples

```bash
git clone https://github.com/bitcraze/aideck-gap8-examples.git
cd aideck-gap8-examples
```

## 2. Build official hello_world_gap8 first

```bash
docker run --rm -v ${{PWD}}:/module aideck-with-autotiler tools/build/make-example examples/other/hello_world_gap8 image
```

Expected image:

```text
examples/other/hello_world_gap8/BUILD/GAP8_V2/GCC_RISCV_FREERTOS/target.board.devices.flash.img
```

## 3. Find the Crazyflie URI

Use CFclient with Crazyradio PA attached:

1. Open CFclient.
2. Use the Connect dialog or bootloader Scan flow.
3. Choose a `radio://...` URI, not `usb://...`.

Typical examples:

```text
radio://0/80/2M
radio://0/80/2M/E7E7E7E7E7
```

## 4. Flash official hello_world_gap8

Template:

```bash
python -m cfloader flash <target.board.devices.flash.img> deck-bcAI:gap8-fw -w <CRAZYFLIE_URI>
```

Concrete hello-world template:

```bash
python -m cfloader flash examples/other/hello_world_gap8/BUILD/GAP8_V2/GCC_RISCV_FREERTOS/target.board.devices.flash.img deck-bcAI:gap8-fw -w <CRAZYFLIE_URI>
```

Then connect in CFclient and check the Console tab for:

```text
CPX: GAP8: Hello World
```

## 5. Copy IQN first-run skeleton into examples

From this generated package:

```bash
cd /home/cxy/work/TVM/deploy/artifacts_v2/gap8_first_run/iqn_gap8_first_run
./copy_sources.sh
```

Then copy it into the official examples tree:

```bash
cp -a /home/cxy/work/TVM/deploy/artifacts_v2/gap8_first_run/iqn_gap8_first_run \\
  /path/to/aideck-gap8-examples/examples/other/
```

## 6. Build IQN first-run image

From `/path/to/aideck-gap8-examples`:

```bash
docker run --rm -v ${{PWD}}:/module aideck-with-autotiler tools/build/make-example examples/other/iqn_gap8_first_run image
```

Expected image:

```text
examples/other/iqn_gap8_first_run/BUILD/GAP8_V2/GCC_RISCV_FREERTOS/target.board.devices.flash.img
```

## 7. Flash IQN first-run image

```bash
python -m cfloader flash examples/other/iqn_gap8_first_run/BUILD/GAP8_V2/GCC_RISCV_FREERTOS/target.board.devices.flash.img deck-bcAI:gap8-fw -w <CRAZYFLIE_URI>
```

Then check CFclient Console for lines like:

```text
IQN GAP8 first run: start
IQN action12[0]=...
IQN argmax=...
IQN GAP8 first run: done
```

## 8. WSL fallback

If WSL cannot access Crazyradio PA or `cfloader` cannot communicate reliably,
move the flash step to one of:

- Windows CFclient/cfloader
- Native Ubuntu
- Ubuntu VM with Crazyradio USB pass-through

If flashing hangs at 4% or 99%, suspect an old GAP8 bootloader. Restoring that
bootloader requires JTAG and should be done from native Linux or a VM, not WSL.
"""


def report_text(report: dict[str, Any]) -> str:
    generated_docs = "\n".join(f"- {path}" for path in report["generated_docs"])
    risks = "\n".join(f"- {risk}" for risk in report["known_risks"])
    return f"""GAP8 first-run package report
================================

docker_available: {report["docker_available"]}
docker_path: {report.get("docker_path")}

cfloader_available: {report["cfloader_available"]}
cfloader_path: {report.get("cfloader_path")}
python_cfloader_module_available: {report.get("python_cfloader_module_available")}

direct_wrapper_found: {report["direct_wrapper_found"]}
aideck_porting_prep_found: {report["aideck_porting_prep_found"]}

generated_skeleton_path: {report["generated_skeleton_path"]}

generated_docs:
{generated_docs}

expected_first_step: {report["expected_first_step"]}
expected_second_step: {report["expected_second_step"]}

known_risks:
{risks}

crazyradio_probe:
{json.dumps(report["crazyradio_probe"], indent=2, sort_keys=True)}
"""


def generate_package(env: dict[str, Any]) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SKELETON_DIR.mkdir(parents=True, exist_ok=True)

    docs = {
        OUT_DIR / "01_official_hello_world_bringup.md": official_hello_world_doc(),
        OUT_DIR / "02_memory_and_linking_risk_report.md": memory_report(),
        OUT_DIR / "03_commands_to_run.md": commands_doc(),
        SKELETON_DIR / "iqn_gap8_main.c": iqn_main_c(),
        SKELETON_DIR / "Makefile": iqn_makefile(),
        SKELETON_DIR / "README_IQN_GAP8_FIRST_RUN.md": iqn_readme(),
        SKELETON_DIR / "copy_sources.sh": copy_sources_sh(),
    }

    for path, text in docs.items():
        write_text(path, text)

    for name in CORE_MODEL_FILES:
        src = DIRECT_WRAPPER / name
        dst = SKELETON_DIR / name
        if src.is_file():
            shutil.copy2(src, dst)

    copy_script = SKELETON_DIR / "copy_sources.sh"
    current_mode = copy_script.stat().st_mode
    copy_script.chmod(current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    report: dict[str, Any] = {
        "docker_available": env["docker_available"],
        "docker_path": env["docker_path"],
        "cfloader_available": env["cfloader_available"],
        "cfloader_path": env["cfloader_path"],
        "python_cfloader_module_available": env["python_cfloader_module_available"],
        "direct_wrapper_found": env["direct_wrapper_found"],
        "aideck_porting_prep_found": env["aideck_porting_prep_found"],
        "core_model_files": env["core_model_files"],
        "crazyradio_probe": env["crazyradio_probe"],
        "generated_skeleton_path": str(SKELETON_DIR),
        "generated_docs": [
            str(OUT_DIR / "01_official_hello_world_bringup.md"),
            str(OUT_DIR / "02_memory_and_linking_risk_report.md"),
            str(OUT_DIR / "03_commands_to_run.md"),
            str(SKELETON_DIR / "README_IQN_GAP8_FIRST_RUN.md"),
        ],
        "expected_first_step": "official hello_world_gap8",
        "expected_second_step": "build iqn_gap8_first_run",
        "known_risks": [
            "WSL USB/Crazyradio access",
            "GAP8 bootloader old",
            ".rodata/L2 overflow",
            "math/cosf linking if present",
            "external memory placement not solved yet",
        ],
        "official_sources": OFFICIAL_SOURCES,
    }

    write_text(OUT_DIR / "gap8_first_run_report.json", json.dumps(report, indent=2, sort_keys=True) + "\n")
    write_text(OUT_DIR / "gap8_first_run_report.txt", report_text(report))
    return report


def main() -> int:
    env = check_environment()
    report = generate_package(env)

    print("Generated GAP8 first-run package")
    print(f"output_dir: {OUT_DIR}")
    print(f"docker_available: {report['docker_available']}")
    print(f"cfloader_available: {report['cfloader_available']}")
    print(f"direct_wrapper_found: {report['direct_wrapper_found']}")
    print(f"skeleton: {report['generated_skeleton_path']}")
    print("expected_first_step: official hello_world_gap8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
