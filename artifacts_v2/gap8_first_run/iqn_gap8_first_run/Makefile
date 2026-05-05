io=uart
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
APP_CFLAGS += -DFS_PARTITIONTABLE_OFFSET=0x40000

READFS_FILES += $(abspath model_weights.bin)

# model_run.c calls cosf().
APP_LDFLAGS += -lm

include $(RULES_DIR)/pmsis_rules.mk
