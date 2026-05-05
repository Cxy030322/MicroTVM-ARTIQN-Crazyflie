/*
 * IQN GAP8 first-run entry point for Bitcraze AI-deck 1.1.
 *
 * This is a direct-pointer smoke test. It intentionally does not use TVM
 * runtime objects, DLTensor, malloc, or dynamic allocation.
 */

#include "pmsis.h"
#include "bsp/bsp.h"
#include "bsp/flash.h"
#include "bsp/flash/hyperflash.h"
#include "bsp/fs.h"
#include "bsp/fs/readfs.h"
#include "cpx.h"

#include "gap8_validation_vectors.h"
#include "model_run.h"
#include "model_weights.h"

#define VALIDATION_MAX_ABS_ERR_THRESHOLD 0.001f

typedef struct
{
    int max_abs_u1e6;
    int mean_abs_u1e6;
    int argmax;
    int expected_argmax;
    int pass;
    int values_ok;
    int weight_error;
} validation_result_t;

static struct pi_device flash_device;
static struct pi_hyperflash_conf flash_conf;
static struct pi_device fs_device;
static struct pi_readfs_conf fs_conf;
static pi_fs_file_t *weights_file = 0;

static float abs_f32(float value)
{
    return value < 0.0f ? -value : value;
}

static int is_valid_f32(float value)
{
    return (value == value) && (value <= 3.402823466e+38f) && (value >= -3.402823466e+38f);
}

static int float_to_micro(float value)
{
    float scaled = value * 1000000.0f;
    if (scaled >= 0.0f)
    {
        return (int)(scaled + 0.5f);
    }
    return (int)(scaled - 0.5f);
}

static int read_model_weights(unsigned int byte_offset, void *dst, unsigned int byte_size)
{
    if ((weights_file == 0) || (dst == 0))
    {
        return -20;
    }

    if (pi_fs_seek(weights_file, byte_offset) != 0)
    {
        return -21;
    }

    int32_t read_size = pi_fs_direct_read(weights_file, dst, byte_size);
    return read_size == (int32_t)byte_size ? 0 : -22;
}

static int mount_model_weights(void)
{
    pi_hyperflash_conf_init(&flash_conf);
    pi_open_from_conf(&flash_device, &flash_conf);
    if (pi_flash_open(&flash_device))
    {
        cpxPrintToConsole(LOG_TO_CRTP, "IQN weights: flash_open FAIL\n");
        return -1;
    }

    pi_readfs_conf_init(&fs_conf);
    fs_conf.fs.flash = &flash_device;
    pi_open_from_conf(&fs_device, &fs_conf);
    if (pi_fs_mount(&fs_device))
    {
        cpxPrintToConsole(LOG_TO_CRTP, "IQN weights: readfs_mount FAIL\n");
        return -2;
    }

    weights_file = pi_fs_open(&fs_device, MODEL_WEIGHTS_BIN_NAME, 0);
    if (weights_file == 0)
    {
        cpxPrintToConsole(LOG_TO_CRTP, "IQN weights: open %s FAIL\n", MODEL_WEIGHTS_BIN_NAME);
        return -3;
    }

    if (weights_file->size != (unsigned int)MODEL_WEIGHTS_BYTE_SIZE)
    {
        cpxPrintToConsole(
            LOG_TO_CRTP,
            "IQN weights: size=%d expected=%d FAIL\n",
            weights_file->size,
            MODEL_WEIGHTS_BYTE_SIZE);
        return -4;
    }

    int init_status = model_weights_init(read_model_weights, weights_file->size);
    if (init_status != 0)
    {
        cpxPrintToConsole(LOG_TO_CRTP, "IQN weights: bind=%d FAIL\n", init_status);
        return -5;
    }

    cpxPrintToConsole(
        LOG_TO_CRTP,
        "IQN weights: readfs bytes=%d row_stream=1\n",
        weights_file->size);

    return 0;
}

static int validate_one_test(int test_index, float *action12, validation_result_t *result)
{
    float max_abs_err = 0.0f;
    float mean_abs_err = 0.0f;
    int values_ok = 1;

    model_run(gap8_test_states[test_index], action12);
    int weight_error = model_weights_last_error();
    int argmax = model_argmax12(action12);

    for (int a = 0; a < MODEL_ACTION_SIZE; ++a)
    {
        if (!is_valid_f32(action12[a]))
        {
            values_ok = 0;
            continue;
        }

        float diff = abs_f32(action12[a] - gap8_expected_actions[test_index][a]);
        if (diff > max_abs_err)
        {
            max_abs_err = diff;
        }
        mean_abs_err += diff;
    }

    mean_abs_err /= (float)MODEL_ACTION_SIZE;

    int pass = values_ok &&
               (weight_error == 0) &&
               (max_abs_err < VALIDATION_MAX_ABS_ERR_THRESHOLD) &&
               (argmax == gap8_expected_argmax[test_index]);

    result->max_abs_u1e6 = float_to_micro(max_abs_err);
    result->mean_abs_u1e6 = float_to_micro(mean_abs_err);
    result->argmax = argmax;
    result->expected_argmax = gap8_expected_argmax[test_index];
    result->pass = pass;
    result->values_ok = values_ok;
    result->weight_error = weight_error;

    return pass;
}

static void print_validation_report(const validation_result_t *results, int pass_count, int max_abs_overall_u1e6)
{
    cpxPrintToConsole(LOG_TO_CRTP, "IQN_VALIDATION_START\n");

    for (int test_index = 0; test_index < GAP8_VALIDATION_TEST_COUNT; ++test_index)
    {
        cpxPrintToConsole(
            LOG_TO_CRTP,
            "IQN_TEST %d max_abs_u1e6=%d mean_abs_u1e6=%d argmax=%d expected=%d %s\n",
            test_index,
            results[test_index].max_abs_u1e6,
            results[test_index].mean_abs_u1e6,
            results[test_index].argmax,
            results[test_index].expected_argmax,
            results[test_index].pass ? "PASS" : "FAIL");

        if (!results[test_index].values_ok)
        {
            cpxPrintToConsole(LOG_TO_CRTP, "IQN_TEST %d invalid_action12=1\n", test_index);
        }
        if (results[test_index].weight_error != 0)
        {
            cpxPrintToConsole(LOG_TO_CRTP, "IQN_TEST %d weight_read_error=%d\n", test_index, results[test_index].weight_error);
        }
    }

    cpxPrintToConsole(
        LOG_TO_CRTP,
        "IQN_VALIDATION_DONE pass=%d/%d max_abs_overall_u1e6=%d %s\n",
        pass_count,
        GAP8_VALIDATION_TEST_COUNT,
        max_abs_overall_u1e6,
        pass_count == GAP8_VALIDATION_TEST_COUNT ? "PASS" : "FAIL");
}

static void print_test_result(int test_index, const validation_result_t *result)
{
    cpxPrintToConsole(
        LOG_TO_CRTP,
        "IQN_TEST %d max_abs_u1e6=%d mean_abs_u1e6=%d argmax=%d expected=%d %s\n",
        test_index,
        result->max_abs_u1e6,
        result->mean_abs_u1e6,
        result->argmax,
        result->expected_argmax,
        result->pass ? "PASS" : "FAIL");

    if (!result->values_ok)
    {
        cpxPrintToConsole(LOG_TO_CRTP, "IQN_TEST %d invalid_action12=1\n", test_index);
    }
    if (result->weight_error != 0)
    {
        cpxPrintToConsole(LOG_TO_CRTP, "IQN_TEST %d weight_read_error=%d\n", test_index, result->weight_error);
    }
}

static void start_iqn_gap8_first_run(void)
{
    static float action12[MODEL_ACTION_SIZE];
    static validation_result_t results[GAP8_VALIDATION_TEST_COUNT];

    pi_bsp_init();
    cpxInit();

    for (int i = 0; i < 5; ++i)
    {
        cpxPrintToConsole(LOG_TO_CRTP, "IQN_VALIDATION_START\n");
        pi_time_wait_us(1000 * 1000);
    }

    if (mount_model_weights() != 0)
    {
        while (1)
        {
            cpxPrintToConsole(LOG_TO_CRTP, "IQN_VALIDATION_START\n");
            cpxPrintToConsole(LOG_TO_CRTP, "IQN_VALIDATION_DONE pass=0/%d max_abs_overall_u1e6=0 FAIL\n", GAP8_VALIDATION_TEST_COUNT);
            pi_time_wait_us(1000 * 1000);
        }
    }

    int pass_count = 0;
    int max_abs_overall_u1e6 = 0;
    for (int test_index = 0; test_index < GAP8_VALIDATION_TEST_COUNT; ++test_index)
    {
        cpxPrintToConsole(LOG_TO_CRTP, "IQN_TEST %d RUNNING\n", test_index);
        pass_count += validate_one_test(test_index, action12, &results[test_index]);
        print_test_result(test_index, &results[test_index]);
        if (results[test_index].max_abs_u1e6 > max_abs_overall_u1e6)
        {
            max_abs_overall_u1e6 = results[test_index].max_abs_u1e6;
        }
    }

    while (1)
    {
        print_validation_report(results, pass_count, max_abs_overall_u1e6);
        pi_time_wait_us(2000 * 1000);
    }
}

int main(void)
{
    return pmsis_kickoff((void *)start_iqn_gap8_first_run);
}
