/*
 * GAP8 runtime bindings for model_weights.bin in HyperFlash ReadFS.
 */

#include "model_weights.h"

static float iqn_tau_storage[MODEL_NUM_TAUS];
static float iqn_cos_basis_storage[MODEL_N_COS];
static float iqn_head_bias_storage[MODEL_LAYER_SIZE];
static float iqn_cos_embedding_bias_storage[MODEL_LAYER_SIZE];
static float iqn_hidden_layer_bias_storage[MODEL_LAYER_SIZE];
static float iqn_hidden_layer_2_bias_storage[MODEL_LAYER_SIZE];
static float iqn_output_layer_bias_storage[MODEL_ACTION_SIZE];
static float iqn_test_state7_storage[MODEL_STATE_SIZE];
static float iqn_expected_action12_storage[MODEL_ACTION_SIZE];

static model_weights_read_fn weight_reader = 0;
static int last_error = 0;

const float *iqn_tau = iqn_tau_storage;
const float *iqn_cos_basis = iqn_cos_basis_storage;
const float *iqn_head_weight = 0;
const float *iqn_head_bias = iqn_head_bias_storage;
const float *iqn_cos_embedding_weight = 0;
const float *iqn_cos_embedding_bias = iqn_cos_embedding_bias_storage;
const float *iqn_hidden_layer_weight = 0;
const float *iqn_hidden_layer_bias = iqn_hidden_layer_bias_storage;
const float *iqn_hidden_layer_2_weight = 0;
const float *iqn_hidden_layer_2_bias = iqn_hidden_layer_2_bias_storage;
const float *iqn_output_layer_weight = 0;
const float *iqn_output_layer_bias = iqn_output_layer_bias_storage;
const float *iqn_test_state7 = iqn_test_state7_storage;
const float *iqn_expected_action12 = iqn_expected_action12_storage;

static int load_array(unsigned int float_offset, float *dst, unsigned int count)
{
    return model_weights_read(float_offset, dst, count);
}

int model_weights_read(unsigned int float_offset, float *dst, unsigned int float_count)
{
    if ((weight_reader == 0) || (dst == 0))
    {
        last_error = -10;
        return -1;
    }

    unsigned int byte_offset = float_offset * MODEL_WEIGHT_BYTES_PER_FLOAT;
    unsigned int byte_size = float_count * MODEL_WEIGHT_BYTES_PER_FLOAT;
    int status = weight_reader(byte_offset, dst, byte_size);
    if (status != 0)
    {
        last_error = status;
        return status;
    }

    return 0;
}

void model_weights_clear_error(void)
{
    last_error = 0;
}

int model_weights_last_error(void)
{
    return last_error;
}

int model_weights_init(model_weights_read_fn reader, unsigned int byte_size)
{
    if ((reader == 0) || (byte_size != (unsigned int)MODEL_WEIGHTS_BYTE_SIZE))
    {
        return -1;
    }

    weight_reader = reader;
    model_weights_clear_error();

    if (load_array(MODEL_OFFSET_IQN_TAU, iqn_tau_storage, MODEL_NUM_TAUS) != 0) return -2;
    if (load_array(MODEL_OFFSET_IQN_COS_BASIS, iqn_cos_basis_storage, MODEL_N_COS) != 0) return -3;
    if (load_array(MODEL_OFFSET_IQN_HEAD_BIAS, iqn_head_bias_storage, MODEL_LAYER_SIZE) != 0) return -4;
    if (load_array(MODEL_OFFSET_IQN_COS_EMBEDDING_BIAS, iqn_cos_embedding_bias_storage, MODEL_LAYER_SIZE) != 0) return -5;
    if (load_array(MODEL_OFFSET_IQN_HIDDEN_LAYER_BIAS, iqn_hidden_layer_bias_storage, MODEL_LAYER_SIZE) != 0) return -6;
    if (load_array(MODEL_OFFSET_IQN_HIDDEN_LAYER_2_BIAS, iqn_hidden_layer_2_bias_storage, MODEL_LAYER_SIZE) != 0) return -7;
    if (load_array(MODEL_OFFSET_IQN_OUTPUT_LAYER_BIAS, iqn_output_layer_bias_storage, MODEL_ACTION_SIZE) != 0) return -8;
    if (load_array(MODEL_OFFSET_IQN_TEST_STATE7, iqn_test_state7_storage, MODEL_STATE_SIZE) != 0) return -9;
    if (load_array(MODEL_OFFSET_IQN_EXPECTED_ACTION12, iqn_expected_action12_storage, MODEL_ACTION_SIZE) != 0) return -10;

    return 0;
}
