/*
 * GAP8 weight bindings for the direct-pointer IQN wrapper.
 *
 * The PC prototype stores all arrays in C rodata. On GAP8 that overflows L2,
 * so the firmware keeps model_weights.bin in HyperFlash ReadFS and streams
 * large weight rows through small L2 buffers during model_run().
 */

#ifndef IQN_MODEL_WEIGHTS_H
#define IQN_MODEL_WEIGHTS_H

#ifdef __cplusplus
extern "C" {
#endif

#define MODEL_STATE_SIZE 7
#define MODEL_ACTION_SIZE 12
#define MODEL_LAYER_SIZE 512
#define MODEL_NUM_TAUS 32
#define MODEL_N_COS 64

#define MODEL_WEIGHTS_BIN_NAME "model_weights.bin"
#define MODEL_WEIGHT_BYTES_PER_FLOAT 4
#define MODEL_WEIGHTS_FLOAT_COUNT \
    (MODEL_NUM_TAUS + \
     MODEL_N_COS + \
     (MODEL_LAYER_SIZE * MODEL_STATE_SIZE) + \
     MODEL_LAYER_SIZE + \
     (MODEL_LAYER_SIZE * MODEL_N_COS) + \
     MODEL_LAYER_SIZE + \
     (MODEL_LAYER_SIZE * MODEL_LAYER_SIZE) + \
     MODEL_LAYER_SIZE + \
     (MODEL_LAYER_SIZE * MODEL_LAYER_SIZE) + \
     MODEL_LAYER_SIZE + \
     (MODEL_ACTION_SIZE * MODEL_LAYER_SIZE) + \
     MODEL_ACTION_SIZE + \
     MODEL_STATE_SIZE + \
     MODEL_ACTION_SIZE)
#define MODEL_WEIGHTS_BYTE_SIZE (MODEL_WEIGHTS_FLOAT_COUNT * MODEL_WEIGHT_BYTES_PER_FLOAT)

#define MODEL_OFFSET_IQN_TAU 0
#define MODEL_OFFSET_IQN_COS_BASIS (MODEL_OFFSET_IQN_TAU + MODEL_NUM_TAUS)
#define MODEL_OFFSET_IQN_HEAD_WEIGHT (MODEL_OFFSET_IQN_COS_BASIS + MODEL_N_COS)
#define MODEL_OFFSET_IQN_HEAD_BIAS (MODEL_OFFSET_IQN_HEAD_WEIGHT + (MODEL_LAYER_SIZE * MODEL_STATE_SIZE))
#define MODEL_OFFSET_IQN_COS_EMBEDDING_WEIGHT (MODEL_OFFSET_IQN_HEAD_BIAS + MODEL_LAYER_SIZE)
#define MODEL_OFFSET_IQN_COS_EMBEDDING_BIAS (MODEL_OFFSET_IQN_COS_EMBEDDING_WEIGHT + (MODEL_LAYER_SIZE * MODEL_N_COS))
#define MODEL_OFFSET_IQN_HIDDEN_LAYER_WEIGHT (MODEL_OFFSET_IQN_COS_EMBEDDING_BIAS + MODEL_LAYER_SIZE)
#define MODEL_OFFSET_IQN_HIDDEN_LAYER_BIAS (MODEL_OFFSET_IQN_HIDDEN_LAYER_WEIGHT + (MODEL_LAYER_SIZE * MODEL_LAYER_SIZE))
#define MODEL_OFFSET_IQN_HIDDEN_LAYER_2_WEIGHT (MODEL_OFFSET_IQN_HIDDEN_LAYER_BIAS + MODEL_LAYER_SIZE)
#define MODEL_OFFSET_IQN_HIDDEN_LAYER_2_BIAS (MODEL_OFFSET_IQN_HIDDEN_LAYER_2_WEIGHT + (MODEL_LAYER_SIZE * MODEL_LAYER_SIZE))
#define MODEL_OFFSET_IQN_OUTPUT_LAYER_WEIGHT (MODEL_OFFSET_IQN_HIDDEN_LAYER_2_BIAS + MODEL_LAYER_SIZE)
#define MODEL_OFFSET_IQN_OUTPUT_LAYER_BIAS (MODEL_OFFSET_IQN_OUTPUT_LAYER_WEIGHT + (MODEL_ACTION_SIZE * MODEL_LAYER_SIZE))
#define MODEL_OFFSET_IQN_TEST_STATE7 (MODEL_OFFSET_IQN_OUTPUT_LAYER_BIAS + MODEL_ACTION_SIZE)
#define MODEL_OFFSET_IQN_EXPECTED_ACTION12 (MODEL_OFFSET_IQN_TEST_STATE7 + MODEL_STATE_SIZE)

extern const float *iqn_tau;
extern const float *iqn_cos_basis;
extern const float *iqn_head_weight;
extern const float *iqn_head_bias;
extern const float *iqn_cos_embedding_weight;
extern const float *iqn_cos_embedding_bias;
extern const float *iqn_hidden_layer_weight;
extern const float *iqn_hidden_layer_bias;
extern const float *iqn_hidden_layer_2_weight;
extern const float *iqn_hidden_layer_2_bias;
extern const float *iqn_output_layer_weight;
extern const float *iqn_output_layer_bias;
extern const float *iqn_test_state7;
extern const float *iqn_expected_action12;

typedef int (*model_weights_read_fn)(unsigned int byte_offset, void *dst, unsigned int byte_size);

int model_weights_init(model_weights_read_fn reader, unsigned int byte_size);
int model_weights_read(unsigned int float_offset, float *dst, unsigned int float_count);
void model_weights_clear_error(void);
int model_weights_last_error(void);

#ifdef __cplusplus
}
#endif

#endif
