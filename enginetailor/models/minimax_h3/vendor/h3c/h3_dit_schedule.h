#ifndef H3_DIT_SCHEDULE_H
#define H3_DIT_SCHEDULE_H

#include "h3_gpu.h"
#include "h3_host.h"
#include "h3_weights.h"

#include <stddef.h>
#include <stdint.h>

#define H3_DIT_BLOCKS 50u
#define H3_DIT_HIDDEN 5376u
#define H3_DIT_TIME_DIM 2688u
#define H3_DIT_MODALITIES 3u
#define H3_DIT_ADALN_SLOTS 6u

typedef struct h3_dit_schedule h3_dit_schedule;

typedef void (*h3_dit_schedule_progress)(int completed_blocks,
                                         int total_blocks, void *opaque);

/* Materialize every per-step AdaLN value. This intentionally submits one
 * projection at a time, so a 498 MiB block projection is released before the
 * next is loaded. */
h3_dit_schedule *h3_dit_schedule_precompute(
    const h3_weight_store *weights, h3_gpu *gpu,
    const h3_sigma_schedule *sigmas, int visual_condition,
    int audio_condition,
    h3_dit_schedule_progress progress, void *progress_opaque,
    char *error, size_t error_size);
void h3_dit_schedule_free(h3_dit_schedule *schedule);

/* Offline preparation. Compute the same tables h3_dit_schedule_precompute would
 * build for every (visual_condition, audio_condition) combination of `sigmas`
 * and write one file per combination into the current directory, so a later
 * process loads them instead of reading 24 GiB of AdaLN weights. A table is a
 * pure function of the checkpoint, these sources, the step count and the two
 * condition flags, so the bytes are reproducible. */
int h3_dit_schedule_prepare_tables(const h3_weight_store *weights, h3_gpu *gpu,
                                   const h3_sigma_schedule *sigmas,
                                   char *error, size_t error_size);

/* ---- prepared int8 DiT weights ------------------------------------------
 *
 * `load_core` quantizes the BF16 qkv, out, fc1 and fc2 matrices of all 50
 * blocks with `h3_gpu_quantize_weight_int8` in every process: 35.9 GiB of BF16
 * read only to produce about 19 GiB of int8 plus scales. That output is a pure
 * function of the checkpoint, these sources and the quantizer kernel (the bytes
 * of `h3_shaders.metal`). `--enginetailor-prepare` runs the same quantizer calls
 * offline and writes one file per block; the runtime maps those files instead of
 * reading the BF16 and quantizing it, which is byte-identical by construction. */
#define H3_PREP_INT8_MATRICES 4u
#define H3_PREP_INT8_ALIGN 16384u
#define H3_PREP_INT8_FINGERPRINT 32u

typedef struct {
    h3_gpu_tensor *qkv_int8;
    h3_gpu_tensor *qkv_scales;
    h3_gpu_tensor *out_int8;
    h3_gpu_tensor *out_scales;
    h3_gpu_tensor *fc1_int8;
    h3_gpu_tensor *fc1_scales;
    h3_gpu_tensor *fc2_int8;
    h3_gpu_tensor *fc2_scales;
} h3_dit_int8_weights;

/* Quantize every block's four matrices and write h3_prep_int8_v1_b<NN> into the
 * current directory. Called by --enginetailor-prepare alongside the AdaLN
 * tables, so one prepare run produces every artifact. */
int h3_dit_prepare_int8(const h3_weight_store *weights, h3_gpu *gpu,
                        const char *shader_source_path,
                        char *error, size_t error_size);

/* Compute the model fingerprint (the same one the AdaLN tables use) and the
 * sha256 of the quantizer shader source. Cheap; call once per process. */
int h3_dit_int8_probe(const h3_weight_store *weights,
                      const char *shader_source_path,
                      unsigned char fingerprint[32], unsigned char shaders[32],
                      char *error, size_t error_size);

/* Map one block's prepared int8 weights. Returns 0, touching nothing, when the
 * file is absent or any header field (fingerprint included) does not match, so
 * the caller can fall back to the in-process quantizer. */
int h3_dit_load_int8(h3_gpu *gpu, unsigned block,
                     const unsigned char fingerprint[32],
                     const unsigned char shaders[32],
                     h3_dit_int8_weights *out);
void h3_dit_int8_weights_free(h3_dit_int8_weights *weights);

int h3_dit_schedule_steps(const h3_dit_schedule *schedule);
uint32_t h3_dit_schedule_time_rows(const h3_dit_schedule *schedule);
uint32_t h3_dit_schedule_video_row(const h3_dit_schedule *schedule, int step);
uint32_t h3_dit_schedule_audio_row(const h3_dit_schedule *schedule, int step);
uint32_t h3_dit_schedule_visual_condition_row(
    const h3_dit_schedule *schedule, int step);
uint32_t h3_dit_schedule_audio_condition_row(
    const h3_dit_schedule *schedule, int step);
const h3_gpu_tensor *h3_dit_schedule_block(const h3_dit_schedule *schedule,
                                           unsigned block);
double h3_dit_schedule_gate_score(const h3_dit_schedule *schedule,
                                  unsigned block);
void h3_dit_schedule_prune(h3_dit_schedule *schedule,
                           const uint8_t *active_blocks, size_t count);
const h3_gpu_tensor *h3_dit_schedule_final(const h3_dit_schedule *schedule);

/* Build the row map consumed by the fused AdaLN/gate kernels. text_tags may be
 * NULL (all tag 1), or one tag per text row. Qwen vision presentation spans use
 * tag 0. Segment kinds select target/condition timesteps and modality tags. */
int h3_dit_schedule_row_map(const h3_dit_schedule *schedule, int step,
                            const h3_layout *layout,
                            const uint8_t *text_tags, size_t text_tag_count,
                            uint32_t *rows, size_t row_count);

#endif
