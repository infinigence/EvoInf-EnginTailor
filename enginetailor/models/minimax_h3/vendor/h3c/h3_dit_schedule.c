#include "h3_dit_schedule.h"

#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum {
    TIME_INPUT = 256,
    TIME_HIDDEN = 5376,
    BLOCK_OUTPUT = H3_DIT_MODALITIES * H3_DIT_ADALN_SLOTS * H3_DIT_HIDDEN,
    FINAL_OUTPUT = 2 * H3_DIT_HIDDEN
};

/* Offline AdaLN table preparation. The AdaLN projections are 24.22 of the
 * 61.73 GiB of DiT weights, and every process reads all of them only to build a
 * table of a few hundred MiB that is a pure function of the checkpoint, these
 * sources, the step count and the two condition flags. `h3
 * --enginetailor-prepare` writes that table once; the runtime loads it when a
 * matching file is present in its working directory. */
#define H3_PREP_MAGIC "H3ADALN1"
#define H3_PREP_VERSION 1u
#define H3_PREP_FINGERPRINT 32u
#define H3_PREP_COMBINATIONS 4u
#define H3_PREP_NAME_MAX 64

typedef struct {
    char magic[8];
    uint32_t version;
    uint32_t steps;
    uint32_t visual_condition;
    uint32_t audio_condition;
    uint32_t time_rows;
    uint32_t block_output;
    uint32_t final_output;
    uint32_t blocks;
    uint8_t fingerprint[H3_PREP_FINGERPRINT];
    uint32_t header_bytes;
    uint32_t reserved;
} h3_prep_header;

struct h3_dit_schedule {
    h3_gpu *gpu;
    int steps;
    uint32_t time_rows;
    uint32_t *video_rows;
    uint32_t *audio_rows;
    uint32_t *visual_condition_rows;
    uint32_t *audio_condition_rows;
    h3_gpu_tensor *blocks[H3_DIT_BLOCKS];
    h3_gpu_tensor *final;
};

typedef struct {
    int visual_condition;
    int audio_condition;
    uint32_t time_rows;
    h3_dit_schedule rows;
    h3_gpu_tensor *time;
    h3_gpu_tensor *blocks;
    h3_gpu_tensor *final;
    int descriptor;
    char final_path[H3_PREP_NAME_MAX];
    char temp_path[H3_PREP_NAME_MAX];
    uint64_t block_offset;
    uint64_t block_bytes;
    uint64_t final_offset;
    uint64_t final_bytes;
} h3_prep_arm;

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static int gpu_op(h3_gpu *gpu, int ok, char *error, size_t error_size,
                  const char *operation) {
    if (ok) return 1;
    fail(error, error_size, "%s: %s", operation, h3_gpu_error(gpu));
    return 0;
}

static h3_gpu_tensor *weight_f32_1d(const h3_weight_store *store, h3_gpu *gpu,
                                    const char *name, uint64_t width,
                                    char *error, size_t error_size) {
    uint64_t shape[] = {width};
    return h3_weight_load_f32(store, gpu, name, 1, shape, error, error_size);
}

static h3_gpu_tensor *weight_f32_2d(const h3_weight_store *store, h3_gpu *gpu,
                                    const char *name, uint64_t rows,
                                    uint64_t columns, char *error,
                                    size_t error_size) {
    uint64_t shape[] = {rows, columns};
    return h3_weight_load_f32(store, gpu, name, 2, shape, error, error_size);
}

static h3_gpu_tensor *weight_bf16_1d(const h3_weight_store *store, h3_gpu *gpu,
                                     const char *name, uint64_t width,
                                     char *error, size_t error_size) {
    uint64_t shape[] = {width};
    return h3_weight_load_bf16(store, gpu, name, 1, shape, error, error_size);
}

static h3_gpu_tensor *weight_bf16_2d(const h3_weight_store *store, h3_gpu *gpu,
                                     const char *name, uint64_t rows,
                                     uint64_t columns, char *error,
                                     size_t error_size) {
    uint64_t shape[] = {rows, columns};
    return h3_weight_load_bf16(store, gpu, name, 2, shape, error, error_size);
}

static void free_tensor(h3_gpu_tensor **tensor) {
    h3_gpu_tensor_free(*tensor);
    *tensor = NULL;
}

static int prepare_rows(h3_dit_schedule *schedule,
                        const h3_sigma_schedule *sigmas,
                        int visual_condition, int audio_condition,
                        float **features_out, char *error,
                        size_t error_size) {
    schedule->steps = sigmas->steps;
    schedule->video_rows = calloc((size_t)sigmas->steps,
                                  sizeof(*schedule->video_rows));
    schedule->audio_rows = calloc((size_t)sigmas->steps,
                                  sizeof(*schedule->audio_rows));
    if (visual_condition)
        schedule->visual_condition_rows = calloc(
            (size_t)sigmas->steps, sizeof(*schedule->visual_condition_rows));
    if (audio_condition)
        schedule->audio_condition_rows = calloc(
            (size_t)sigmas->steps, sizeof(*schedule->audio_condition_rows));
    if (!schedule->video_rows || !schedule->audio_rows ||
        (visual_condition && !schedule->visual_condition_rows) ||
        (audio_condition && !schedule->audio_condition_rows)) {
        fail(error, error_size, "out of memory allocating timestep row maps");
        return 0;
    }
    uint32_t count = 0;
    for (int step = 0; step < sigmas->steps; step++) {
        float video = 1.0f - sigmas->video[step];
        float audio = 1.0f - sigmas->audio[step];
        if (video == audio) {
            schedule->video_rows[step] = count;
            schedule->audio_rows[step] = count++;
        } else if (video < audio) {
            schedule->video_rows[step] = count++;
            schedule->audio_rows[step] = count++;
        } else {
            schedule->audio_rows[step] = count++;
            schedule->video_rows[step] = count++;
        }
    }
    uint32_t visual_condition_row = UINT32_MAX;
    uint32_t audio_condition_row = UINT32_MAX;
    if (visual_condition) visual_condition_row = count++;
    if (audio_condition) audio_condition_row = count++;
    for (int step = 0; step < sigmas->steps; step++) {
        float video = 1.0f - sigmas->video[step];
        float audio = 1.0f - sigmas->audio[step];
        if (visual_condition)
            schedule->visual_condition_rows[step] = video >= 0.999f ?
                schedule->video_rows[step] : visual_condition_row;
        if (audio_condition)
            schedule->audio_condition_rows[step] = audio >= 1.0f ?
                schedule->audio_rows[step] : audio_condition_row;
    }
    schedule->time_rows = count;
    if (!count || count > UINT32_MAX / TIME_INPUT) {
        fail(error, error_size, "invalid number of timestep rows");
        return 0;
    }
    float *times = calloc(count, sizeof(*times));
    float *features = malloc((size_t)count * TIME_INPUT * sizeof(*features));
    if (!times || !features) {
        free(times);
        free(features);
        fail(error, error_size, "out of memory allocating timestep features");
        return 0;
    }
    for (int step = 0; step < sigmas->steps; step++) {
        times[schedule->video_rows[step]] = 1.0f - sigmas->video[step];
        times[schedule->audio_rows[step]] = 1.0f - sigmas->audio[step];
    }
    if (visual_condition) times[visual_condition_row] = 0.999f;
    if (audio_condition) times[audio_condition_row] = 1.0f;
    for (uint32_t row = 0; row < count; row++) {
        for (uint32_t index = 0; index < TIME_INPUT / 2; index++) {
            float frequency = expf(-logf(10000.0f) *
                                   (float)index / (float)(TIME_INPUT / 2));
            float angle = times[row] * frequency;
            features[(size_t)row * TIME_INPUT + index] = cosf(angle);
            features[(size_t)row * TIME_INPUT + TIME_INPUT / 2 + index] =
                sinf(angle);
        }
    }
    free(times);
    *features_out = features;
    return 1;
}

static h3_gpu_tensor *time_embeddings(const h3_weight_store *weights,
                                      h3_gpu *gpu, uint32_t rows,
                                      const float *features, char *error,
                                      size_t error_size) {
    h3_gpu_tensor *input = h3_gpu_tensor_from_f32(
        gpu, features, (size_t)rows * TIME_INPUT);
    h3_gpu_tensor *in_w = weight_f32_2d(weights, gpu,
        "time_embedder.proj_in.weight", TIME_HIDDEN, TIME_INPUT,
        error, error_size);
    h3_gpu_tensor *in_b = weight_f32_1d(weights, gpu,
        "time_embedder.proj_in.bias", TIME_HIDDEN, error, error_size);
    h3_gpu_tensor *out_w = weight_f32_2d(weights, gpu,
        "time_embedder.proj_out.weight", H3_DIT_TIME_DIM, TIME_HIDDEN,
        error, error_size);
    h3_gpu_tensor *out_b = weight_f32_1d(weights, gpu,
        "time_embedder.proj_out.bias", H3_DIT_TIME_DIM, error, error_size);
    h3_gpu_tensor *hidden = h3_gpu_tensor_new_f32(
        gpu, (size_t)rows * TIME_HIDDEN);
    h3_gpu_tensor *activated = h3_gpu_tensor_new_f32(
        gpu, (size_t)rows * TIME_HIDDEN);
    h3_gpu_tensor *output = h3_gpu_tensor_new_f32(
        gpu, (size_t)rows * H3_DIT_TIME_DIM);
    h3_gpu_tensor *bf16 = h3_gpu_tensor_new_bf16(
        gpu, (size_t)rows * H3_DIT_TIME_DIM);
    h3_gpu_tensor *silu = h3_gpu_tensor_new_bf16(
        gpu, (size_t)rows * H3_DIT_TIME_DIM);
    h3_gpu_tensor *result = NULL;
    h3_gpu_tensor *all[] = {input, in_w, in_b, out_w, out_b, hidden,
                            activated, output, bf16, silu};
    for (size_t index = 0; index < sizeof(all) / sizeof(*all); index++) {
        if (!all[index]) {
            if (!error || !*error)
                fail(error, error_size, "cannot allocate timestep tensors: %s",
                     h3_gpu_error(gpu));
            goto cleanup;
        }
    }
    if (!gpu_op(gpu, h3_gpu_begin(gpu), error, error_size,
                "begin timestep embedding") ||
        !gpu_op(gpu, h3_gpu_linear_f32(gpu, hidden, input, in_w, in_b, rows,
                                       TIME_INPUT, TIME_HIDDEN),
                error, error_size, "timestep input projection") ||
        !gpu_op(gpu, h3_gpu_silu_f32(gpu, activated, hidden,
                                     rows * TIME_HIDDEN),
                error, error_size, "timestep SiLU") ||
        !gpu_op(gpu, h3_gpu_linear_f32(gpu, output, activated, out_w, out_b,
                                       rows, TIME_HIDDEN, H3_DIT_TIME_DIM),
                error, error_size, "timestep output projection") ||
        !gpu_op(gpu, h3_gpu_cast_f32_to_bf16(
                        gpu, bf16, output, rows * H3_DIT_TIME_DIM),
                error, error_size, "timestep BF16 cast") ||
        !gpu_op(gpu, h3_gpu_silu_bf16(gpu, silu, bf16,
                                      rows * H3_DIT_TIME_DIM),
                error, error_size, "timestep AdaLN SiLU") ||
        !gpu_op(gpu, h3_gpu_submit(gpu), error, error_size,
                "submit timestep embedding")) {
        goto cleanup;
    }
    result = silu;
    silu = NULL;
cleanup:
    free_tensor(&input);
    free_tensor(&in_w);
    free_tensor(&in_b);
    free_tensor(&out_w);
    free_tensor(&out_b);
    free_tensor(&hidden);
    free_tensor(&activated);
    free_tensor(&output);
    free_tensor(&bf16);
    free_tensor(&silu);
    return result;
}

static void free_row_maps(h3_dit_schedule *schedule) {
    free(schedule->video_rows);
    schedule->video_rows = NULL;
    free(schedule->audio_rows);
    schedule->audio_rows = NULL;
    free(schedule->visual_condition_rows);
    schedule->visual_condition_rows = NULL;
    free(schedule->audio_condition_rows);
    schedule->audio_condition_rows = NULL;
}

/* ---- prepared-table fingerprint ------------------------------------------
 *
 * The tables are a function of the checkpoint, so a prepared file has to name
 * the checkpoint it came from. The digest covers the transformer's config.json,
 * every shard's JSON header, the timestep-embedder output bias and block 0's
 * AdaLN bias: cheap, because no full weight is read, and enough to bind the
 * tables to a pinned revision. */
static int prep_hash_region(CC_SHA256_CTX *context, const char *path,
                            uint64_t offset, uint64_t bytes, char *error,
                            size_t error_size) {
    if (!bytes) return 1;
    int descriptor = open(path, O_RDONLY | O_CLOEXEC);
    if (descriptor < 0) {
        fail(error, error_size, "%s: %s", path, strerror(errno));
        return 0;
    }
    unsigned char buffer[1u << 16];
    uint64_t done = 0;
    while (done < bytes) {
        size_t request = bytes - done < (uint64_t)sizeof(buffer) ?
            (size_t)(bytes - done) : sizeof(buffer);
        ssize_t count = pread(descriptor, buffer, request,
                              (off_t)(offset + done));
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) {
            fail(error, error_size, "%s: unexpected end of file", path);
            close(descriptor);
            return 0;
        }
        CC_SHA256_Update(context, buffer, (CC_LONG)count);
        done += (uint64_t)count;
    }
    close(descriptor);
    return 1;
}

static int prep_hash_file(CC_SHA256_CTX *context, const char *path,
                          char *error, size_t error_size) {
    struct stat status;
    if (stat(path, &status) != 0 || !S_ISREG(status.st_mode)) {
        fail(error, error_size, "%s: not a regular file", path);
        return 0;
    }
    return prep_hash_region(context, path, 0, (uint64_t)status.st_size, error,
                            error_size);
}

static int prep_hash_tensor(CC_SHA256_CTX *context,
                            const h3_weight_store *weights, const char *name,
                            char *error, size_t error_size) {
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = h3_weight_find(weights, name, &header);
    if (!tensor || !header) {
        fail(error, error_size, "fingerprint source is absent: %s", name);
        return 0;
    }
    uint64_t bytes = tensor->data_end - tensor->data_begin;
    if (bytes > SIZE_MAX) {
        fail(error, error_size, "%s is too large to hash", name);
        return 0;
    }
    unsigned char *values = malloc((size_t)bytes);
    if (!values) {
        fail(error, error_size, "out of memory hashing %s", name);
        return 0;
    }
    int ok = h3_st_read_data(header, tensor, values, (size_t)bytes, error,
                             error_size);
    if (ok) {
        uint64_t done = 0;
        while (done < bytes) {
            size_t chunk = bytes - done < (uint64_t)UINT32_MAX ?
                (size_t)(bytes - done) : (size_t)UINT32_MAX;
            CC_SHA256_Update(context, values + done, (CC_LONG)chunk);
            done += (uint64_t)chunk;
        }
    }
    free(values);
    return ok;
}

static int prep_fingerprint(const h3_weight_store *weights,
                            unsigned char out[H3_PREP_FINGERPRINT],
                            char *error, size_t error_size) {
    const char *directory = h3_weight_store_directory(weights);
    if (!directory) {
        fail(error, error_size, "the weight store has no directory");
        return 0;
    }
    CC_SHA256_CTX context;
    CC_SHA256_Init(&context);
    char path[4096];
    int written = snprintf(path, sizeof(path), "%s/config.json", directory);
    if (written <= 0 || (size_t)written >= sizeof(path)) {
        fail(error, error_size, "the weight directory path is too long");
        return 0;
    }
    if (!prep_hash_file(&context, path, error, error_size)) return 0;
    for (size_t index = 0; index < h3_weight_store_shards(weights); index++) {
        const h3_st_header *header = h3_weight_store_header(weights, index);
        if (!header || !header->path) {
            fail(error, error_size, "a weight shard has no path");
            return 0;
        }
        if (!prep_hash_region(&context, header->path, 0,
                              8 + header->header_size, error, error_size))
            return 0;
    }
    if (!prep_hash_tensor(&context, weights, "time_embedder.proj_out.bias",
                          error, error_size) ||
        !prep_hash_tensor(&context, weights, "blocks.0.adaln_proj.linear.bias",
                          error, error_size))
        return 0;
    CC_SHA256_Final(out, &context);
    return 1;
}

static int prep_name(char *out, size_t size, int steps, int visual_condition,
                     int audio_condition, const char *suffix) {
    int written = snprintf(out, size, "h3_prep_adaln_s%d_v%da%d%s", steps,
                           visual_condition ? 1 : 0,
                           audio_condition ? 1 : 0, suffix ? suffix : "");
    return written > 0 && (size_t)written < size;
}

/* Fill a schedule from a prepared file when one is present and every header
 * field, including the checkpoint fingerprint, matches. Returns 0 without
 * touching the schedule when it is not usable. */
static int load_prepared(const h3_weight_store *weights, h3_gpu *gpu,
                         h3_dit_schedule *schedule, int visual_condition,
                         int audio_condition) {
    char name[H3_PREP_NAME_MAX];
    if (!prep_name(name, sizeof(name), schedule->steps, visual_condition,
                   audio_condition, ""))
        return 0;
    struct stat status;
    if (stat(name, &status) != 0 || !S_ISREG(status.st_mode) ||
        status.st_size < (off_t)sizeof(h3_prep_header))
        return 0;
    int descriptor = open(name, O_RDONLY | O_CLOEXEC);
    if (descriptor < 0) return 0;
    h3_prep_header header;
    memset(&header, 0, sizeof(header));
    ssize_t got = pread(descriptor, &header, sizeof(header), 0);
    int loaded = 0;
    char detail[256];
    unsigned char fingerprint[H3_PREP_FINGERPRINT];
    uint64_t block_bytes = (uint64_t)schedule->time_rows * BLOCK_OUTPUT *
                           sizeof(uint16_t);
    uint64_t final_bytes = (uint64_t)schedule->time_rows * FINAL_OUTPUT *
                           sizeof(uint16_t);
    if (got != (ssize_t)sizeof(header) ||
        memcmp(header.magic, H3_PREP_MAGIC, sizeof(header.magic)) != 0 ||
        header.version != H3_PREP_VERSION ||
        header.header_bytes != sizeof(h3_prep_header) ||
        header.steps != (uint32_t)schedule->steps ||
        header.visual_condition != (uint32_t)(visual_condition ? 1 : 0) ||
        header.audio_condition != (uint32_t)(audio_condition ? 1 : 0) ||
        header.time_rows != schedule->time_rows ||
        header.block_output != (uint32_t)BLOCK_OUTPUT ||
        header.final_output != (uint32_t)FINAL_OUTPUT ||
        header.blocks != H3_DIT_BLOCKS)
        goto done;
    if (!prep_fingerprint(weights, fingerprint, detail, sizeof(detail)) ||
        memcmp(fingerprint, header.fingerprint, sizeof(fingerprint)) != 0)
        goto done;
    if ((uint64_t)status.st_size != (uint64_t)sizeof(h3_prep_header) +
            (uint64_t)H3_DIT_BLOCKS * block_bytes + final_bytes)
        goto done;
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++) {
        size_t elements = (size_t)schedule->time_rows * BLOCK_OUTPUT;
        schedule->blocks[block] = h3_gpu_tensor_new_bf16(gpu, elements);
        if (!schedule->blocks[block]) goto done;
        if (!h3_gpu_tensor_read_file_bf16(
                schedule->blocks[block], name,
                (uint64_t)sizeof(h3_prep_header) + (uint64_t)block * block_bytes,
                elements, detail, sizeof(detail)))
            goto done;
    }
    schedule->final = h3_gpu_tensor_new_bf16(
        gpu, (size_t)schedule->time_rows * FINAL_OUTPUT);
    if (!schedule->final) goto done;
    if (!h3_gpu_tensor_read_file_bf16(
            schedule->final, name,
            (uint64_t)sizeof(h3_prep_header) +
                (uint64_t)H3_DIT_BLOCKS * block_bytes,
            (size_t)schedule->time_rows * FINAL_OUTPUT, detail, sizeof(detail)))
        goto done;
    loaded = 1;
done:
    if (!loaded) {
        for (unsigned block = 0; block < H3_DIT_BLOCKS; block++)
            free_tensor(&schedule->blocks[block]);
        free_tensor(&schedule->final);
    }
    close(descriptor);
    return loaded;
}

int h3_dit_schedule_prepare_tables(const h3_weight_store *weights, h3_gpu *gpu,
                                   const h3_sigma_schedule *sigmas,
                                   char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!weights || !gpu || !sigmas || sigmas->steps < 1 ||
        sigmas->steps > H3_MAX_STEPS) {
        fail(error, error_size, "invalid AdaLN preparation arguments");
        return 0;
    }
    h3_prep_arm arm[H3_PREP_COMBINATIONS];
    unsigned char fingerprint[H3_PREP_FINGERPRINT];
    h3_gpu_tensor *weight = NULL;
    h3_gpu_tensor *bias = NULL;
    uint16_t *host = NULL;
    size_t host_elements = 0;
    int ok = 0;
    memset(arm, 0, sizeof(arm));
    for (size_t c = 0; c < H3_PREP_COMBINATIONS; c++) arm[c].descriptor = -1;
    if (!prep_fingerprint(weights, fingerprint, error, error_size)) return 0;
    /* The four condition combinations share every weight. Build each one with
     * the runtime's own time_rows, so the projection picks the same kernel. */
    for (size_t c = 0; c < H3_PREP_COMBINATIONS; c++) {
        arm[c].visual_condition = (int)(c >> 1);
        arm[c].audio_condition = (int)(c & 1u);
        float *features = NULL;
        if (!prepare_rows(&arm[c].rows, sigmas, arm[c].visual_condition,
                          arm[c].audio_condition, &features, error,
                          error_size))
            goto cleanup;
        arm[c].time_rows = arm[c].rows.time_rows;
        arm[c].time = time_embeddings(weights, gpu, arm[c].time_rows, features,
                                      error, error_size);
        free(features);
        if (!arm[c].time) goto cleanup;
        arm[c].block_bytes = (uint64_t)arm[c].time_rows * BLOCK_OUTPUT *
                             sizeof(uint16_t);
        arm[c].final_bytes = (uint64_t)arm[c].time_rows * FINAL_OUTPUT *
                             sizeof(uint16_t);
        if (!prep_name(arm[c].final_path, sizeof(arm[c].final_path),
                       sigmas->steps, arm[c].visual_condition,
                       arm[c].audio_condition, "") ||
            !prep_name(arm[c].temp_path, sizeof(arm[c].temp_path),
                       sigmas->steps, arm[c].visual_condition,
                       arm[c].audio_condition, "_part")) {
            fail(error, error_size, "cannot name the prepared table files");
            goto cleanup;
        }
        arm[c].block_offset = (uint64_t)sizeof(h3_prep_header);
        arm[c].final_offset = arm[c].block_offset +
                              (uint64_t)H3_DIT_BLOCKS * arm[c].block_bytes;
        h3_prep_header header;
        memset(&header, 0, sizeof(header));
        memcpy(header.magic, H3_PREP_MAGIC, sizeof(header.magic));
        header.version = H3_PREP_VERSION;
        header.steps = (uint32_t)sigmas->steps;
        header.visual_condition = (uint32_t)arm[c].visual_condition;
        header.audio_condition = (uint32_t)arm[c].audio_condition;
        header.time_rows = arm[c].time_rows;
        header.block_output = (uint32_t)BLOCK_OUTPUT;
        header.final_output = (uint32_t)FINAL_OUTPUT;
        header.blocks = H3_DIT_BLOCKS;
        memcpy(header.fingerprint, fingerprint, sizeof(header.fingerprint));
        header.header_bytes = (uint32_t)sizeof(h3_prep_header);
        arm[c].descriptor = open(arm[c].temp_path,
                                 O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (arm[c].descriptor < 0) {
            fail(error, error_size, "%s: %s", arm[c].temp_path,
                 strerror(errno));
            goto cleanup;
        }
        if (pwrite(arm[c].descriptor, &header, sizeof(header), 0) !=
                (ssize_t)sizeof(header) ||
            ftruncate(arm[c].descriptor,
                      (off_t)(arm[c].final_offset + arm[c].final_bytes)) != 0) {
            fail(error, error_size, "%s: %s", arm[c].temp_path,
                 strerror(errno));
            goto cleanup;
        }
        arm[c].blocks = h3_gpu_tensor_new_bf16(
            gpu, (size_t)arm[c].time_rows * BLOCK_OUTPUT);
        arm[c].final = h3_gpu_tensor_new_bf16(
            gpu, (size_t)arm[c].time_rows * FINAL_OUTPUT);
        if (!arm[c].blocks || !arm[c].final) {
            fail(error, error_size, "cannot allocate the prepared tables");
            goto cleanup;
        }
        size_t elements = (size_t)arm[c].time_rows * BLOCK_OUTPUT;
        if (elements > host_elements) {
            uint16_t *grown = realloc(host, elements * sizeof(uint16_t));
            if (!grown) {
                fail(error, error_size, "out of memory staging the tables");
                goto cleanup;
            }
            host = grown;
            host_elements = elements;
        }
    }
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++) {
        char weight_name[128], bias_name[128], operation[128];
        snprintf(weight_name, sizeof(weight_name),
                 "blocks.%u.adaln_proj.linear.weight", block);
        snprintf(bias_name, sizeof(bias_name),
                 "blocks.%u.adaln_proj.linear.bias", block);
        weight = weight_bf16_2d(weights, gpu, weight_name, BLOCK_OUTPUT,
                                H3_DIT_TIME_DIM, error, error_size);
        bias = weight_bf16_1d(weights, gpu, bias_name, BLOCK_OUTPUT, error,
                              error_size);
        if (!weight || !bias) {
            free_tensor(&weight);
            free_tensor(&bias);
            goto cleanup;
        }
        snprintf(operation, sizeof(operation), "prepare AdaLN block %u", block);
        for (size_t c = 0; c < H3_PREP_COMBINATIONS; c++) {
            if (!gpu_op(gpu, h3_gpu_begin(gpu), error, error_size, operation) ||
                !gpu_op(gpu, h3_gpu_linear_bf16(
                    gpu, arm[c].blocks, arm[c].time, weight, bias,
                    arm[c].time_rows, H3_DIT_TIME_DIM, BLOCK_OUTPUT),
                    error, error_size, operation) ||
                !gpu_op(gpu, h3_gpu_submit(gpu), error, error_size, operation)) {
                free_tensor(&weight);
                free_tensor(&bias);
                goto cleanup;
            }
        }
        for (size_t c = 0; c < H3_PREP_COMBINATIONS; c++) {
            size_t elements = (size_t)arm[c].time_rows * BLOCK_OUTPUT;
            uint64_t offset = arm[c].block_offset +
                              (uint64_t)block * arm[c].block_bytes;
            if (!h3_gpu_tensor_read_bf16(arm[c].blocks, host, elements) ||
                pwrite(arm[c].descriptor, host, elements * sizeof(uint16_t),
                       (off_t)offset) != (ssize_t)(elements * sizeof(uint16_t))) {
                fail(error, error_size, "%s: cannot write block %u",
                     arm[c].temp_path, block);
                free_tensor(&weight);
                free_tensor(&bias);
                goto cleanup;
            }
        }
        free_tensor(&weight);
        free_tensor(&bias);
    }
    weight = weight_bf16_2d(weights, gpu, "final_layer.adaln_proj.linear.weight",
                            FINAL_OUTPUT, H3_DIT_TIME_DIM, error, error_size);
    bias = weight_bf16_1d(weights, gpu, "final_layer.adaln_proj.linear.bias",
                          FINAL_OUTPUT, error, error_size);
    if (!weight || !bias) {
        free_tensor(&weight);
        free_tensor(&bias);
        goto cleanup;
    }
    for (size_t c = 0; c < H3_PREP_COMBINATIONS; c++) {
        if (!gpu_op(gpu, h3_gpu_begin(gpu), error, error_size,
                    "prepare final AdaLN") ||
            !gpu_op(gpu, h3_gpu_linear_bf16(
                gpu, arm[c].final, arm[c].time, weight, bias,
                arm[c].time_rows, H3_DIT_TIME_DIM, FINAL_OUTPUT),
                error, error_size, "prepare final AdaLN") ||
            !gpu_op(gpu, h3_gpu_submit(gpu), error, error_size,
                    "prepare final AdaLN")) {
            free_tensor(&weight);
            free_tensor(&bias);
            goto cleanup;
        }
    }
    free_tensor(&weight);
    free_tensor(&bias);
    for (size_t c = 0; c < H3_PREP_COMBINATIONS; c++) {
        size_t elements = (size_t)arm[c].time_rows * FINAL_OUTPUT;
        if (!h3_gpu_tensor_read_bf16(arm[c].final, host, elements) ||
            pwrite(arm[c].descriptor, host, elements * sizeof(uint16_t),
                   (off_t)arm[c].final_offset) !=
                (ssize_t)(elements * sizeof(uint16_t))) {
            fail(error, error_size, "%s: cannot write the final table",
                 arm[c].temp_path);
            goto cleanup;
        }
    }
    for (size_t c = 0; c < H3_PREP_COMBINATIONS; c++) {
        if (close(arm[c].descriptor) != 0) {
            arm[c].descriptor = -1;
            fail(error, error_size, "%s: %s", arm[c].temp_path,
                 strerror(errno));
            goto cleanup;
        }
        arm[c].descriptor = -1;
        if (rename(arm[c].temp_path, arm[c].final_path) != 0) {
            fail(error, error_size, "%s: %s", arm[c].final_path,
                 strerror(errno));
            goto cleanup;
        }
    }
    ok = 1;
cleanup:
    free(host);
    for (size_t c = 0; c < H3_PREP_COMBINATIONS; c++) {
        if (arm[c].descriptor >= 0) {
            close(arm[c].descriptor);
            unlink(arm[c].temp_path);
        }
        h3_gpu_tensor_free(arm[c].time);
        h3_gpu_tensor_free(arm[c].blocks);
        h3_gpu_tensor_free(arm[c].final);
        free_row_maps(&arm[c].rows);
    }
    return ok;
}

/* ---- prepared int8 DiT weights ------------------------------------------
 *
 * `load_core` quantizes qkv, out, fc1 and fc2 of all 50 blocks in every
 * process. The quantizer reads the mapped BF16 bytes and writes int8 plus one
 * f32 scale per row; the result is a pure function of the checkpoint and the
 * quantizer kernel. Prepare runs the same `h3_gpu_quantize_weight_int8` calls
 * offline and writes one file per block. The matrix shapes below mirror the
 * INNER/FFN/HIDDEN constants in h3_dit.c. */
#define H3_PREP_INT8_MAGIC "H3INT8B1"
#define H3_PREP_INT8_VERSION 1u
#define H3_PREP_INT8_NAME_MAX 64
#define H3_PREP_INT8_INNER (56u * 128u)
#define H3_PREP_INT8_FFN 14336u

typedef struct {
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t block;
    uint32_t matrices;
    uint32_t rows[H3_PREP_INT8_MATRICES];
    uint32_t columns[H3_PREP_INT8_MATRICES];
    uint64_t int8_offset[H3_PREP_INT8_MATRICES];
    uint64_t int8_bytes[H3_PREP_INT8_MATRICES];
    uint64_t scales_offset[H3_PREP_INT8_MATRICES];
    uint64_t scales_bytes[H3_PREP_INT8_MATRICES];
    uint8_t fingerprint[H3_PREP_INT8_FINGERPRINT];
    uint8_t shaders[H3_PREP_INT8_FINGERPRINT];
} h3_prep_int8_header;

static const char *const int8_matrix_names[H3_PREP_INT8_MATRICES] = {
    "attn.qkv_proj.weight",
    "attn.out_proj.weight",
    "mlp.fc1.weight",
    "mlp.fc2.weight"
};

static void int8_matrix_shape(unsigned matrix, uint32_t *rows,
                              uint32_t *columns) {
    switch (matrix) {
    case 0: *rows = H3_PREP_INT8_INNER * 3; *columns = H3_DIT_HIDDEN; break;
    case 1: *rows = H3_DIT_HIDDEN; *columns = H3_PREP_INT8_INNER; break;
    case 2: *rows = H3_PREP_INT8_FFN * 2; *columns = H3_DIT_HIDDEN; break;
    default: *rows = H3_DIT_HIDDEN; *columns = H3_PREP_INT8_FFN; break;
    }
}

static int int8_name(char *out, size_t size, unsigned block,
                     const char *suffix) {
    int written = snprintf(out, size, "h3_prep_int8_v1_b%02u%s", block,
                           suffix ? suffix : "");
    return written > 0 && (size_t)written < size;
}

static uint64_t align_int8_payload(uint64_t offset) {
    uint64_t align = H3_PREP_INT8_ALIGN;
    return (offset + align - 1) / align * align;
}

static void int8_header_pack(h3_prep_int8_header *header, unsigned block,
                             const unsigned char fingerprint[32],
                             const unsigned char shaders[32],
                             uint64_t *total_bytes) {
    memset(header, 0, sizeof(*header));
    memcpy(header->magic, H3_PREP_INT8_MAGIC, sizeof(header->magic));
    header->version = H3_PREP_INT8_VERSION;
    header->header_bytes = (uint32_t)sizeof(*header);
    header->block = block;
    header->matrices = H3_PREP_INT8_MATRICES;
    memcpy(header->fingerprint, fingerprint, H3_PREP_INT8_FINGERPRINT);
    memcpy(header->shaders, shaders, H3_PREP_INT8_FINGERPRINT);
    uint64_t cursor = align_int8_payload((uint64_t)sizeof(*header));
    for (unsigned matrix = 0; matrix < H3_PREP_INT8_MATRICES; matrix++) {
        uint32_t rows, columns;
        int8_matrix_shape(matrix, &rows, &columns);
        header->rows[matrix] = rows;
        header->columns[matrix] = columns;
        header->int8_offset[matrix] = cursor;
        header->int8_bytes[matrix] = (uint64_t)rows * columns;
        cursor = align_int8_payload(cursor + header->int8_bytes[matrix]);
    }
    for (unsigned matrix = 0; matrix < H3_PREP_INT8_MATRICES; matrix++) {
        header->scales_offset[matrix] = cursor;
        header->scales_bytes[matrix] =
            (uint64_t)header->rows[matrix] * sizeof(float);
        cursor = align_int8_payload(cursor + header->scales_bytes[matrix]);
    }
    *total_bytes = cursor;
}

void h3_dit_int8_weights_free(h3_dit_int8_weights *weights) {
    if (!weights) return;
    h3_gpu_tensor_free(weights->qkv_int8);
    h3_gpu_tensor_free(weights->qkv_scales);
    h3_gpu_tensor_free(weights->out_int8);
    h3_gpu_tensor_free(weights->out_scales);
    h3_gpu_tensor_free(weights->fc1_int8);
    h3_gpu_tensor_free(weights->fc1_scales);
    h3_gpu_tensor_free(weights->fc2_int8);
    h3_gpu_tensor_free(weights->fc2_scales);
    memset(weights, 0, sizeof(*weights));
}

int h3_dit_int8_probe(const h3_weight_store *weights,
                      const char *shader_source_path,
                      unsigned char fingerprint[32], unsigned char shaders[32],
                      char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!weights || !shader_source_path) {
        fail(error, error_size, "invalid int8 fingerprint arguments");
        return 0;
    }
    if (!prep_fingerprint(weights, fingerprint, error, error_size)) return 0;
    CC_SHA256_CTX context;
    CC_SHA256_Init(&context);
    if (!prep_hash_file(&context, shader_source_path, error, error_size))
        return 0;
    CC_SHA256_Final(shaders, &context);
    return 1;
}

int h3_dit_prepare_int8(const h3_weight_store *weights, h3_gpu *gpu,
                        const char *shader_source_path,
                        char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!weights || !gpu || !shader_source_path) {
        fail(error, error_size, "invalid int8 preparation arguments");
        return 0;
    }
    unsigned char fingerprint[H3_PREP_INT8_FINGERPRINT];
    unsigned char shaders[H3_PREP_INT8_FINGERPRINT];
    if (!h3_dit_int8_probe(weights, shader_source_path, fingerprint, shaders,
                           error, error_size))
        return 0;
    int8_t *host_i8 = NULL;
    size_t host_i8_capacity = 0;
    float *host_f32 = NULL;
    size_t host_f32_capacity = 0;
    int ok = 0;
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++) {
        h3_prep_int8_header header;
        uint64_t total_bytes = 0;
        int8_header_pack(&header, block, fingerprint, shaders, &total_bytes);
        char final_path[H3_PREP_INT8_NAME_MAX], temp_path[H3_PREP_INT8_NAME_MAX];
        if (!int8_name(final_path, sizeof(final_path), block, "") ||
            !int8_name(temp_path, sizeof(temp_path), block, "_part")) {
            fail(error, error_size, "cannot name the prepared int8 files");
            goto cleanup;
        }
        int descriptor = open(temp_path,
                              O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (descriptor < 0) {
            fail(error, error_size, "%s: %s", temp_path, strerror(errno));
            goto cleanup;
        }
        if (pwrite(descriptor, &header, sizeof(header), 0) !=
                (ssize_t)sizeof(header) ||
            ftruncate(descriptor, (off_t)total_bytes) != 0) {
            fail(error, error_size, "%s: %s", temp_path, strerror(errno));
            close(descriptor);
            unlink(temp_path);
            goto cleanup;
        }
        char prefix[64];
        snprintf(prefix, sizeof(prefix), "blocks.%u.", block);
        h3_gpu_tensor *source[H3_PREP_INT8_MATRICES] = {0};
        h3_gpu_tensor *int8[H3_PREP_INT8_MATRICES] = {0};
        h3_gpu_tensor *scales[H3_PREP_INT8_MATRICES] = {0};
        int block_ok = 1;
        char operation[128];
        for (unsigned matrix = 0; matrix < H3_PREP_INT8_MATRICES; matrix++) {
            char name[160];
            snprintf(name, sizeof(name), "%s%s", prefix,
                     int8_matrix_names[matrix]);
            source[matrix] = weight_bf16_2d(weights, gpu, name,
                                            header.rows[matrix],
                                            header.columns[matrix], error,
                                            error_size);
            int8[matrix] = h3_gpu_tensor_new_i8(
                gpu, (size_t)header.rows[matrix] * header.columns[matrix]);
            scales[matrix] = h3_gpu_tensor_new_f32(gpu, header.rows[matrix]);
            if (!source[matrix] || !int8[matrix] || !scales[matrix])
                block_ok = 0;
        }
        snprintf(operation, sizeof(operation), "prepare int8 block %u", block);
        if (block_ok)
            block_ok = gpu_op(gpu, h3_gpu_begin(gpu), error, error_size,
                              operation);
        for (unsigned matrix = 0; block_ok && matrix < H3_PREP_INT8_MATRICES;
             matrix++)
            block_ok = gpu_op(gpu, h3_gpu_quantize_weight_int8(
                gpu, int8[matrix], scales[matrix], source[matrix],
                header.rows[matrix], header.columns[matrix]),
                error, error_size, operation);
        if (block_ok)
            block_ok = gpu_op(gpu, h3_gpu_submit(gpu), error, error_size,
                              operation);
        for (unsigned matrix = 0; block_ok && matrix < H3_PREP_INT8_MATRICES;
             matrix++) {
            size_t elements = (size_t)header.rows[matrix] * header.columns[matrix];
            if (elements > host_i8_capacity) {
                int8_t *grown = realloc(host_i8, elements);
                if (!grown) {
                    fail(error, error_size, "out of memory staging int8");
                    block_ok = 0;
                    break;
                }
                host_i8 = grown;
                host_i8_capacity = elements;
            }
            if (header.rows[matrix] > host_f32_capacity) {
                float *grown = realloc(host_f32,
                                       header.rows[matrix] * sizeof(float));
                if (!grown) {
                    fail(error, error_size, "out of memory staging scales");
                    block_ok = 0;
                    break;
                }
                host_f32 = grown;
                host_f32_capacity = header.rows[matrix];
            }
            if (!h3_gpu_tensor_read_i8(int8[matrix], host_i8, elements) ||
                !h3_gpu_tensor_read_f32(scales[matrix], host_f32,
                                        header.rows[matrix]) ||
                pwrite(descriptor, host_i8, elements,
                       (off_t)header.int8_offset[matrix]) != (ssize_t)elements ||
                pwrite(descriptor, host_f32,
                       (size_t)header.rows[matrix] * sizeof(float),
                       (off_t)header.scales_offset[matrix]) !=
                    (ssize_t)((size_t)header.rows[matrix] * sizeof(float))) {
                fail(error, error_size, "%s: cannot write matrix %u",
                     temp_path, matrix);
                block_ok = 0;
            }
        }
        for (unsigned matrix = 0; matrix < H3_PREP_INT8_MATRICES; matrix++) {
            h3_gpu_tensor_free(source[matrix]);
            h3_gpu_tensor_free(int8[matrix]);
            h3_gpu_tensor_free(scales[matrix]);
        }
        if (!block_ok) {
            close(descriptor);
            unlink(temp_path);
            goto cleanup;
        }
        if (close(descriptor) != 0) {
            fail(error, error_size, "%s: %s", temp_path, strerror(errno));
            unlink(temp_path);
            goto cleanup;
        }
        if (rename(temp_path, final_path) != 0) {
            fail(error, error_size, "%s: %s", final_path, strerror(errno));
            unlink(temp_path);
            goto cleanup;
        }
    }
    ok = 1;
cleanup:
    free(host_i8);
    free(host_f32);
    return ok;
}

int h3_dit_load_int8(h3_gpu *gpu, unsigned block,
                     const unsigned char fingerprint[32],
                     const unsigned char shaders[32],
                     h3_dit_int8_weights *out) {
    if (!gpu || !out || block >= H3_DIT_BLOCKS) return 0;
    memset(out, 0, sizeof(*out));
    char name[H3_PREP_INT8_NAME_MAX];
    if (!int8_name(name, sizeof(name), block, "")) return 0;
    struct stat status;
    if (stat(name, &status) != 0 || !S_ISREG(status.st_mode) ||
        status.st_size < (off_t)sizeof(h3_prep_int8_header))
        return 0;
    int descriptor = open(name, O_RDONLY | O_CLOEXEC);
    if (descriptor < 0) return 0;
    h3_prep_int8_header header;
    memset(&header, 0, sizeof(header));
    ssize_t got = pread(descriptor, &header, sizeof(header), 0);
    close(descriptor);
    if (got != (ssize_t)sizeof(header)) return 0;
    if (memcmp(header.magic, H3_PREP_INT8_MAGIC, sizeof(header.magic)) != 0 ||
        header.version != H3_PREP_INT8_VERSION ||
        header.header_bytes != (uint32_t)sizeof(header) ||
        header.block != block ||
        header.matrices != H3_PREP_INT8_MATRICES)
        return 0;
    if (memcmp(header.fingerprint, fingerprint,
               H3_PREP_INT8_FINGERPRINT) != 0 ||
        memcmp(header.shaders, shaders, H3_PREP_INT8_FINGERPRINT) != 0)
        return 0;
    for (unsigned matrix = 0; matrix < H3_PREP_INT8_MATRICES; matrix++) {
        uint32_t rows, columns;
        int8_matrix_shape(matrix, &rows, &columns);
        uint64_t int8_bytes = (uint64_t)rows * columns;
        uint64_t scales_bytes = (uint64_t)rows * sizeof(float);
        if (header.rows[matrix] != rows || header.columns[matrix] != columns ||
            header.int8_bytes[matrix] != int8_bytes ||
            header.scales_bytes[matrix] != scales_bytes ||
            header.int8_offset[matrix] % H3_PREP_INT8_ALIGN != 0 ||
            header.scales_offset[matrix] % H3_PREP_INT8_ALIGN != 0 ||
            header.int8_offset[matrix] > (uint64_t)status.st_size ||
            int8_bytes > (uint64_t)status.st_size - header.int8_offset[matrix] ||
            header.scales_offset[matrix] > (uint64_t)status.st_size ||
            scales_bytes >
                (uint64_t)status.st_size - header.scales_offset[matrix])
            return 0;
    }
    h3_gpu_tensor *targets[H3_PREP_INT8_MATRICES * 2] = {0};
    for (unsigned matrix = 0; matrix < H3_PREP_INT8_MATRICES; matrix++) {
        targets[matrix * 2] = h3_gpu_tensor_map_region(
            gpu, name, header.int8_offset[matrix],
            (size_t)header.rows[matrix] * header.columns[matrix], H3_GPU_I8);
        targets[matrix * 2 + 1] = h3_gpu_tensor_map_region(
            gpu, name, header.scales_offset[matrix], header.rows[matrix],
            H3_GPU_F32);
        if (!targets[matrix * 2] || !targets[matrix * 2 + 1]) {
            for (unsigned index = 0; index < H3_PREP_INT8_MATRICES * 2;
                 index++)
                h3_gpu_tensor_free(targets[index]);
            return 0;
        }
    }
    out->qkv_int8 = targets[0];
    out->qkv_scales = targets[1];
    out->out_int8 = targets[2];
    out->out_scales = targets[3];
    out->fc1_int8 = targets[4];
    out->fc1_scales = targets[5];
    out->fc2_int8 = targets[6];
    out->fc2_scales = targets[7];
    return 1;
}

h3_dit_schedule *h3_dit_schedule_precompute(
    const h3_weight_store *weights, h3_gpu *gpu,
    const h3_sigma_schedule *sigmas, int visual_condition,
    int audio_condition,
    h3_dit_schedule_progress progress, void *progress_opaque,
    char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!weights || !gpu || !sigmas || sigmas->steps < 1 ||
        sigmas->steps > H3_MAX_STEPS) {
        fail(error, error_size, "invalid AdaLN schedule arguments");
        return NULL;
    }
    h3_dit_schedule *schedule = calloc(1, sizeof(*schedule));
    if (!schedule) {
        fail(error, error_size, "out of memory creating AdaLN schedule");
        return NULL;
    }
    schedule->gpu = gpu;
    float *features = NULL;
    if (!prepare_rows(schedule, sigmas, visual_condition, audio_condition,
                      &features, error, error_size)) goto failed;
    if (h3_weight_store_directory(weights) &&
        load_prepared(weights, gpu, schedule, visual_condition,
                      audio_condition)) {
        free(features);
        fprintf(stderr, "h3 diag: adaln tables prepared\n");
        return schedule;
    }
    fprintf(stderr, "h3 diag: adaln tables computed\n");
    h3_gpu_tensor *time = time_embeddings(weights, gpu, schedule->time_rows,
                                           features, error, error_size);
    free(features);
    features = NULL;
    if (!time) goto failed;

    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++) {
        char weight_name[128], bias_name[128], operation[128];
        snprintf(weight_name, sizeof(weight_name),
                 "blocks.%u.adaln_proj.linear.weight", block);
        snprintf(bias_name, sizeof(bias_name),
                 "blocks.%u.adaln_proj.linear.bias", block);
        h3_gpu_tensor *weight = weight_bf16_2d(
            weights, gpu, weight_name, BLOCK_OUTPUT, H3_DIT_TIME_DIM,
            error, error_size);
        h3_gpu_tensor *bias = weight_bf16_1d(
            weights, gpu, bias_name, BLOCK_OUTPUT, error, error_size);
        schedule->blocks[block] = h3_gpu_tensor_new_bf16(
            gpu, (size_t)schedule->time_rows * BLOCK_OUTPUT);
        if (!weight || !bias || !schedule->blocks[block]) {
            if (!error || !*error)
                fail(error, error_size, "cannot allocate AdaLN block %u: %s",
                     block, h3_gpu_error(gpu));
            free_tensor(&weight);
            free_tensor(&bias);
            h3_gpu_tensor_free(time);
            goto failed;
        }
        snprintf(operation, sizeof(operation), "AdaLN block %u", block);
        int ok = gpu_op(gpu, h3_gpu_begin(gpu), error, error_size, operation) &&
            gpu_op(gpu, h3_gpu_linear_bf16(
                gpu, schedule->blocks[block], time, weight, bias,
                schedule->time_rows, H3_DIT_TIME_DIM, BLOCK_OUTPUT),
                error, error_size, operation) &&
            gpu_op(gpu, h3_gpu_submit(gpu), error, error_size, operation);
        free_tensor(&weight);
        free_tensor(&bias);
        if (!ok) {
            h3_gpu_tensor_free(time);
            goto failed;
        }
        if (progress) progress((int)block + 1, (int)H3_DIT_BLOCKS,
                               progress_opaque);
    }

    h3_gpu_tensor *final_w = weight_bf16_2d(
        weights, gpu, "final_layer.adaln_proj.linear.weight",
        FINAL_OUTPUT, H3_DIT_TIME_DIM, error, error_size);
    h3_gpu_tensor *final_b = weight_bf16_1d(
        weights, gpu, "final_layer.adaln_proj.linear.bias",
        FINAL_OUTPUT, error, error_size);
    schedule->final = h3_gpu_tensor_new_bf16(
        gpu, (size_t)schedule->time_rows * FINAL_OUTPUT);
    if (!final_w || !final_b || !schedule->final ||
        !gpu_op(gpu, h3_gpu_begin(gpu), error, error_size,
                "begin final AdaLN") ||
        !gpu_op(gpu, h3_gpu_linear_bf16(
            gpu, schedule->final, time, final_w, final_b, schedule->time_rows,
            H3_DIT_TIME_DIM, FINAL_OUTPUT), error, error_size,
            "final AdaLN projection") ||
        !gpu_op(gpu, h3_gpu_submit(gpu), error, error_size,
                "submit final AdaLN")) {
        if ((!error || !*error) && (!final_w || !final_b || !schedule->final))
            fail(error, error_size, "cannot allocate final AdaLN tensors: %s",
                 h3_gpu_error(gpu));
        free_tensor(&final_w);
        free_tensor(&final_b);
        h3_gpu_tensor_free(time);
        goto failed;
    }
    free_tensor(&final_w);
    free_tensor(&final_b);
    h3_gpu_tensor_free(time);
    return schedule;

failed:
    free(features);
    h3_dit_schedule_free(schedule);
    return NULL;
}

void h3_dit_schedule_free(h3_dit_schedule *schedule) {
    if (!schedule) return;
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++)
        h3_gpu_tensor_free(schedule->blocks[block]);
    h3_gpu_tensor_free(schedule->final);
    free(schedule->video_rows);
    free(schedule->audio_rows);
    free(schedule->visual_condition_rows);
    free(schedule->audio_condition_rows);
    free(schedule);
}

int h3_dit_schedule_steps(const h3_dit_schedule *schedule) {
    return schedule ? schedule->steps : 0;
}

uint32_t h3_dit_schedule_time_rows(const h3_dit_schedule *schedule) {
    return schedule ? schedule->time_rows : 0;
}

uint32_t h3_dit_schedule_video_row(const h3_dit_schedule *schedule, int step) {
    return schedule && step >= 0 && step < schedule->steps ?
        schedule->video_rows[step] : UINT32_MAX;
}

uint32_t h3_dit_schedule_audio_row(const h3_dit_schedule *schedule, int step) {
    return schedule && step >= 0 && step < schedule->steps ?
        schedule->audio_rows[step] : UINT32_MAX;
}

uint32_t h3_dit_schedule_visual_condition_row(
    const h3_dit_schedule *schedule, int step) {
    return schedule && schedule->visual_condition_rows && step >= 0 &&
        step < schedule->steps ? schedule->visual_condition_rows[step] :
        UINT32_MAX;
}

uint32_t h3_dit_schedule_audio_condition_row(
    const h3_dit_schedule *schedule, int step) {
    return schedule && schedule->audio_condition_rows && step >= 0 &&
        step < schedule->steps ? schedule->audio_condition_rows[step] :
        UINT32_MAX;
}

const h3_gpu_tensor *h3_dit_schedule_block(const h3_dit_schedule *schedule,
                                           unsigned block) {
    return schedule && block < H3_DIT_BLOCKS ? schedule->blocks[block] : NULL;
}

double h3_dit_schedule_gate_score(const h3_dit_schedule *schedule,
                                  unsigned block) {
    if (!schedule || block >= H3_DIT_BLOCKS || !schedule->blocks[block])
        return -1.0;
    size_t count = (size_t)schedule->time_rows * BLOCK_OUTPUT;
    uint16_t *values = malloc(count * sizeof(*values));
    if (!values || !h3_gpu_tensor_read_bf16(schedule->blocks[block], values,
                                             count)) {
        free(values);
        return -1.0;
    }
    double total = 0.0;
    size_t samples = 0;
    for (uint32_t row = 0; row < schedule->time_rows; row++)
        for (uint32_t modality = 0; modality < H3_DIT_MODALITIES; modality++)
            for (uint32_t slot = 2; slot <= 5; slot += 3) {
                size_t base = ((size_t)row * H3_DIT_MODALITIES *
                               H3_DIT_ADALN_SLOTS +
                               (size_t)modality * H3_DIT_ADALN_SLOTS + slot) *
                              H3_DIT_HIDDEN;
                for (uint32_t column = 0; column < H3_DIT_HIDDEN; column++) {
                    uint32_t bits = (uint32_t)values[base + column] << 16;
                    float value;
                    memcpy(&value, &bits, sizeof(value));
                    total += fabs((double)value);
                }
                samples += H3_DIT_HIDDEN;
            }
    free(values);
    return samples ? total / (double)samples : -1.0;
}

void h3_dit_schedule_prune(h3_dit_schedule *schedule,
                           const uint8_t *active_blocks, size_t count) {
    if (!schedule || !active_blocks || count != H3_DIT_BLOCKS) return;
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++) {
        if (active_blocks[block]) continue;
        h3_gpu_tensor_free(schedule->blocks[block]);
        schedule->blocks[block] = NULL;
    }
}

const h3_gpu_tensor *h3_dit_schedule_final(const h3_dit_schedule *schedule) {
    return schedule ? schedule->final : NULL;
}

int h3_dit_schedule_row_map(const h3_dit_schedule *schedule, int step,
                            const h3_layout *layout,
                            const uint8_t *text_tags, size_t text_tag_count,
                            uint32_t *rows, size_t row_count) {
    if (!schedule || step < 0 || step >= schedule->steps || !layout || !rows ||
        row_count != layout->seq_len || !layout->segments ||
        (text_tags && text_tag_count != (size_t)layout->signature[0])) return 0;
    size_t text_index = 0;
    for (size_t seg_index = 0; seg_index < layout->segment_count; seg_index++) {
        const h3_segment *segment = &layout->segments[seg_index];
        if (segment->start > segment->stop || segment->stop > row_count)
            return 0;
        uint32_t time_row;
        uint32_t tag;
        switch (segment->kind) {
        case H3_SEG_TEXT:
            time_row = schedule->video_rows[step];
            for (size_t row = segment->start; row < segment->stop; row++) {
                uint32_t text_tag = text_tags ? text_tags[text_index] : 1u;
                if (text_tag >= H3_DIT_MODALITIES) return 0;
                rows[row] = time_row * H3_DIT_MODALITIES + text_tag;
                text_index++;
            }
            continue;
        case H3_SEG_COND:
        case H3_SEG_REF_IMAGE:
            if (!schedule->visual_condition_rows) return 0;
            time_row = schedule->visual_condition_rows[step];
            tag = 0;
            break;
        case H3_SEG_REF_AUDIO:
            if (!schedule->audio_condition_rows) return 0;
            time_row = schedule->audio_condition_rows[step];
            tag = 2;
            break;
        case H3_SEG_AUDIO:
            time_row = schedule->audio_rows[step];
            tag = 2;
            break;
        case H3_SEG_VIDEO:
            time_row = schedule->video_rows[step];
            tag = 0;
            break;
        default:
            return 0;
        }
        uint32_t modulation = time_row * H3_DIT_MODALITIES + tag;
        for (size_t row = segment->start; row < segment->stop; row++)
            rows[row] = modulation;
    }
    return text_index == (size_t)layout->signature[0];
}
