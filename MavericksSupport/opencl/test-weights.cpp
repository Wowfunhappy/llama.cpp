// Exercise the persistent layout, including switches between prompt and decode.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static void check_matrix(ggml_backend_t backend, ggml_type type, int m, int depth, int prompt) {
    ggml_context * weights = ggml_init({1 << 20, nullptr, true});
    ggml_context * ctx = ggml_init({4 << 20, nullptr, true});
    ggml_new_tensor_1d(weights, GGML_TYPE_F32, 13); // exercise nonzero buffer offsets
    auto * a = ggml_new_tensor_2d(weights, type, depth, m);
    auto * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, depth, prompt);
    auto * bw = ggml_backend_alloc_ctx_tensors(weights, backend);
    GGML_ASSERT(bw);
    ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    struct case_t {
        int cols;
        ggml_tensor * result;
        ggml_cgraph * graph;
    };
    std::vector<case_t> cases;
    for (int cols : {1, prompt, 3, 15, 9, 16, 17, 32, 33, 64}) {
        auto * x = ggml_view_2d(ctx, b, depth, cols, b->nb[1], 0);
        auto * y = ggml_mul_mat(ctx, a, x);
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        cases.push_back({cols, y, graph});
    }
    auto * bx = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(bx);

    std::mt19937 gen(451);
    std::uniform_real_distribution<float> random(-1, 1);
    std::vector<float> row(depth), inputs(depth * prompt);
    std::vector<unsigned char> data(ggml_nbytes(a)), copy(data.size());
    auto traits = ggml_get_type_traits(type);
    for (int r = 0; r < m; ++r) {
        for (auto & x : row) x = random(gen);
        traits->from_float_ref(row.data(), data.data() + r * a->nb[1], depth);
    }
    for (auto & x : inputs) x = random(gen);
    ggml_backend_tensor_set(a, data.data(), 0, data.size());
    ggml_backend_tensor_set(b, inputs.data(), 0, ggml_nbytes(b));

    for (int step : {0, 1, 2, 3, 0, 1, 4, 5, 6, 7, 8, 9, 0}) {
        auto & test = cases[step];
        GGML_ASSERT(ggml_backend_graph_compute(backend, test.graph) == GGML_STATUS_SUCCESS);
        std::vector<float> out(m * test.cols);
        ggml_backend_tensor_get(test.result, out.data(), 0, ggml_nbytes(test.result));
        for (int r : {0, 1, 30, 31, 32, 63, m / 2, m - 1}) {
            traits->to_float(data.data() + r * a->nb[1], row.data(), depth);
            for (int j = 0; j < test.cols; ++j) {
                double ref = 0;
                for (int i = 0; i < depth; ++i) ref += double(row[i]) * inputs[j * depth + i];
                float value = out[j * m + r];
                if (!std::isfinite(value) || std::abs(value - ref) > 0.001 + 0.0001 * std::abs(ref)) {
                    std::fprintf(stderr, "%s %s %d x %d x %d at %d,%d: %.7g vs %.7g\n", ggml_backend_name(backend),
                                 ggml_type_name(type), m, depth, test.cols, r, j, value, ref);
                    std::exit(1);
                }
            }
        }
        if (step == 2) {
            std::copy_n(data.begin() + a->nb[1], a->nb[1], data.begin());
            ggml_backend_tensor_set(a, data.data(), 0, a->nb[1]);
        }
    }
    ggml_backend_tensor_get(a, copy.data(), 0, copy.size());
    GGML_ASSERT(data == copy);
    std::printf("%s %s %d x %d x %d passed\n", ggml_backend_name(backend), ggml_type_name(type), m, depth, prompt);
    ggml_backend_buffer_free(bx);
    ggml_backend_buffer_free(bw);
    ggml_free(ctx);
    ggml_free(weights);
}

// Match a selected expert's output to a dequantized dot product. Exercise
// negative expert IDs, strided scale views, and broadcasting the activation.
static void check_experts(ggml_backend_t backend, int scale_mode) {
    constexpr int depth = 256, rows = 64, experts = 4, tokens = 3, slots = 2;
    const ggml_type type = GGML_TYPE_Q4_0;
    auto * weights = ggml_init({1 << 20, nullptr, true});
    auto * ctx = ggml_init({2 << 20, nullptr, true});
    auto * a = ggml_new_tensor_3d(weights, type, depth, rows, experts);
    auto * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, depth, 1, tokens);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, slots, tokens);
    auto * scales = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * rows, experts);
    auto * sc = scale_mode == 0   ? ggml_view_1d(ctx, scales, 1, 0)
                : scale_mode == 1 ? ggml_view_1d(ctx, scales, experts, 0)
                                  : ggml_view_2d(ctx, scales, rows, experts, scales->nb[1], 0);
    auto * dst = ggml_mul_mat_id_ext(ctx, a, b, ids, sc, nullptr);
    auto * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, dst);
    auto * wa = ggml_backend_alloc_ctx_tensors(weights, backend);
    auto * wb = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(wa && wb);
    ggml_backend_buffer_set_usage(wa, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<unsigned char> data(ggml_nbytes(a)), copy(data.size());
    std::vector<float> factor(ggml_nelements(scales)), input(ggml_nelements(b)), out(ggml_nelements(dst)), row(depth);
    std::mt19937 gen(53);
    std::uniform_real_distribution<float> rng(-1, 1);
    for (auto & v : factor) v = rng(gen);
    for (auto & v : input) v = rng(gen);
    auto * traits = ggml_get_type_traits(type);
    for (int r = 0; r < experts * rows; r++) {
        for (auto & v : row) v = rng(gen);
        traits->from_float_ref(row.data(), data.data() + r * a->nb[1], depth);
    }
    const int32_t which[] = {3, 0, 1, -1, 3, 2};
    ggml_backend_tensor_set(a, data.data(), 0, data.size());
    ggml_backend_tensor_set(b, input.data(), 0, ggml_nbytes(b));
    ggml_backend_tensor_set(scales, factor.data(), 0, ggml_nbytes(scales));
    ggml_backend_tensor_set(ids, which, 0, sizeof(which));
    GGML_ASSERT(ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(dst, out.data(), 0, ggml_nbytes(dst));
    for (int i = 0; i < tokens * slots; i++)
        for (int r = 0; r < rows; r++) {
            int expert = which[i];
            double ref = 0;
            if (expert >= 0) {
                traits->to_float(data.data() + expert * a->nb[2] + r * a->nb[1], row.data(), depth);
                for (int j = 0; j < depth; j++) ref += double(row[j]) * input[i / slots * depth + j];
                ref *= factor[scale_mode == 0 ? 0 : scale_mode == 1 ? expert : 2 * rows * expert + r];
            }
            GGML_ASSERT(std::abs(ref - out[i * rows + r]) < 0.001);
        }
    ggml_backend_tensor_get(a, copy.data(), 0, data.size());
    GGML_ASSERT(copy == data);
    ggml_backend_buffer_free(wb);
    ggml_backend_buffer_free(wa);
    ggml_free(ctx);
    ggml_free(weights);
    std::printf("%s expert scale mode %d passed\n", ggml_backend_name(backend), scale_mode);
}

// These shapes exceed the attention workspace. Sample heads and queries on
// both sides of the splits and check against independently computed softmax.
template <int dim>
static void check_attention(ggml_backend_t backend, int keys, int queries, int kv_heads, int mask_heads) {
    constexpr int heads = 32;
    const float scale = 0.125f;
    const float cap = mask_heads == 1 ? 0.0f : 3.0f;
    auto * ctx = ggml_init({2 << 20, nullptr, true});
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, queries, heads);
    auto * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, dim, keys, kv_heads);
    auto * v = ggml_dup_tensor(ctx, k);
    auto * mask = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, keys, queries, mask_heads);
    auto * dst = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.0f, cap);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, dst);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);

    std::mt19937 gen(243);
    std::uniform_real_distribution<float> rng(-1, 1);
    std::vector<float> query(ggml_nelements(q)), result(ggml_nelements(dst));
    std::vector<ggml_fp16_t> key(ggml_nelements(k)), value(key.size()), bias(ggml_nelements(mask));
    for (auto & x : query) x = rng(gen);
    for (auto & x : key) x = ggml_fp32_to_fp16(rng(gen));
    for (auto & x : value) x = ggml_fp32_to_fp16(rng(gen));
    for (int h = 0; h < mask_heads; ++h) {
        for (int j = 0; j < queries; ++j) {
            auto * row = bias.data() + (h * queries + j) * keys;
            std::fill_n(row, keys, ggml_fp32_to_fp16(-INFINITY));
            if (j != 0) std::fill_n(row, 1 + (h * 137 + j * 29) % keys, ggml_fp32_to_fp16(0));
        }
    }
    ggml_backend_tensor_set(q, query.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, key.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(v, value.data(), 0, ggml_nbytes(v));
    ggml_backend_tensor_set(mask, bias.data(), 0, ggml_nbytes(mask));
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(dst, result.data(), 0, ggml_nbytes(dst));

    for (int h : {0, 3, 4, 15, 23, 24, 31}) {
        for (int j : {0, 1, 127, 128, 255, 256, queries - 1}) {
            if (j >= queries) continue;
            auto * src = query.data() + (h * queries + j) * dim;
            auto * actual = result.data() + (j * heads + h) * dim;
            double expected[dim] = {}, total = 0;
            const int count = j == 0 ? 0 : 1 + ((h % mask_heads) * 137 + j * 29) % keys;
            for (int i = 0; i < count; ++i) {
                const size_t off = (h / (heads / kv_heads) * keys + i) * dim;
                double dot = 0;
                for (int d = 0; d < dim; ++d) dot += double(src[d]) * ggml_fp16_to_fp32(key[off + d]);
                double score = dot * scale;
                if (cap) score = cap * std::tanh(score / cap);
                const double weight = std::exp(score);
                total += weight;
                for (int d = 0; d < dim; ++d) expected[d] += weight * ggml_fp16_to_fp32(value[off + d]);
            }
            for (int d = 0; d < dim; ++d) {
                const double ref = total ? expected[d] / total : 0;
                GGML_ASSERT(std::isfinite(actual[d]) && std::abs(actual[d] - ref) < 1e-4);
            }
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    std::printf("%s attention %d keys x %d queries (dim %d) passed\n", ggml_backend_name(backend), keys, queries, dim);
}

// The event must fence the first read even if a later graph reuses the buffers.
static void check_async(ggml_backend_t backend) {
    constexpr int n = 1024;
    auto * ctx = ggml_init({2 << 20, nullptr, true});
    auto * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    auto * y = ggml_scale(ctx, x, 2.0f);
    auto * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, y);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    auto * event = ggml_backend_event_new(ggml_backend_get_device(backend));
    GGML_ASSERT(buf && event);
    std::vector<float> src(n), first(n), second(n);
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < n; ++i) src[i] = i + pass;
        ggml_backend_tensor_set(x, src.data(), 0, ggml_nbytes(x));
        GGML_ASSERT(ggml_backend_graph_compute_async(backend, g) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get_async(backend, y, first.data(), 0, ggml_nbytes(y));
        ggml_backend_event_record(event, backend);
        for (float & v : src) v += n;
        ggml_backend_tensor_set(x, src.data(), 0, ggml_nbytes(x));
        GGML_ASSERT(ggml_backend_graph_compute_async(backend, g) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get_async(backend, y, second.data(), 0, ggml_nbytes(y));
        ggml_backend_event_synchronize(event);
        for (int i = 0; i < n; ++i) GGML_ASSERT(first[i] == 2 * (i + pass));
        ggml_backend_synchronize(backend);
        for (int i = 0; i < n; ++i) GGML_ASSERT(second[i] == 2 * src[i]);
    }
    ggml_backend_event_free(event);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    std::printf("%s async reads passed\n", ggml_backend_name(backend));
}

int main() {
    unsigned tested = 0;
    for (const char * name : {"OpenCL0", "OpenCL0b"}) {
        auto * backend = ggml_backend_init_by_name(name, nullptr);
        if (!backend) continue;
        check_matrix(backend, GGML_TYPE_Q4_K, 128, 768, 65);
        check_matrix(backend, GGML_TYPE_Q4_K, 3072, 4096, 122);
        check_matrix(backend, GGML_TYPE_Q4_K, 8192, 3072, 65);
        check_matrix(backend, GGML_TYPE_Q4_K, 4096, 8192, 191);
        check_matrix(backend, GGML_TYPE_Q4_0, 256, 5376, 96);
        check_matrix(backend, GGML_TYPE_Q6_K, 256, 3072, 129);
        check_matrix(backend, GGML_TYPE_Q6_K, 128, 768, 65);
        for (int i = 0; i < 3; i++) check_experts(backend, i);
        check_attention<64>(backend, 2048, 385, 8, 16);
        check_attention<64>(backend, 4096, 273, 1, 1);
        check_attention<64>(backend, 1025, 33, 8, 16);
        check_attention<64>(backend, 512, 12, 8, 1);
        check_attention<128>(backend, 1025, 19, 8, 16);
        check_attention<128>(backend, 512, 12, 8, 1);
        check_matrix(backend, GGML_TYPE_Q6_K, 1024, 8192, 65);
        check_async(backend);
        ggml_backend_free(backend);
        ++tested;
    }
    return !tested;
}
