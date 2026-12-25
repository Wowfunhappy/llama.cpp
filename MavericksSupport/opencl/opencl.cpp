// Mavericks OpenCL 1.2 backend. See README.md for supported tensor layouts.
#include "ggml-opencl.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "kernels.h"

#include <OpenCL/opencl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "worker.h"

namespace {
// A single in-order queue shares this workspace between matrix slabs,
// reversible weight reordering, and attention. Account for it during fitting.
constexpr size_t weights_size = 64u << 20;
constexpr size_t prompt_size = 16u << 20;
constexpr size_t result_size = 16u << 20;
constexpr size_t scratch_size = weights_size + prompt_size + result_size;
struct Device {
    cl_mem scratch = nullptr;
    std::string name;
    char description[1024] = {};
    ggml_backend_device dev = {};
    ggml_backend_buffer_type buft = {};
    cl_device_id id = nullptr;
    bool integrated = false;
    size_t memory = 0, limit = 0;
    std::atomic<size_t> allocated{0};
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    size_t budget = 0;
    unsigned ordinal = 0;
    cl_uint units = 1;
    bool flash64 = false, flash128 = false, fused_q4 = false;
    std::unique_ptr<Worker> worker;
    std::map<std::string, cl_kernel> kernels;
    std::mutex lock;
    bool pending = false;

    // Keep host data alive across nonblocking input writes. The in-order
    // queue consumes them before graph execution or a synchronous read.
    std::vector<std::vector<unsigned char>> uploads;

    cl_int sync() {
        cl_int status = wait_queue(queue);
        if (!status) {
            uploads.clear();
            pending = false;
        }
        return status;
    }

    cl_int write(cl_mem mem, size_t off, size_t n, const void * src) {
        if (auto err = plain(mem)) return err;
        const bool small = n <= 65536 && uploads.size() < 32;
        if (small) {
            auto * p = static_cast<const unsigned char *>(src);
            uploads.emplace_back(p, p + n);
            src = uploads.back().data();
        }
        cl_int err = clEnqueueWriteBuffer(queue, mem, CL_FALSE, off, n, src, 0, nullptr, nullptr);
        return err || small ? err : sync();
    }

    // The layout is local to this command queue. Resolve every transition
    // in order, including access through a differently shaped tensor view.
    std::map<cl_mem, std::map<size_t, Layout>> interleaved;

    cl_int reorder(cl_mem mem, const Layout & l, int reverse) {
        const bool q4_0 = l.type == GGML_TYPE_Q4_0;
        auto k = kernels.at(l.type == GGML_TYPE_Q4_K ? "reorder" : "reorder_half");
        const uint32_t off = l.off / 4, blocks = l.n0 / (q4_0 ? 32 : 256);
        cl_int err = clSetKernelArg(k, 0, sizeof(mem), &mem);
        if (!err) err = clSetKernelArg(k, 2, 4, &blocks);
        if (!err) err = clSetKernelArg(k, 3, 4, &reverse);
        if (!err) err = clSetKernelArg(k, 4, sizeof(scratch), &scratch);
        if (l.type != GGML_TYPE_Q4_K) {
            const uint32_t words = q4_0 ? 4 : 52, scale = q4_0 ? 0 : 104;
            if (!err) err = clSetKernelArg(k, 5, sizeof(words), &words);
            if (!err) err = clSetKernelArg(k, 6, sizeof(scale), &scale);
        }
        size_t rows = weights_size / l.s1 / 32 * 32;
        for (size_t first = 0; first < (size_t(l.n1) * l.n2) && !err; first += rows) {
            size_t count = std::min(rows, (size_t(l.n1) * l.n2) - first);
            const uint32_t pos = off + first * l.s1 / 4;
            err = clEnqueueCopyBuffer(queue, mem, scratch, size_t(pos) * 4, 0, count * l.s1, 0, nullptr, nullptr);
            if (!err) err = clSetKernelArg(k, 1, 4, &pos);
            const size_t global[] = {count, blocks * 8u}, local[] = {32, 8};
            if (!err) err = clEnqueueNDRangeKernel(queue, k, 2, nullptr, global, local, 0, nullptr, nullptr);
        }
        return err;
    }

    cl_int plain(cl_mem mem) {
        auto it = interleaved.find(mem);
        if (it == interleaved.end()) return CL_SUCCESS;
        while (!it->second.empty()) {
            auto item = it->second.begin();
            auto err = reorder(mem, item->second, 1);
            if (err) return err;
            it->second.erase(item);
        }
        interleaved.erase(it);
        return CL_SUCCESS;
    }

    cl_int prepare(cl_mem mem, const Layout & l) {
        if (l.type != GGML_TYPE_Q4_K && l.type != GGML_TYPE_Q4_0 && l.type != GGML_TYPE_Q6_K) return CL_SUCCESS;
        if (!l.interleaved) return plain(mem);
        auto & stored = interleaved[mem];
        const auto it = stored.find(l.off);
        if (it != stored.end()) {
            GGML_ASSERT(it->second.n0 == l.n0 && it->second.n1 == l.n1 && it->second.n2 == l.n2 &&
                        it->second.type == l.type);
            return CL_SUCCESS;
        }
        cl_int err = reorder(mem, l, 0);
        if (!err) stored.emplace(l.off, l);
        return err;
    }

    ~Device() {
        if (!uploads.empty()) clFinish(queue);
        for (auto & k : kernels) clReleaseKernel(k.second);
        if (scratch) clReleaseMemObject(scratch);
        if (program) clReleaseProgram(program);
        if (queue) clReleaseCommandQueue(queue);
        if (context) clReleaseContext(context);
    }

    bool initialize() {
        cl_int err;
        context = clCreateContext(nullptr, 1, &id, nullptr, nullptr, &err);
        if (!context) return false;
        queue = clCreateCommandQueue(context, id, 0, &err);
        if (!queue) return false;
        const char * src = source;
        program = clCreateProgramWithSource(context, 1, &src, nullptr, &err);
        if (!program) return false;
        // The Mavericks NVIDIA driver rejects an explicit -cl-std=CL1.2.
        if (clBuildProgram(program, 1, &id, nullptr, nullptr, nullptr) != CL_SUCCESS) {
            char log[16384] = {};
            clGetProgramBuildInfo(program, id, CL_PROGRAM_BUILD_LOG, sizeof(log), log, nullptr);
            GGML_LOG_ERROR("OpenCL build failed on %s: %s\n", description, log);
            return false;
        }
        scratch = clCreateBuffer(context, CL_MEM_READ_WRITE, scratch_size, nullptr, &err);
        if (!scratch) return false;
        for (auto name : {"packed_experts",
                          "rank_experts",
                          "small_sum",
                          "fetch_probs",
                          "expert_binary",
                          "clip_values",
                          "reorder_half",
                          "packed_vector_pair",
                          "packed_q6_pair",
                          "packed_q6",
                          "expand_q6",
                          "packed_q4_0",
                          "expand_q4_0",
                          "packed_vector",
                          "block_sums",
                          "packed_scaled",
                          "packed_expand",
                          "reorder",
                          "partial_attention",
                          "merge_attention",
                          "prepare_attention",
                          "normalize_attention",
                          "attention_product",
                          "combine",
                          "transpose_prompt",
                          "expand_k",
                          "product",
                          "product_narrow",
                          "product_q4",
                          "matvec_id",
                          "attention",
                          "flash_64",
                          "flash_128",
                          "matmul_wide",
                          "matmul_quant",
                          "matvec_q4",
                          "matvec_q6",
                          "matvec_legacy",
                          "matvec",
                          "matmul",
                          "pointwise",
                          "copy_tensor",
                          "rows",
                          "rms",
                          "residual_rms",
                          "softmax",
                          "rope"}) {
            cl_kernel k = clCreateKernel(program, name, &err);
            if (!k) return false;
            kernels[name] = k;
        }
        // The compiler can lower the group limit for kernels that use many registers.
        cl_ulong available = 0;
        clGetDeviceInfo(id, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(available), &available, nullptr);
        auto fits = [&](const char * name) {
            size_t group = 0;
            cl_ulong used = 0;
            auto k = kernels.at(name);
            return !clGetKernelWorkGroupInfo(k, id, CL_KERNEL_WORK_GROUP_SIZE, sizeof(group), &group, nullptr) &&
                   !clGetKernelWorkGroupInfo(k, id, CL_KERNEL_LOCAL_MEM_SIZE, sizeof(used), &used, nullptr) &&
                   group >= 128 && used <= available;
        };
        flash64 = fits("flash_64");
        flash128 = fits("flash_128");
        fused_q4 = fits("product_q4");
        return true;
    }
};

struct Buffer {
    Device * device;
    cl_mem mem;
    void * base;
    unsigned handle;
};

Buffer * buffer(ggml_backend_buffer_t b) { return static_cast<Buffer *>(b->context); }

size_t offset(Buffer * b, const ggml_tensor * t) { return uintptr_t(t->data) - uintptr_t(b->base); }

void check_io(cl_int error) {
    if (error != CL_SUCCESS) GGML_ABORT("OpenCL operation failed: %d", error);
}

// Blocking waits can sleep for a full 100 ms on Mavericks NVIDIA.
cl_int wait_event(cl_event event) {
    cl_int status = CL_QUEUED;
    while (status > CL_COMPLETE) {
        if (clGetEventInfo(event, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, nullptr))
            return clWaitForEvents(1, &event);
        if (status > CL_COMPLETE) usleep(10);
    }
    return status;
}

cl_int wait_queue(cl_command_queue queue) {
    cl_event event;
    if (clEnqueueMarkerWithWaitList(queue, 0, nullptr, &event) != CL_SUCCESS) return clFinish(queue);
    cl_int status = clFlush(queue) ? clFinish(queue) : wait_event(event);
    clReleaseEvent(event);
    return status;
}

#include "worker.inc"

ggml_backend_buffer_t allocate(ggml_backend_buffer_type_t type, size_t size) {
    auto * d = static_cast<Device *>(type->context);
    std::lock_guard<std::mutex> guard(d->lock);
    if (size > d->limit || size > d->budget - d->allocated.load()) {
        GGML_LOG_ERROR("%s: GPU allocation exceeds the Mavericks memory budget. Reduce -ngl or -c.\n", d->name.c_str());
        return nullptr;
    }
    // ggml only uses these addresses to compute offsets into device buffers.
    void * base = mmap(nullptr, size, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (base == MAP_FAILED) return nullptr;
    cl_int err;
    cl_mem mem = nullptr;
    unsigned handle = 0;
    if (d->worker) {
        handle = d->worker->next_id++;
        err =
            d->worker->start(d->ordinal) ? d->worker->request({Command::alloc, handle, size}) : CL_DEVICE_NOT_AVAILABLE;
    } else {
        mem = clCreateBuffer(d->context, CL_MEM_READ_WRITE, size, nullptr, &err);
    }
    if (err) {
        munmap(base, size);
        GGML_LOG_ERROR("OpenCL allocation of %zu bytes failed: %d\n", size, err);
        return nullptr;
    }
    d->allocated += size;
    ggml_backend_buffer_i iface = {};
    iface.get_base = [](ggml_backend_buffer_t b) { return buffer(b)->base; };
    iface.free_buffer = [](ggml_backend_buffer_t b) {
        auto * p = buffer(b);
        if (auto * w = p->device->worker.get()) {
            std::lock_guard<std::mutex> lock(p->device->lock);
            w->request({Command::release, p->handle});
        } else {
            std::lock_guard<std::mutex> guard(p->device->lock);
            p->device->interleaved.erase(p->mem);
            clReleaseMemObject(p->mem);
        }
        munmap(p->base, b->size);
        p->device->allocated -= b->size;
        delete p;
    };
    iface.set_tensor = [](ggml_backend_buffer_t b, ggml_tensor * t, const void * src, size_t pos, size_t n) {
        auto * p = buffer(b);
        if (auto * w = p->device->worker.get()) {
            std::lock_guard<std::mutex> lock(p->device->lock);
            while (n) {
                const size_t bytes = std::min(n, staging_size);
                check_io(w->request({Command::write, p->handle, bytes, offset(p, t) + pos}, src));
                src = static_cast<const char *>(src) + bytes;
                n -= bytes;
                pos += bytes;
            }
            return;
        }
        std::lock_guard<std::mutex> guard(p->device->lock);
        check_io(p->device->write(p->mem, offset(p, t) + pos, n, src));
    };
    iface.get_tensor = [](ggml_backend_buffer_t b, const ggml_tensor * t, void * dst, size_t pos, size_t n) {
        auto * p = buffer(b);
        if (auto * w = p->device->worker.get()) {
            std::lock_guard<std::mutex> lock(p->device->lock);
            while (n) {
                const size_t bytes = std::min(n, staging_size);
                check_io(w->request({Command::read, p->handle, bytes, offset(p, t) + pos}, nullptr, dst));
                p->device->pending = false;
                dst = static_cast<char *>(dst) + bytes;
                n -= bytes;
                pos += bytes;
            }
            return;
        }
        std::lock_guard<std::mutex> guard(p->device->lock);
        check_io(p->device->plain(p->mem));
        check_io(
            clEnqueueReadBuffer(p->device->queue, p->mem, CL_FALSE, offset(p, t) + pos, n, dst, 0, nullptr, nullptr));
        check_io(p->device->sync());
    };
    iface.clear = [](ggml_backend_buffer_t b, uint8_t value) {
        auto * p = buffer(b);
        if (auto * w = p->device->worker.get()) {
            std::lock_guard<std::mutex> lock(p->device->lock);
            check_io(w->request({Command::clear, p->handle, b->size, value}));
            p->device->pending = false;
            return;
        }
        std::lock_guard<std::mutex> guard(p->device->lock);
        p->device->interleaved.erase(p->mem);
        check_io(clEnqueueFillBuffer(p->device->queue, p->mem, &value, 1, 0, b->size, 0, nullptr, nullptr));
        check_io(p->device->sync());
    };
    return ggml_backend_buffer_init(type, iface, new Buffer{d, mem, base, handle}, size);
}

bool numeric(ggml_type type) { return type == GGML_TYPE_F32 || type == GGML_TYPE_F16; }

bool weight(ggml_type type) {
    return numeric(type) || type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_K ||
           type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K;
}

bool supported(ggml_backend_dev_t dev, const ggml_tensor * t) {
    if (ggml_op_is_empty(t->op)) return true;
    const auto * a = t->src[0];
    const auto * b = t->src[1];
    const auto * c = t->src[2];
    auto fits = [dev](const ggml_tensor * x) {
        return x && ggml_nbytes(x) <= static_cast<Device *>(dev->context)->limit && ggml_nelements(x) <= INT_MAX;
    };
    if (!fits(t) || !fits(a) || (b && !fits(b)) || (c && !fits(c))) return false;
    const bool floats = a->type == GGML_TYPE_F32 && t->type == GGML_TYPE_F32;
    switch (t->op) {
    case GGML_OP_MUL_MAT_ID:
        return (a->type == GGML_TYPE_Q4_0 || a->type == GGML_TYPE_Q8_0 || a->type == GGML_TYPE_Q4_K ||
                a->type == GGML_TYPE_Q6_K) &&
               b->type == GGML_TYPE_F32 && b->nb[0] == 4 && t->type == GGML_TYPE_F32 &&
               a->nb[0] == ggml_type_size(a->type) && (!t->src[3] || fits(t->src[3])) && !t->src[4];
    case GGML_OP_MUL_MAT:
        return weight(a->type) && numeric(b->type) && t->type == GGML_TYPE_F32 && !c && !t->src[3] &&
               (!ggml_is_quantized(a->type) || a->nb[0] == ggml_type_size(a->type));
    case GGML_OP_ARGSORT:
        return a->type == GGML_TYPE_F32 && a->ne[0] <= 256 && ggml_is_contiguous(a);
    case GGML_OP_SUM_ROWS:
        return floats && ggml_is_contiguous(a) && a->ne[0] <= 32;
    case GGML_OP_CLAMP:
        return floats && ggml_is_contiguous(a) && ggml_is_contiguous(t);
    case GGML_OP_GET_ROWS:
        if (floats && a->ne[0] == 1 && a->ne[3] == 1 && b->type == GGML_TYPE_I32) return true;
        return weight(a->type) && ggml_is_matrix(a) && ggml_is_vector(b) && b->type == GGML_TYPE_I32 &&
               t->type == GGML_TYPE_F32;
    case GGML_OP_SET_ROWS:
        return numeric(a->type) && numeric(t->type) && ggml_is_matrix(a) && ggml_is_matrix(t) && ggml_is_vector(b) &&
               (b->type == GGML_TYPE_I32 || b->type == GGML_TYPE_I64);
    case GGML_OP_CONT:
    case GGML_OP_CPY:
    case GGML_OP_DUP:
        return numeric(a->type) && numeric(t->type);
    case GGML_OP_RMS_NORM:
        return floats && ggml_is_contiguous_rows(a) && ggml_is_contiguous(t);
    case GGML_OP_FLASH_ATTN_EXT: {
        const auto * mask = t->src[3];
        return floats && b && c && b->type == GGML_TYPE_F16 && c->type == GGML_TYPE_F16 && ggml_is_contiguous_rows(b) &&
               ggml_is_contiguous_rows(c) && a->ne[0] <= 512 && a->ne[0] % 32 == 0 && c->ne[0] <= 512 &&
               c->ne[0] % 4 == 0 && b->ne[1] == c->ne[1] && a->ne[2] % c->ne[2] == 0 &&
               (!mask || (fits(mask) && mask->ne[0] >= b->ne[1] && mask->ne[1] >= a->ne[1])) && !t->src[4] &&
               !t->src[5] && !t->src[6] && ggml_get_op_params_f32(t, 1) == 0;
    }
    case GGML_OP_SOFT_MAX:
        return floats && !c && ggml_get_op_params_f32(t, 1) == 0 && ggml_is_contiguous(t) && ggml_is_contiguous(a);
    case GGML_OP_ROPE:
        // The model loader probes frequency weights with n_dims = 0.
        return floats && a->ne[3] == 1 && a->ne[0] % 2 == 0 && t->op_params[1] <= a->ne[0] &&
               (t->op_params[2] == GGML_ROPE_TYPE_NORMAL || t->op_params[2] == GGML_ROPE_TYPE_NEOX) &&
               ggml_get_op_params_f32(t, 7) == 0 && !t->op_params[15] && !t->op_params[3];
    case GGML_OP_UNARY:
        if (ggml_get_unary_op(t) != GGML_UNARY_OP_GELU && ggml_get_unary_op(t) != GGML_UNARY_OP_TANH &&
            ggml_get_unary_op(t) != GGML_UNARY_OP_SILU)
            return false;
        // fall through
    case GGML_OP_SCALE:
        return floats && ggml_is_contiguous(a) && ggml_is_contiguous(t);
    case GGML_OP_GLU:
        if (!b || t->op_params[1] ||
            (ggml_get_glu_op(t) != GGML_GLU_OP_SWIGLU && ggml_get_glu_op(t) != GGML_GLU_OP_GEGLU))
            return false;
        // fall through
    case GGML_OP_MUL:
    case GGML_OP_ADD:
    case GGML_OP_DIV:
        if (floats && b->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_are_same_shape(t, a) && a->ne[3] == 1 &&
            b->ne[3] == 1 && ggml_can_repeat(b, a))
            return true;
        return t->op != GGML_OP_DIV && floats && b->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
               ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_are_same_shape(t, a) &&
               (ggml_is_scalar(b) || b->ne[0] == a->ne[0]) && (ggml_are_same_shape(t, b) || ggml_is_matrix(b));
    default:
        return false;
    }
}

struct Launch {
    Device * dev;
    cl_kernel kernel;
    cl_uint index = 0;
    cl_int error = CL_SUCCESS;

    KernelCall call = {};

    template <typename T> void arg(T value) {
        static_assert(sizeof(T) == 4, "expected 32-bit scalar");
        if (dev->worker) {
            GGML_ASSERT(call.params < 8);
            std::memcpy(&call.values[call.params++], &value, 4);
            return;
        }
        if (!error) error = clSetKernelArg(kernel, index++, sizeof(value), &value);
    }

    // Buffer ID zero denotes scratch in the worker. No device pointer
    // crosses the process boundary.
    void workspace(size_t pos) {
        Layout layout = {};
        layout.off = pos;
        if (dev->worker) {
            call.ids[call.count] = 0;
            call.layouts[call.count++] = layout;
        } else {
            if (!error) error = clSetKernelArg(kernel, index++, sizeof(cl_mem), &dev->scratch);
            if (!error) error = clSetKernelArg(kernel, index++, sizeof(layout), &layout);
        }
    }

    void tensor(const ggml_tensor * t, bool packed = false) { slice(t, 0, t->ne[1], 0, t->ne[2], packed); }

    // Change only the kernel's view. Keep the original strides and buffer.
    void slice(const ggml_tensor * t, uint32_t first1, int n1, uint32_t first2, int n2, bool packed = false) {
        auto * b = t->view_src ? t->view_src->buffer : t->buffer;
        GGML_ASSERT(b && b->buft == &dev->buft);
        auto * p = buffer(b);
        const size_t off = offset(p, t) + first1 * t->nb[1] + first2 * t->nb[2];
        Layout layout{off, t->nb[0], t->nb[1],      t->nb[2], t->nb[3],   int(t->ne[0]),
                      n1,  n2,       int(t->ne[3]), t->type,  int(packed)};
        if (dev->worker) {
            GGML_ASSERT(call.count < 5);
            call.ids[call.count] = p->handle;
            call.layouts[call.count++] = layout;
        } else {
            if (!error) error = dev->prepare(p->mem, layout);
            if (!error) error = clSetKernelArg(kernel, index++, sizeof(cl_mem), &p->mem);
            if (!error) error = clSetKernelArg(kernel, index++, sizeof(layout), &layout);
        }
    }

    cl_int run(size_t x, size_t y = 1, size_t z = 1, size_t lx = 0, size_t ly = 1) {
        size_t global[] = {x, y, z}, local[] = {lx, ly, 1};
        if (dev->worker) {
            std::memcpy(call.global, global, sizeof(global));
            std::memcpy(call.local, local, sizeof(local));
            dev->worker->graph.push_back(call);
            return CL_SUCCESS;
        }
        if (error) return error;
        cl_int err =
            clEnqueueNDRangeKernel(dev->queue, kernel, 3, nullptr, global, lx ? local : nullptr, 0, nullptr, nullptr);
        if (!err && dev->integrated) err = clFinish(dev->queue);
        return err;
    }
};

bool overlaps(const ggml_tensor * a, const ggml_tensor * b) {
    return uintptr_t(a->data) < uintptr_t(b->data) + ggml_nbytes(b) &&
           uintptr_t(b->data) < uintptr_t(a->data) + ggml_nbytes(a);
}

// When RMS normalization feeds only a per-feature multiply, apply its
// weight during the final store. Preserve observable intermediate results.
bool fuse_rms_mul(ggml_cgraph * graph, int index) {
    if (!graph->use_counts || !ggml_can_fuse(graph, index, {GGML_OP_RMS_NORM, GGML_OP_MUL})) return false;
    const ggml_tensor * norm = graph->nodes[index];
    const ggml_tensor * mul = graph->nodes[index + 1];
    const ggml_tensor * x = norm->src[0];
    const ggml_tensor * w = mul->src[1];
    if (mul->src[0] != norm || w == norm || mul->view_src || !ggml_is_contiguous(mul) || !ggml_is_vector(w) ||
        w->ne[0] != norm->ne[0] || !ggml_is_contiguous(w) || w->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32)
        return false;
    // The allocator can recycle a previous input for the output. Only exact
    // in-place normalization has independent reads and writes for each row.
    return !overlaps(mul, w) && (!overlaps(mul, x) || (x->data == mul->data && ggml_is_contiguous(x)));
}

// The residual remains observable. Write it even when the normalization
// can consume the sum directly.
bool fuse_residual(ggml_cgraph * graph, int index) {
    if (index + 2 >= graph->n_nodes || !fuse_rms_mul(graph, index + 1)) return false;
    const auto * add = graph->nodes[index];
    const auto * norm = graph->nodes[index + 1];
    const auto * mul = graph->nodes[index + 2];
    if (norm->src[0] != add || add->view_src || add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add)) return false;
    for (const auto * input : {add->src[0], add->src[1]}) {
        if (input->type != GGML_TYPE_F32 || !ggml_are_same_shape(input, add) || !ggml_is_contiguous(input)) return false;
        if (input->data != mul->data && overlaps(input, mul)) return false;
        if (input->data != add->data && overlaps(input, add)) return false;
    }
    return true;
}

cl_int dispatch(Device * d, ggml_tensor * t, ggml_tensor * mul, bool residual) {
    auto * a = t->src[0];
    auto * b = t->src[1];
    auto * c = t->src[2];
    auto make = [d](const char * name) {
        Launch k{d, d->worker ? nullptr : d->kernels.at(name)};
        if (d->worker) std::snprintf(k.call.name, sizeof(k.call.name), "%s", name);
        return k;
    };
    auto launch = [&](const char * name) {
        auto k = make(name);
        k.tensor(a);
        return k;
    };
    switch (t->op) {
    case GGML_OP_MUL_MAT_ID: {
        // The complete expert bank uses one reversible layout. A group only
        // consumes the expert selected for its token and slot.
        const bool striped = a->type == GGML_TYPE_Q4_0 && !a->view_src && a->nb[1] <= weights_size / 32 &&
                             a->ne[1] % 32 == 0 && ggml_is_contiguous(a) &&
                             a->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                             (b->view_offs | b->nb[1] | b->nb[2]) % 16 == 0;
        auto k = make(striped ? "packed_experts" : "matvec_id");
        k.tensor(a, striped);
        k.tensor(b);
        k.tensor(c);
        k.tensor(t->src[3] ? t->src[3] : b);
        k.tensor(t);
        k.arg(int(t->src[3] != nullptr));
        if (striped) return k.run(t->ne[0], 8 * t->ne[1], t->ne[2], 32, 8);
        return k.run((t->ne[0] + 3) / 4 * 128, t->ne[1], t->ne[2], 128);
    }
    case GGML_OP_MUL_MAT: {
        const size_t m = t->ne[0], n = t->ne[1], batch = t->ne[2] * t->ne[3];
        const bool packed = (a->type == GGML_TYPE_Q4_K || a->type == GGML_TYPE_Q6_K || a->type == GGML_TYPE_Q4_0 ||
                             a->type == GGML_TYPE_Q8_0) &&
                            b->type == GGML_TYPE_F32 && b->nb[0] == sizeof(float);
        const bool q4_0 = a->type == GGML_TYPE_Q4_0;
        const bool q6 = a->type == GGML_TYPE_Q6_K;
        const bool striped = packed && (a->type == GGML_TYPE_Q4_K || q4_0 || q6) && !a->view_src &&
                             a->nb[1] <= weights_size / 32 && batch == 1 && m % 32 == 0 && ggml_is_contiguous(a) &&
                             a->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
        if (striped && n <= 8 && (b->nb[1] | b->view_offs) % 16 == 0) {
            // A wide projection reuses each activation sum across many rows.
            // Leave the first scratch slab free for weight reordering.
            if (n == 1 && a->type == GGML_TYPE_Q4_K && m >= 8192 && a->ne[0] >= 3072) {
                auto sums = make("block_sums");
                sums.tensor(b);
                sums.workspace(weights_size);
                if (auto err = sums.run(a->ne[0] / 32)) return err;
                auto product = make("packed_scaled");
                product.tensor(a, true);
                product.tensor(b);
                product.workspace(weights_size);
                product.tensor(t);
                return product.run(m, 8, 1, 32, 8);
            }
            const bool paired = n > 1 && !q4_0;
            const char * name = q4_0 ? "packed_q4_0" : q6 ? "packed_q6" : "packed_vector";
            if (paired) name = q6 ? "packed_q6_pair" : "packed_vector_pair";
            auto vec = make(name);
            vec.tensor(a, true);
            vec.tensor(b);
            // Spread long rows across more groups when there are too few
            // independent rows to occupy the device. Reuse the slab reduction.
            const uint32_t depth = a->ne[0];
            uint32_t splits = 1;
            const bool narrow = m / 32 <= 3 * d->units;
            const bool split_q4 = depth >= 2 * m && depth >= (narrow ? 4096u : 8192u);
            if (n == 1 && !q4_0 && (q6 ? narrow && depth >= 8192 : split_q4)) {
                const size_t target = 32 * 32 * d->units;
                splits = std::min<size_t>({8, depth / 1024, (target + m - 1) / m, scratch_size / (m * 4)});
            }
            if (splits <= 1) {
                vec.tensor(t);
                return vec.run(m, 8, paired ? (n + 1) / 2 : n, 32, 8);
            }
            vec.workspace(0);
            if (auto err = vec.run(m, 8 * splits, 1, 32, 8)) return err;
            auto sum = make("combine");
            sum.workspace(0);
            sum.tensor(t);
            sum.arg(0);
            sum.arg(uint32_t(m));
            sum.arg(1);
            sum.arg(splits);
            sum.arg(0);
            return sum.run(m);
        }
        // Build the prompt matrix once. Accumulate independent inner-dimension
        // slices, using the same bounded workspace for the next row range.
        // Keep full tiles on the wide path and round only the remainder.
        const uint32_t remainder = n % 128;
        const uint32_t tail = !remainder || remainder > 64 ? 0 : remainder <= 16 ? 16 : remainder <= 32 ? 32 : 64;
        const uint32_t padded = tail ? n - remainder + tail : (n + 127) / 128 * 128;
        const uint32_t depth = a->ne[0];
        if (packed && batch == 1 && n > 8 && n <= 512 && m % 64 == 0 && depth && depth <= 32768 &&
            (a->type == GGML_TYPE_Q4_K || q6 || (q4_0 && striped && depth % 256 == 0)) &&
            (striped || (a->view_offs | a->nb[1]) % 4 == 0) && size_t(padded) * depth * 4 <= prompt_size) {
            auto prep = make("transpose_prompt");
            prep.tensor(b);
            prep.workspace(weights_size);
            prep.arg(padded);
            cl_int err = prep.run(padded, depth, 1, 16, 16);
            // Split the reduction on narrow matrices so enough output tiles
            // run concurrently. Wider layers benefit from fewer partial sums.
            uint32_t chunk = 1024;
            if (m < 4096 && (depth <= 4096 || m % 2048)) chunk = 512;
            if (m <= 1024 && depth < 4096) chunk = 256;
            if (m >= 8192 && depth <= 3072) chunk = depth;
            if (depth % chunk) chunk = depth % 512 == 0 ? 512 : 256;
            const size_t rows = std::min(weights_size / (chunk * 4), result_size / (padded * 4)) / 64 * 64;
            for (uint32_t first = 0; first < m && !err;) {
                const uint32_t height = std::min(m - first, rows);
                const uint32_t limit = rows / height;
                for (uint32_t start = 0; start < depth && !err;) {
                    const uint32_t splits = std::min(limit, (depth - start) / chunk);
                    const uint32_t span = splits * chunk;
                    if (d->fused_q4 && striped && a->type == GGML_TYPE_Q4_K && padded <= 32) {
                        auto mm = make("product_q4");
                        mm.tensor(a, true);
                        mm.workspace(weights_size);
                        mm.workspace(weights_size + prompt_size);
                        mm.arg(height);
                        mm.arg(chunk);
                        mm.arg(padded);
                        mm.arg(start);
                        mm.arg(first);
                        err = mm.run(height / 64 * 16, padded / 4, splits, 16, padded / 4);
                    } else {
                        auto unpack = make(q4_0      ? "expand_q4_0"
                                           : striped ? (q6 ? "expand_q6" : "packed_expand")
                                                     : "expand_k");
                        unpack.tensor(a, striped);
                        unpack.workspace(0);
                        unpack.arg(first);
                        unpack.arg(height);
                        unpack.arg(start);
                        err = striped ? unpack.run(height, span / 256 * 8, 1, 32, 8)
                                      : unpack.run(height / 8 * 256, span / 256, 1, 256);
                        if (err) return err;
                        // Only the final partial tile needs the smaller kernel.
                        auto product = [&](uint32_t col, uint32_t width) {
                            const bool narrow = width < 128;
                            auto mm = make(narrow ? "product_narrow" : "product");
                            mm.workspace(0);
                            mm.workspace(weights_size + col * sizeof(float));
                            mm.workspace(weights_size + prompt_size + col * height * sizeof(float));
                            mm.arg(height);
                            mm.arg(chunk);
                            mm.arg(padded);
                            mm.arg(start);
                            if (narrow) return mm.run(height / 64 * 16, width / 4, splits, 16, width / 4);
                            return mm.run(height / 64 * 8, width / 128 * 16, splits, 8, 16);
                        };
                        if (padded > tail) err = product(0, padded - tail);
                        if (!err && tail) err = product(padded - tail, tail);
                    }
                    if (err) return err;
                    auto combine = make("combine");
                    combine.workspace(weights_size + prompt_size);
                    combine.tensor(t);
                    combine.arg(first);
                    combine.arg(height);
                    combine.arg(padded);
                    combine.arg(splits);
                    combine.arg(int(start > 0));
                    err = combine.run(height, n);
                    start += span;
                }
                first += height;
            }
            return err;
        }
        if (packed && n >= 64 && m % 64 == 0) {
            auto k = launch("matmul_quant");
            k.tensor(b);
            k.tensor(t);
            return k.run(m / 64 * 16, (n + 127) / 128 * 16, batch, 16, 16);
        }
        if (packed && n <= 8 && m % 4 == 0 && (b->nb[1] | b->nb[2] | b->nb[3] | b->view_offs) % 16 == 0 &&
            (a->type != GGML_TYPE_Q4_K || (a->nb[1] | a->nb[2] | a->nb[3] | a->view_offs) % 4 == 0)) {
            auto k = launch(a->type == GGML_TYPE_Q4_K   ? "matvec_q4"
                            : a->type == GGML_TYPE_Q6_K ? "matvec_q6"
                                                        : "matvec_legacy");
            k.tensor(b);
            k.tensor(t);
            return k.run(m * 32, n, batch, 128);
        }
        const bool wide = m >= 16 && n >= 32;
        auto k = launch(wide ? "matmul_wide" : n > 4 ? "matmul" : "matvec");
        k.tensor(b);
        k.tensor(t);
        if (wide) return k.run((m + 31) / 32 * 16, (n + 63) / 64 * 16, batch, 16, 16);
        if (n <= 4) return k.run(m * 128, n, batch, 128);
        return k.run((m + 15) / 16 * 16, (n + 15) / 16 * 16, batch, 16, 16);
    }
    case GGML_OP_ARGSORT: {
        auto k = launch("rank_experts");
        k.tensor(t);
        k.arg(int(t->op_params[0] == GGML_SORT_ORDER_DESC));
        return k.run(ggml_nrows(a) * 256, 1, 1, 256);
    }
    case GGML_OP_SUM_ROWS: {
        auto k = launch("small_sum");
        k.tensor(t);
        return k.run(ggml_nrows(a));
    }
    case GGML_OP_CLAMP: {
        auto k = launch("clip_values");
        k.tensor(t);
        k.arg(ggml_get_op_params_f32(t, 0));
        k.arg(ggml_get_op_params_f32(t, 1));
        return k.run(ggml_nelements(t));
    }
    case GGML_OP_GET_ROWS:
        if (a->type == GGML_TYPE_F32 && a->ne[0] == 1 && a->ne[3] == 1) {
            auto k = launch("fetch_probs");
            k.tensor(b);
            k.tensor(t);
            return k.run(b->ne[0], b->ne[1]);
        }
        // fall through
    case GGML_OP_SET_ROWS: {
        auto k = launch("rows");
        k.tensor(b);
        k.tensor(t);
        k.arg(int(t->op == GGML_OP_SET_ROWS));
        k.arg(int(b->type == GGML_TYPE_I64));
        return k.run(a->ne[0] * b->ne[0]);
    }
    case GGML_OP_CPY:
    case GGML_OP_CONT:
    case GGML_OP_DUP: {
        auto k = launch("copy_tensor");
        k.tensor(t);
        return k.run(ggml_nelements(t));
    }
    case GGML_OP_RMS_NORM: {
        if (residual) {
            auto k = make("residual_rms");
            k.tensor(a->src[0]);
            k.tensor(a->src[1]);
            k.tensor(mul->src[1]);
            k.tensor(a);
            k.tensor(mul);
            k.arg(ggml_get_op_params_f32(t, 0));
            return k.run(128 * ggml_nrows(t), 1, 1, 128);
        }
        auto k = launch("rms");
        k.tensor(mul ? mul->src[1] : a);
        k.tensor(mul ? mul : t);
        k.arg(ggml_get_op_params_f32(t, 0));
        k.arg(int(mul != nullptr));
        return k.run(128 * ggml_nrows(t), 1, 1, 128);
    }
    case GGML_OP_FLASH_ATTN_EXT: {
        const uint32_t keys = b->ne[1], dim = a->ne[0], heads = a->ne[2], kvheads = b->ne[2], queries = a->ne[1];
        const uint32_t pad = (queries + 63) / 64 * 64;
        // One K/V head and its query heads form an independent attention problem.
        // Batch as many groups as fit, then slice queries if a group is too large.
        const uint32_t ratio = heads / kvheads;
        const size_t capacity = scratch_size / sizeof(float);
        const size_t kv_size = 2ull * dim * keys;
        const size_t row_size = size_t(ratio) * (keys + dim);
        const bool matrix = a->ne[3] == 1 && queries >= 16 && keys % 64 == 0 && dim % 64 == 0 &&
                            dim == c->ne[0] && kvheads == c->ne[2] && t->src[3] && kv_size + 64 * row_size <= capacity;
        // Avoid materializing a score matrix for small query batches. Prefer
        // the wide products on aligned, full tiles when the workspace fits.
        const bool tiled = dim == 64 ? d->flash64 : dim == 128 && d->flash128;
        const bool small = dim == 64 ? queries >= 8 && queries <= 16
                                     : queries >= 12 && queries < 16 && keys >= 512;
        if (tiled && dim == c->ne[0] && heads * ((queries + 15) / 16) >= d->units && keys >= 128 &&
            (small || (!matrix && queries >= 16))) {
            auto tile = launch(dim == 64 ? "flash_64" : "flash_128");
            tile.tensor(b);
            tile.tensor(c);
            tile.tensor(t->src[3] ? t->src[3] : a);
            tile.tensor(t);
            tile.arg(ggml_get_op_params_f32(t, 0));
            tile.arg(ggml_get_op_params_f32(t, 2));
            tile.arg(int(t->src[3] != nullptr));
            return tile.run(128 * ((queries + 15) / 16), heads, a->ne[3], 128);
        }
        if (matrix) {
            const uint32_t tile = std::min<size_t>(pad, (capacity - kv_size) / row_size / 64 * 64);
            const uint32_t groups = capacity / (kv_size + row_size * tile);
            for (uint32_t kv = 0; kv < kvheads; kv += groups) {
                const uint32_t count = std::min(groups, kvheads - kv);
                const uint32_t first_head = kv * ratio, nheads = count * ratio;
                for (uint32_t q = 0; q < queries; q += tile) {
                    const uint32_t rows = std::min(tile, queries - q);
                    const uint32_t width = (rows + 63) / 64 * 64;
                    const uint32_t scores = count * kv_size + nheads * dim * width;

                    // The K/V planes stay in scratch for all query tiles of this group.
                    auto prep = make("prepare_attention");
                    prep.slice(a, q, rows, first_head, nheads);
                    prep.slice(b, 0, keys, kv, count);
                    prep.slice(c, 0, keys, kv, count);
                    prep.workspace(0);
                    prep.arg(width);
                    prep.arg(int(q != 0));
                    auto err = prep.run(q ? width : std::max(keys, width), dim, nheads + (q ? 0 : count), 16, 16);
                    if (err) return err;

                    auto stage = [&](bool score) {
                        auto mm = make("attention_product");
                        mm.workspace(0);
                        if (score) {
                            mm.workspace(0);
                        } else {
                            // The output interleaves heads within each token.
                            mm.slice(t, first_head, nheads, q, rows);
                        }
                        mm.arg(keys);
                        mm.arg(dim);
                        mm.arg(nheads);
                        mm.arg(count);
                        mm.arg(width);
                        mm.arg(scores);
                        mm.arg(int(score));
                        return mm.run((score ? keys : dim) / 64 * 16, width / 64 * 8, nheads, 16, 8);
                    };
                    err = stage(true);
                    if (err) return err;
                    auto soft = make("normalize_attention");
                    soft.tensor(t->src[3]);
                    soft.workspace(0);
                    soft.arg(keys);
                    soft.arg(rows);
                    soft.arg(width);
                    soft.arg(scores);
                    soft.arg(ggml_get_op_params_f32(t, 0));
                    soft.arg(ggml_get_op_params_f32(t, 2));
                    soft.arg(first_head);
                    soft.arg(q);
                    err = soft.run(128 * width, nheads, 1, 128);
                    if (err) return err;
                    err = stage(false);
                    if (err) return err;
                }
            }
            return CL_SUCCESS;
        }
        if (a->ne[3] == 1 && queries < 16 && keys % 32 == 0 && dim == c->ne[0] && (dim == 64 || dim == 128) &&
            4ull * (keys / 32) * (dim + 2) * heads * queries <= scratch_size) {
            auto part = launch("partial_attention");
            part.tensor(b);
            part.tensor(c);
            part.tensor(t->src[3] ? t->src[3] : a);
            part.workspace(0);
            part.arg(ggml_get_op_params_f32(t, 0));
            part.arg(ggml_get_op_params_f32(t, 2));
            part.arg(int(t->src[3] != nullptr));
            auto err = part.run(128 * (keys / 32), heads, queries, 128);
            if (err) return err;
            auto merge = make("merge_attention");
            merge.workspace(0);
            merge.tensor(t);
            merge.arg(keys / 32);
            return merge.run(dim * heads * queries, 1, 1, dim);
        }
        auto k = launch("attention");
        k.tensor(b);
        k.tensor(c);
        k.tensor(t->src[3] ? t->src[3] : a);
        k.tensor(t);
        k.arg(ggml_get_op_params_f32(t, 0));
        k.arg(ggml_get_op_params_f32(t, 2));
        k.arg(int(t->src[3] != nullptr));
        return k.run(128 * a->ne[2], a->ne[1], a->ne[3], 128);
    }
    case GGML_OP_SOFT_MAX: {
        auto k = launch("softmax");
        k.tensor(b ? b : a);
        k.tensor(t);
        k.arg(ggml_get_op_params_f32(t, 0));
        k.arg(int(b != nullptr));
        return k.run(128 * ggml_nrows(t), 1, 1, 128);
    }
    case GGML_OP_ROPE: {
        if (t->op_params[1] == 0) {
            auto copy = launch("copy_tensor");
            copy.tensor(t);
            return copy.run(ggml_nelements(t));
        }
        auto k = launch("rope");
        k.tensor(b);
        k.tensor(c ? c : a);
        k.tensor(t);
        k.arg(int(c != nullptr));
        k.arg(t->op_params[2]);
        for (int i : {5, 6, 8}) k.arg(ggml_get_op_params_f32(t, i));
        k.arg(t->op_params[1]);
        return k.run(ggml_nelements(a) / 2);
    }
    case GGML_OP_UNARY:
    case GGML_OP_SCALE:
    case GGML_OP_GLU:
    case GGML_OP_ADD:
    case GGML_OP_DIV:
    case GGML_OP_MUL: {
        if (b &&
            (t->op == GGML_OP_DIV || !ggml_is_contiguous(a) || !ggml_is_contiguous(b) ||
             (!ggml_are_same_shape(a, b) && !(ggml_is_matrix(b) && (ggml_is_scalar(b) || b->ne[0] == a->ne[0]))))) {
            auto k = launch("expert_binary");
            k.tensor(b);
            k.tensor(t);
            k.arg(t->op == GGML_OP_ADD                       ? 0
                  : t->op == GGML_OP_MUL                     ? 1
                  : t->op == GGML_OP_DIV                     ? 2
                  : ggml_get_glu_op(t) == GGML_GLU_OP_SWIGLU ? 3
                                                             : 4);
            return k.run(ggml_nelements(t));
        }
        auto k = launch("pointwise");
        k.tensor(b ? b : a);
        k.tensor(t);
        if (t->op == GGML_OP_UNARY) {
            k.arg(ggml_get_unary_op(t) == GGML_UNARY_OP_TANH ? 5 : ggml_get_unary_op(t) == GGML_UNARY_OP_GELU ? 6 : 7);
        } else {
            k.arg(t->op == GGML_OP_ADD                       ? 0
                  : t->op == GGML_OP_MUL                     ? 1
                  : t->op == GGML_OP_SCALE                   ? 3
                  : ggml_get_glu_op(t) == GGML_GLU_OP_SWIGLU ? 2
                                                             : 4);
        }
        k.arg(ggml_get_op_params_f32(t, 0));
        k.arg(ggml_get_op_params_f32(t, 1));
        return k.run(ggml_nelements(t));
    }
    default:
        return CL_INVALID_OPERATION;
    }
}

ggml_status compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto * d = static_cast<Device *>(backend->context);
    std::lock_guard<std::mutex> guard(d->lock);
    if (d->worker) d->worker->graph.clear();
    // Successive prompt microbatches can overlap. A single-token decode
    // has to read the result before the next token is available.
    bool prompt = false;
    for (int i = 0; i < graph->n_nodes; ++i) {
        auto * t = graph->nodes[i];
        if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE) || ggml_op_is_empty(t->op) || ggml_is_empty(t)) continue;
        if ((t->op == GGML_OP_MUL_MAT && t->ne[1] > 1) ||
            (t->op == GGML_OP_MUL_MAT_ID && t->ne[2] > 1)) prompt = true;
        ggml_tensor * mul = nullptr;
        bool residual = false;
        if (t->op == GGML_OP_ADD && fuse_residual(graph, i)) {
            auto * norm = graph->nodes[i + 1];
            mul = graph->nodes[i + 2];
            i += 2;
            t = norm;
            residual = true;
        } else if (t->op == GGML_OP_RMS_NORM && fuse_rms_mul(graph, i)) {
            mul = graph->nodes[++i];
        }
        auto err = supported(backend->device, t) ? dispatch(d, t, mul, residual) : CL_INVALID_OPERATION;
        if (err != CL_SUCCESS) {
            GGML_LOG_ERROR("%s: %s (%s) failed: %d\n", d->name.c_str(), ggml_op_desc(t), t->name, err);
            if (d->queue) clFinish(d->queue);
            return GGML_STATUS_FAILED;
        }
    }
    cl_int err;
    if (auto * w = d->worker.get()) {
        const auto op = prompt ? Command::graph_async : Command::graph;
        err = w->request({op, 0, w->graph.size() * sizeof(KernelCall)}, w->graph.data());
    } else {
        err = prompt ? clFlush(d->queue) : d->sync();
    }
    d->pending = prompt;
    if (err) GGML_LOG_ERROR("%s: graph failed: %d\n", d->name.c_str(), err);
    return err ? GGML_STATUS_FAILED : GGML_STATUS_SUCCESS;
}

ggml_guid guid = {0x9a, 0x54, 0xb3, 0x2e, 0xd3, 0xd5, 0x42, 0xda, 0x8e, 0xfc, 0x52, 0x98, 0x31, 0x71, 0x11, 0x54};

// The scheduler can prefetch inputs from an earlier split and run a CPU
// branch while the in-order queue computes the independent GPU branch.
void synchronize(ggml_backend_t backend) {
    auto * d = static_cast<Device *>(backend->context);
    std::lock_guard<std::mutex> guard(d->lock);
    // Staged writes own their data and precede every consumer on this queue.
    if (!d->pending) return;
    check_io(d->worker ? d->worker->request({Command::sync, 0}) : d->sync());
    d->pending = false;
}

void read_async(ggml_backend_t backend, const ggml_tensor * t, void * dst, size_t pos, size_t n) {
    auto * d = static_cast<Device *>(backend->context);
    if (d->worker) {
        // The worker owns the staging area only until the next request.
        ggml_backend_tensor_get(t, dst, pos, n);
        return;
    }
    auto * p = buffer(t->view_src ? t->view_src->buffer : t->buffer);
    std::lock_guard<std::mutex> guard(d->lock);
    check_io(d->plain(p->mem));
    check_io(clEnqueueReadBuffer(d->queue, p->mem, CL_FALSE, offset(p, t) + pos, n, dst, 0, nullptr, nullptr));
    d->pending = true;
}

void record_event(ggml_backend_t backend, ggml_backend_event_t event) {
    auto * d = static_cast<Device *>(backend->context);
    GGML_ASSERT(event->device == backend->device);
    if (d->worker) {
        synchronize(backend);
        return;
    }
    std::lock_guard<std::mutex> guard(d->lock);
    if (event->context) clReleaseEvent(static_cast<cl_event>(event->context));
    cl_event marker;
    check_io(clEnqueueMarkerWithWaitList(d->queue, 0, nullptr, &marker));
    event->context = marker;
    check_io(clFlush(d->queue));
}

ggml_backend_t init(ggml_backend_dev_t dev, const char *) {
    ggml_backend_i iface = {};
    iface.get_name = [](ggml_backend_t backend) { return ggml_backend_dev_name(backend->device); };
    iface.free = [](ggml_backend_t backend) {
        synchronize(backend);
        delete backend;
    };
    iface.synchronize = synchronize;
    iface.get_tensor_async = read_async;
    iface.event_record = record_event;
    iface.event_wait = [](ggml_backend_t backend, ggml_backend_event_t event) {
        if (backend->device != event->device) ggml_backend_event_synchronize(event);
    };
    iface.graph_compute = compute;
    return new ggml_backend{&guid, iface, dev, dev->context};
}

Device * device(ggml_backend_dev_t dev) { return static_cast<Device *>(dev->context); }

void register_device(Device * d, ggml_backend_reg_t reg) {
    d->budget -= scratch_size;
    ggml_backend_buffer_type_i bi = {};
    bi.get_name = [](ggml_backend_buffer_type_t b) { return device(b->device)->name.c_str(); };
    bi.alloc_buffer = allocate;
    bi.get_alignment = [](ggml_backend_buffer_type_t) -> size_t { return 128; };
    // Large arenas can crash the Mavericks NVIDIA driver in gldLoadBuffer.
    bi.get_max_size = [](ggml_backend_buffer_type_t b) { return std::min(device(b->device)->limit, size_t(32) << 20); };
    bi.is_host = [](ggml_backend_buffer_type_t) { return false; };
    d->buft = {bi, &d->dev, d};

    ggml_backend_device_i di = {};
    di.get_name = [](ggml_backend_dev_t dev) { return device(dev)->name.c_str(); };
    di.get_description = [](ggml_backend_dev_t dev) -> const char * { return device(dev)->description; };
    di.get_type = [](ggml_backend_dev_t dev) {
        return device(dev)->integrated ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
    };
    di.get_memory = [](ggml_backend_dev_t dev, size_t * available, size_t * total) {
        *total = device(dev)->memory;
        *available = device(dev)->budget - device(dev)->allocated.load();
    };
    di.get_props = [](ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
        *props = {};
        props->name = dev->iface.get_name(dev);
        props->description = dev->iface.get_description(dev);
        props->type = dev->iface.get_type(dev);
        dev->iface.get_memory(dev, &props->memory_free, &props->memory_total);
    };
    di.event_new = [](ggml_backend_dev_t dev) { return new ggml_backend_event{dev, nullptr}; };
    di.event_free = [](ggml_backend_dev_t, ggml_backend_event_t event) {
        if (event->context) clReleaseEvent(static_cast<cl_event>(event->context));
        delete event;
    };
    di.event_synchronize = [](ggml_backend_dev_t, ggml_backend_event_t event) {
        if (event->context) {
            auto marker = static_cast<cl_event>(event->context);
            check_io(wait_event(marker));
        }
    };
    di.init_backend = init;
    di.get_buffer_type = [](ggml_backend_dev_t dev) { return &device(dev)->buft; };
    di.supports_op = supported;
    di.supports_buft = [](ggml_backend_dev_t dev, ggml_backend_buffer_type_t b) { return b == &device(dev)->buft; };
    d->dev = {di, reg, d};
}

using Devices = std::vector<std::unique_ptr<Device>>;
Devices & devices(ggml_backend_reg_t reg) {
    static Devices list = [reg]() {
        Devices result;
        if (std::getenv("GGML_OPENCL_DISABLE")) return result;
        cl_uint count = 0;
        if (clGetDeviceIDs(nullptr, CL_DEVICE_TYPE_GPU, 0, nullptr, &count) != CL_SUCCESS || !count) return result;
        std::vector<cl_device_id> ids(count);
        if (clGetDeviceIDs(nullptr, CL_DEVICE_TYPE_GPU, count, ids.data(), nullptr) != CL_SUCCESS) return result;
        for (unsigned ordinal = 0; ordinal < count; ++ordinal) {
            const auto id = ids[ordinal];
            std::unique_ptr<Device> d(new Device);
            d->id = id;
            d->name = "OpenCL" + std::to_string(ordinal);
            char vendor[256] = {};
            clGetDeviceInfo(id, CL_DEVICE_VENDOR, sizeof(vendor), vendor, nullptr);
            cl_bool shared = CL_FALSE;
            size_t group = 0;
            clGetDeviceInfo(id, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(d->units), &d->units, nullptr);
            clGetDeviceInfo(id, CL_DEVICE_NAME, sizeof(d->description), d->description, nullptr);
            clGetDeviceInfo(id, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(d->memory), &d->memory, nullptr);
            clGetDeviceInfo(id, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(d->limit), &d->limit, nullptr);
            clGetDeviceInfo(id, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(shared), &shared, nullptr);
            clGetDeviceInfo(id, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(group), &group, nullptr);
            d->integrated = shared == CL_TRUE;
            // Mavericks NVIDIA can crash on first use of an oversubscribed buffer
            // even when clCreateBuffer succeeded. Bound both auto-fit and explicit -ngl.
            const bool nvidia = std::strstr(vendor, "NVIDIA") != nullptr;
            d->budget = d->memory - d->memory / 8;
            if (nvidia) d->budget = std::min(d->budget, size_t(2560) << 20);
            if (d->limit < scratch_size || d->budget <= scratch_size || group < 256 || !d->initialize()) {
                GGML_LOG_WARN("OpenCL: skipping %s\n", d->description);
                continue;
            }
            if (nvidia && d->memory >= (size_t(4) << 30) && !std::getenv("GGML_OPENCL_SINGLE_PROCESS")) {
                // Split the physical card once. Upstream places whole layers on
                // each logical device, keeping activations local within a layer.
                std::unique_ptr<Device> extra(new Device);
                extra->ordinal = ordinal;
                extra->units = d->units;
                extra->flash64 = d->flash64;
                extra->flash128 = d->flash128;
                extra->fused_q4 = d->fused_q4;
                extra->name = d->name + "b";
                std::snprintf(extra->description, sizeof(extra->description), "%.990s (second partition)",
                              d->description);
                extra->worker.reset(new Worker);
                extra->limit = d->limit;
                extra->memory = d->memory / 2;
                d->memory -= extra->memory;
                extra->budget = d->budget = std::min(size_t(2560) << 20, extra->memory * 5 / 6);
                register_device(d.get(), reg);
                result.push_back(std::move(d));
                d = std::move(extra);
            }
            register_device(d.get(), reg);
            result.push_back(std::move(d));
        }
        return result;
    }();
    return list;
}
} // namespace

ggml_backend_reg_t ggml_backend_opencl_reg(void) {
    static ggml_backend_reg reg = [] {
        ggml_backend_reg_i iface = {};
        iface.get_name = [](ggml_backend_reg_t) { return "OpenCL"; };
        iface.get_device_count = [](ggml_backend_reg_t r) { return devices(r).size(); };
        iface.get_device = [](ggml_backend_reg_t r, size_t i) { return &devices(r).at(i)->dev; };
        return ggml_backend_reg{GGML_BACKEND_API_VERSION, iface, nullptr};
    }();
    return &reg;
}

ggml_backend_t ggml_backend_opencl_init(void) {
    auto & list = devices(ggml_backend_opencl_reg());
    return list.empty() ? nullptr : init(&list.front()->dev, nullptr);
}

bool ggml_backend_is_opencl(ggml_backend_t backend) { return backend && ggml_guid_matches(backend->guid, &guid); }

ggml_backend_buffer_type_t ggml_backend_opencl_buffer_type(void) {
    auto & list = devices(ggml_backend_opencl_reg());
    return list.empty() ? nullptr : &list.front()->buft;
}

ggml_backend_buffer_type_t ggml_backend_opencl_host_buffer_type(void) { return ggml_backend_cpu_buffer_type(); }
