// Included after Device and wait_queue. Requests contain buffer indices,
// scalar arguments and byte layouts. OpenCL handles stay in this process.
class Executor {
    Device dev;
    std::map<unsigned, cl_mem> memory;
    void * staging = MAP_FAILED;
    std::vector<KernelCall> calls;

    cl_int run(const KernelCall & call) {
        auto it = dev.kernels.find(call.name);
        if (it == dev.kernels.end() || call.count > 5 || call.params > 8) return CL_INVALID_VALUE;
        auto k = it->second;
        unsigned slot = 0;
        for (unsigned i = 0; i < call.count; ++i) {
            auto entry = memory.find(call.ids[i]);
            if (entry == memory.end()) return CL_INVALID_MEM_OBJECT;
            if (call.ids[i]) {
                auto e = dev.prepare(entry->second, call.layouts[i]);
                if (e) return e;
            }
            cl_int err = clSetKernelArg(k, slot++, sizeof(cl_mem), &entry->second);
            if (err) return err;
            err = clSetKernelArg(k, slot++, sizeof(Layout), &call.layouts[i]);
            if (err) return err;
        }
        for (unsigned i = 0; i < call.params; ++i) {
            auto err = clSetKernelArg(k, slot++, 4, &call.values[i]);
            if (err) return err;
        }
        return clEnqueueNDRangeKernel(dev.queue, k, 3, nullptr, call.global, call.local[0] ? call.local : nullptr, 0,
                                      nullptr, nullptr);
    }

    cl_int execute(const Request & r) {
        cl_int err;
        if (r.op == Command::init) {
            cl_uint count;
            if (dev.context || clGetDeviceIDs(nullptr, CL_DEVICE_TYPE_GPU, 0, nullptr, &count) || r.id >= count)
                return CL_INVALID_DEVICE;
            std::vector<cl_device_id> ids(count);
            err = clGetDeviceIDs(nullptr, CL_DEVICE_TYPE_GPU, count, ids.data(), nullptr);
            if (err) return err;
            dev.id = ids[r.id];
            if (!dev.initialize()) return CL_DEVICE_NOT_AVAILABLE;
            clRetainMemObject(dev.scratch);
            memory.emplace(0, dev.scratch);
            return CL_SUCCESS;
        }
        if (!dev.queue) return CL_INVALID_COMMAND_QUEUE;
        if (r.op == Command::sync) return dev.sync();
        if (r.op == Command::graph || r.op == Command::graph_async) {
            if (r.size % sizeof(KernelCall)) return CL_INVALID_VALUE;
            calls.resize(r.size / sizeof(KernelCall));
            if (r.size <= staging_size) {
                if (r.size) std::memcpy(calls.data(), staging, r.size);
            } else if (!transfer(3, calls.data(), r.size, false))
                return CL_INVALID_VALUE;
            for (auto & call : calls) {
                call.name[sizeof(call.name) - 1] = 0;
                err = run(call);
                if (err) return err;
            }
            return r.op == Command::graph_async ? clFlush(dev.queue) : dev.sync();
        }
        if (r.op == Command::alloc) {
            auto mem = clCreateBuffer(dev.context, CL_MEM_READ_WRITE, r.size, nullptr, &err);
            if (!err) memory.emplace(r.id, mem);
            return err;
        }
        auto it = memory.find(r.id);
        if (it == memory.end()) return CL_INVALID_MEM_OBJECT;
        auto mem = it->second;
        switch (r.op) {
        case Command::release:
            dev.interleaved.erase(mem);
            memory.erase(it);
            return clReleaseMemObject(mem);
        case Command::write:
            if (r.size > staging_size) return CL_INVALID_VALUE;
            return dev.write(mem, r.offset, r.size, staging);
        case Command::read:
            if (auto e = dev.plain(mem)) return e;
            if (r.size > staging_size) return CL_INVALID_VALUE;
            err = clEnqueueReadBuffer(dev.queue, mem, CL_FALSE, r.offset, r.size, staging, 0, nullptr, nullptr);
            break;
        case Command::clear: {
            dev.interleaved.erase(mem);
            uint8_t value = r.offset;
            err = clEnqueueFillBuffer(dev.queue, mem, &value, 1, 0, r.size, 0, nullptr, nullptr);
            break;
        }
        default:
            return CL_INVALID_OPERATION;
        }
        return err ? err : dev.sync();
    }

  public:
    void serve() {
        staging = map_staging(4);
        if (staging == MAP_FAILED) return;
        close(4);
        Request r;
        while (transfer(3, &r, sizeof(r), false)) {
            cl_int status = execute(r);
            if (!transfer(3, &status, sizeof(status), true)) break;
        }
        munmap(staging, staging_size);
        for (auto & item : memory) clReleaseMemObject(item.second);
    }
};

__attribute__((constructor)) static void mavericks_worker_main() {
    if (*_NSGetArgc() != 2 || std::strcmp((*_NSGetArgv())[1], "--mavericks-opencl-worker")) return;
    int type;
    socklen_t size = sizeof(type);
    if (getsockopt(3, SOL_SOCKET, SO_TYPE, &type, &size) || type != SOCK_STREAM) _exit(1);
    Executor().serve();
    _exit(0);
}
