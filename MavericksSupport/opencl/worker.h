// One Mavericks NVIDIA process can run out of GPU address space while VRAM
// is still free. Pass whole layer groups to another instance of this binary.
#include <crt_externs.h>
#include <mach-o/dyld.h>
#include <spawn.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <cerrno>

namespace {
struct Layout {
    cl_ulong off, s0, s1, s2, s3;
    cl_int n0, n1, n2, n3, type, interleaved;
};
static_assert(sizeof(Layout) == 64, "OpenCL layout mismatch");

struct KernelCall {
    char name[24];
    unsigned count, params;
    unsigned ids[5];
    Layout layouts[5];
    uint32_t values[8];
    size_t global[3], local[3];
};

enum class Command { init, alloc, release, write, read, clear, graph, graph_async, sync };
struct Request {
    Command op;
    unsigned id;
    size_t size = 0;
    size_t offset = 0;
};

bool transfer(int fd, void * data, size_t bytes, bool send) {
    auto * p = static_cast<char *>(data);
    while (bytes) {
        ssize_t n = send ? ::write(fd, p, bytes) : ::read(fd, p, bytes);
        if (n == -1 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n;
        bytes -= n;
    }
    return true;
}

// A private, immediately unlinked mapping carries tensors and small graphs.
// The socket serializes access. Neither side reuses it before the GPU finishes.
constexpr size_t staging_size = 8u << 20;

void * map_staging(int fd) { return mmap(nullptr, staging_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0); }

int create_staging() {
    char name[32];
    std::snprintf(name, sizeof(name), "/ggml-%08x%08x", arc4random(), arc4random());
    int fd = shm_open(name, O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0) return -1;
    if (shm_unlink(name) || ftruncate(fd, staging_size)) {
        close(fd);
        return -1;
    }
    return fd;
}

// No listening socket. Only the spawned process inherits the other endpoint.
struct Worker {
    void * staging = MAP_FAILED;
    int fd = -1;
    pid_t pid = -1;
    unsigned next_id = 1;
    std::vector<KernelCall> graph;

    ~Worker() {
        if (fd >= 0) close(fd);
        if (staging != MAP_FAILED) munmap(staging, staging_size);
        if (pid > 0)
            while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {
            }
    }

    cl_int request(Request r, const void * data = nullptr, void * dst = nullptr) {
        cl_int status;
        if (data && r.size <= staging_size) std::memcpy(staging, data, r.size);
        if (!transfer(fd, &r, sizeof(r), true) ||
            (data && r.size > staging_size && !transfer(fd, const_cast<void *>(data), r.size, true)) ||
            !transfer(fd, &status, sizeof(status), false))
            return CL_DEVICE_NOT_AVAILABLE;
        if (!status && dst) std::memcpy(dst, staging, r.size);
        return status;
    }

    bool start(unsigned index) {
        if (fd >= 0) return true;
        char path[PATH_MAX];
        uint32_t length = sizeof(path);
        if (_NSGetExecutablePath(path, &length)) return false;
        int sockets[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sockets)) return false;
        fcntl(sockets[0], F_SETFD, FD_CLOEXEC);
        fcntl(sockets[1], F_SETFD, FD_CLOEXEC);
        int shared = create_staging();
        if (shared < 0 || (staging = map_staging(shared)) == MAP_FAILED) {
            if (shared >= 0) close(shared);
            close(sockets[0]);
            close(sockets[1]);
            return false;
        }
        int one = 1;
        setsockopt(sockets[0], SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
        posix_spawn_file_actions_t actions;
        posix_spawnattr_t attr;
        posix_spawn_file_actions_init(&actions);
        posix_spawnattr_init(&attr);
        char role[] = "--mavericks-opencl-worker";
        char * argv[] = {path, role, nullptr};
        const bool ok = !posix_spawnattr_setflags(&attr, POSIX_SPAWN_CLOEXEC_DEFAULT | POSIX_SPAWN_SETPGROUP) &&
                        !posix_spawnattr_setpgroup(&attr, 0) &&
                        !posix_spawn_file_actions_adddup2(&actions, sockets[1], 3) &&
                        !posix_spawn_file_actions_adddup2(&actions, shared, 4) &&
                        !posix_spawn_file_actions_addinherit_np(&actions, STDERR_FILENO) &&
                        !posix_spawn(&pid, path, &actions, &attr, argv, *_NSGetEnviron());
        posix_spawn_file_actions_destroy(&actions);
        posix_spawnattr_destroy(&attr);
        close(sockets[1]);
        close(shared);
        if (!ok) {
            pid = -1;
            close(sockets[0]);
            return false;
        }
        fd = sockets[0];
        return request({Command::init, index}) == CL_SUCCESS;
    }
};

struct Device;
cl_int wait_queue(cl_command_queue queue);
} // namespace
