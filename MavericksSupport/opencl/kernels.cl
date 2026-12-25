// OpenCL 1.2. Half values are storage only. Tensor offsets and strides are bytes.
typedef struct {
    ulong off, s0, s1, s2, s3;
    int n0, n1, n2, n3, type, interleaved;
} Layout;

#define INPUT(name) __global const uchar *name, Layout name##t
#define OUTPUT __global uchar *out, Layout ot
#define F32(p) (*(__global float *)(p))
#define READ(p) (*(__global const float *)(p))

static inline float fp16(__global const uchar * p) { return vload_half(0, (__global const half *)p); }

static inline float load(__global const uchar * p, int type) { return type == 1 ? fp16(p) : READ(p); }

static inline void store(__global uchar * p, int type, float value) {
    if (type == 1)
        vstore_half_rte(value, 0, (__global half *)p);
    else
        F32(p) = value;
}

static inline ulong offset(Layout t, int x, int y, int z, int w) {
    return t.off + x * t.s0 + y * t.s1 + z * t.s2 + w * t.s3;
}

static inline ulong linear(Layout t, ulong i) {
    int x = i % t.n0;
    i /= t.n0;
    int y = i % t.n1;
    i /= t.n1;
    return offset(t, x, y, i % t.n2, i / t.n2);
}

// Match the packed GGUF block layouts in ggml-common.h.
static inline float weight(__global const uchar * p, Layout t, int k) {
    if (t.type <= 1) return load(p + k * t.s0, t.type);
    if (t.type == 8) {
        p += (k / 32) * 34;
        return fp16(p) * (char)p[2 + k % 32];
    }
    if (t.type == 2) {
        p += (k / 32) * 18;
        return fp16(p) * (((p[2 + k % 16] >> (4 * ((k / 16) & 1))) & 15) - 8);
    }
    p += (k / 256) * t.s0;
    int i = k % 256, j = i / 32;
    if (t.type == 14) {
        int lo = (p[(i / 128) * 64 + i % 64] >> (4 * ((i / 64) & 1))) & 15;
        int hi = (p[128 + (i / 128) * 32 + i % 32] >> (2 * (j % 4))) & 3;
        return fp16(p + 208) * (char)p[192 + i / 16] * (lo + 16 * hi - 32);
    }
    __global const uchar * s = p + 4;
    int scale = j < 4 ? s[j] & 63 : (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
    int minval = j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    int q = (p[(t.type == 13 ? 48 : 16) + (j / 2) * 32 + i % 32] >> (4 * (j & 1))) & 15;
    if (t.type == 13) q |= ((p[16 + i % 32] >> j) & 1) << 4;
    return fp16(p) * scale * q - fp16(p + 2) * minval;
}

#define BATCH                                                                                                          \
    int z = get_global_id(2) % bt.n2, w = get_global_id(2) / bt.n2;                                                    \
    a += offset(at, 0, 0, z / (bt.n2 / at.n2), w / (bt.n3 / at.n3));                                                   \
    b += offset(bt, 0, 0, z, w);                                                                                       \
    out += offset(ot, 0, 0, z, w)

__kernel void matvec(INPUT(a), INPUT(b), OUTPUT) {
    BATCH;
    int row = get_group_id(0), col = get_global_id(1), lane = get_local_id(0);
    a += row * at.s1;
    b += col * bt.s1;
    float sum = 0;
    for (int k = lane; k < at.n0; k += 128) sum = fma(weight(a, at, k), load(b + k * bt.s0, bt.type), sum);
    __local float partial[128];
    partial[lane] = sum;
    for (int step = 64; step; step >>= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < step) partial[lane] += partial[lane + step];
    }
    if (!lane) F32(out + row * ot.s0 + col * ot.s1) = partial[0];
}

// Adapted from NeMo-Speech.cpp MavericksSupport/opencl/kernels.cl (Apache-2.0).
__kernel void matmul(INPUT(a), INPUT(b), OUTPUT) {
    BATCH;
    int x = get_local_id(0), y = get_local_id(1);
    int row0 = get_group_id(0) * 16, col = get_global_id(1);
    __local float aa[16][17], bb[16][16];
    float sum = 0;
    for (int start = 0; start < at.n0; start += 16) {
        int k = start + x;
        aa[y][x] = row0 + y < at.n1 && k < at.n0 ? weight(a + (row0 + y) * at.s1, at, k) : 0;
        bb[y][x] = col < bt.n1 && k < at.n0 ? load(b + col * bt.s1 + k * bt.s0, bt.type) : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int j = 0; j < 16; ++j) sum = fma(aa[x][j], bb[y][j], sum);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row0 + x < at.n1 && col < bt.n1) F32(out + (row0 + x) * ot.s0 + col * ot.s1) = sum;
}

__kernel void pointwise(INPUT(a), INPUT(b), OUTPUT, int op, float scale, float bias) {
    ulong i = get_global_id(0);
    float x = READ(a + at.off + 4 * i);
    float y = READ(b + bt.off + 4 * (i % ((ulong)bt.n0 * bt.n1 * bt.n2 * bt.n3)));
    if (op == 6 || op == 7) y = 1;
    float v = op == 5                ? tanh(x)
              : op == 0              ? x + y
              : op == 1              ? x * y
              : (op == 2 || op == 7) ? x * y / (1.0f + exp(-x))
              : op == 3              ? x * scale + bias
                                     : 0.5f * x * y * (1.0f + tanh(0.79788456f * x * (1.0f + 0.044715f * x * x)));
    F32(out + ot.off + 4 * i) = v;
}

__kernel void copy_tensor(INPUT(a), OUTPUT) {
    ulong i = get_global_id(0);
    store(out + linear(ot, i), ot.type, load(a + linear(at, i), at.type));
}

__kernel void rows(INPUT(a), INPUT(b), OUTPUT, int scatter, int wide) {
    ulong i = get_global_id(0);
    int x = i % at.n0, y = i / at.n0;
    __global const uchar * id = b + bt.off + y * bt.s0;
    long row = wide ? *(__global const long *)id : *(__global const int *)id;
    if (row < 0 || row >= (scatter ? ot.n1 : at.n1)) return;
    float v = weight(a + at.off + (scatter ? y : row) * at.s1, at, x);
    store(out + ot.off + (scatter ? row : y) * ot.s1 + x * ot.s0, ot.type, v);
}

static inline float reduce(__local float * p, int lane, float value, int maximum) {
    p[lane] = value;
    for (int step = 64; step; step >>= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < step) p[lane] = maximum ? fmax(p[lane], p[lane + step]) : p[lane] + p[lane + step];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float result = p[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return result;
}

__kernel void rms(INPUT(a), INPUT(w), OUTPUT, float eps, int weighted) {
    __local float partial[128];
    int row = get_group_id(0), lane = get_local_id(0);
    a += linear(at, (ulong)row * at.n0);
    out += ot.off + row * ot.s1;
    float sum = 0;
    for (int x = lane; x < at.n0; x += 128) {
        float f = READ(a + 4 * x);
        sum = fma(f, f, sum);
    }
    float r = rsqrt(reduce(partial, lane, sum, 0) / at.n0 + eps);
    for (int x = lane; x < at.n0; x += 128) {
        float value = READ(a + 4 * x) * r;
        F32(out + 4 * x) = weighted ? value * READ(w + wt.off + 4 * x) : value;
    }
}

__kernel void softmax(INPUT(a), INPUT(b), OUTPUT, float scale, int mask) {
    __local float partial[128];
    int row = get_group_id(0), lane = get_local_id(0);
    a += at.off + row * at.s1;
    out += ot.off + row * ot.s1;
    if (mask) b += offset(bt, 0, row % at.n1, (row / at.n1) % bt.n2, (row / at.n1 / at.n2) % bt.n3);
    float peak = -INFINITY;
    for (int x = lane; x < at.n0; x += 128) {
        float value = READ(a + 4 * x) * scale + (mask ? load(b + x * bt.s0, bt.type) : 0);
        F32(out + 4 * x) = value;
        peak = fmax(peak, value);
    }
    peak = reduce(partial, lane, peak, 1);
    float sum = 0;
    for (int x = lane; x < at.n0; x += 128) {
        float value = exp(F32(out + 4 * x) - peak);
        F32(out + 4 * x) = value;
        sum += value;
    }
    sum = reduce(partial, lane, sum, 0);
    for (int x = lane; x < at.n0; x += 128) F32(out + 4 * x) /= sum;
}

__kernel void rope(INPUT(a), INPUT(b), INPUT(c), OUTPUT, int factors, int neox, float base, float scale, float mag,
                   int dims) {
    // Keep short rows together and avoid large grid dimensions for long contexts.
    uint i = get_global_id(0), pairs = (uint)at.n0 / 2;
    uint row = i / pairs;
    int pair = i % pairs, head = row % (uint)at.n1, pos = row / (uint)at.n1;
    int x = neox ? pair : pair * 2, y = neox ? pair + dims / 2 : x + 1;
    a += offset(at, 0, head, pos, 0);
    out += offset(ot, 0, head, pos, 0);
    if (pair * 2 >= dims) {
        F32(out + pair * 2 * ot.s0) = READ(a + pair * 2 * at.s0);
        F32(out + (pair * 2 + 1) * ot.s0) = READ(a + (pair * 2 + 1) * at.s0);
        return;
    }
    float u = READ(a + x * at.s0), v = READ(a + y * at.s0);
    float theta = *(__global const int *)(b + bt.off + pos * bt.s0) * pow(base, -2.0f * pair / dims);
    if (factors) theta /= READ(c + ct.off + pair * ct.s0);
    float co = cos(theta * scale) * mag, si = sin(theta * scale) * mag;
    F32(out + x * ot.s0) = u * co - v * si;
    F32(out + y * ot.s0) = u * si + v * co;
}

// Four rows per workgroup. Each group of 32 lanes consumes one K block.
__kernel void matvec_q6(INPUT(a), INPUT(b), OUTPUT) {
    BATCH;
    int tid = get_local_id(0), row = get_group_id(0) * 4 + tid / 32, col = get_global_id(1);
    int lane = tid % 32;
    a += row * at.s1;
    b += col * bt.s1;
    float sum = 0;
    for (int block = 0; block < at.n0 / 256; ++block) {
        __global const uchar * p = a + block * at.s0;
        __global const float * v = (__global const float *)b + block * 256 + lane;
        float d = fp16(p + 208);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int high = p[128 + h * 32 + lane];
            int lo0 = p[h * 64 + lane], lo1 = p[h * 64 + 32 + lane];
            __global const char * s = (__global const char *)(p + 192 + h * 8 + lane / 16);
            sum = mad(d * s[0] * ((lo0 & 15) + ((high & 3) << 4) - 32), v[0], sum);
            sum = mad(d * s[2] * ((lo1 & 15) + ((high & 12) << 2) - 32), v[32], sum);
            sum = mad(d * s[4] * ((lo0 >> 4) + (high & 48) - 32), v[64], sum);
            sum = mad(d * s[6] * ((lo1 >> 4) + ((high & 192) >> 2) - 32), v[96], sum);
            v += 128;
        }
    }
    __local float partial[128];
    partial[tid] = sum;
    for (int step = 16; step; step >>= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < step) partial[tid] += partial[tid + step];
    }
    if (!lane) F32(out + row * ot.s0 + col * ot.s1) = partial[tid];
}

// Prompt processing. Reuse each tile of unpacked weights across 64 tokens.
__kernel void matmul_wide(INPUT(a), INPUT(b), OUTPUT) {
    BATCH;
    int x = get_local_id(0), y = get_local_id(1);
    int row0 = get_group_id(0) * 32, col0 = get_group_id(1) * 64;
    __local float aa[32][17], bb[64][17];
    float4 sum0 = 0, sum1 = 0;
    for (int start = 0; start < at.n0; start += 16) {
        int k = start + x;
        for (int i = y; i < 32; i += 16)
            aa[i][x] = row0 + i < at.n1 && k < at.n0 ? weight(a + (row0 + i) * at.s1, at, k) : 0;
        for (int i = y; i < 64; i += 16)
            bb[i][x] = col0 + i < bt.n1 && k < at.n0 ? load(b + (col0 + i) * bt.s1 + k * bt.s0, bt.type) : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int j = 0; j < 16; ++j) {
            float4 v = (float4)(bb[y][j], bb[y + 16][j], bb[y + 32][j], bb[y + 48][j]);
            sum0 = fma((float4)aa[x][j], v, sum0);
            sum1 = fma((float4)aa[x + 16][j], v, sum1);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = 0; i < 2; ++i) {
        int row = row0 + x + i * 16, col = col0 + y;
        if (row >= ot.n0) continue;
        float4 v = i == 0 ? sum0 : sum1;
        __global uchar * dst = out + row * ot.s0;
        if (col < ot.n1) F32(dst + col * ot.s1) = v.x;
        if (col + 16 < ot.n1) F32(dst + (col + 16) * ot.s1) = v.y;
        if (col + 32 < ot.n1) F32(dst + (col + 32) * ot.s1) = v.z;
        if (col + 48 < ot.n1) F32(dst + (col + 48) * ot.s1) = v.w;
    }
}

__kernel void matvec_q4(INPUT(a), INPUT(b), OUTPUT) {
    BATCH;
    uint tid = get_local_id(0), row = get_group_id(0) * 4 + tid / 32, col = get_global_id(1);
    uint lane = tid % 32;
    a += row * at.s1;
    b += col * bt.s1;
    float sum = 0;
    for (uint i = lane; i < (uint)at.n0 / 8; i += 32) {
        uint k = i / 8 * 64 + i % 8 * 4;
        __global const uchar * p = a + (i / 32) * 144;
        uint j = (i / 8) % 4 * 2;
        // Decode two 6-bit scales and minima from the 12 packed bytes.
        uint a0 = *(__global const uint *)(p + 4), a1 = *(__global const uint *)(p + 8),
             a2 = *(__global const uint *)(p + 12);
        uint sc = j < 4 ? a0 & 0x3f3f3f3f : (a2 & 0x0f0f0f0f) | ((a0 & 0xc0c0c0c0) >> 2);
        uint mn = j < 4 ? a1 & 0x3f3f3f3f : ((a2 & 0xf0f0f0f0) >> 4) | ((a1 & 0xc0c0c0c0) >> 2);
        sc >>= (j % 4) * 8;
        mn >>= (j % 4) * 8;
        float2 dm = vload_half2(0, (__global const half *)p);
        float d = dm.x * (sc & 63), d2 = dm.x * ((sc >> 8) & 63);
        float m = dm.y * (mn & 63), m2 = dm.y * ((mn >> 8) & 63);
        __global const float4 * v = (__global const float4 *)(b + 4 * k);
        uint q = ((__global const uint *)(p + 16))[i % 32];
        float4 lo = convert_float4(as_uchar4(q & 0x0f0f0f0fu));
        float4 hi = convert_float4(as_uchar4((q >> 4) & 0x0f0f0f0fu));
        sum = mad(d, dot(lo, v[0]), sum);
        sum = mad(d2, dot(hi, v[8]), sum);
        sum -= m * dot(v[0], (float4)1) + m2 * dot(v[8], (float4)1);
    }
    __local float partial[128];
    partial[tid] = sum;
    for (uint step = 16; step; step >>= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < step) partial[tid] += partial[tid + step];
    }
    if (!lane) F32(out + row * ot.s0 + col * ot.s1) = partial[tid];
}

// Read four adjacent values in one transaction where alignment permits it.
static inline float4 unpack4(__global const uchar * p, int k, int type) {
    if (type == 2 || type == 8) {
        p += (k / 32) * (type == 2 ? 18 : 34);
        if (type == 8) return fp16(p) * convert_float4(vload4(0, (__global const char *)(p + 2 + k % 32)));
        uint q = as_uint(vload4(0, p + 2 + k % 16));
        return fp16(p) * (convert_float4(as_uchar4((q >> ((k & 16) / 4)) & 0x0f0f0f0fu)) - 8.0f);
    }
    if (type == 12) {
        p += (k / 256) * 144;
        int j = k / 32 % 8;
        __global const uchar * s = p + 4;
        int sc = j < 4 ? s[j] & 63 : (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
        int mn = j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
        uint q = as_uint(vload4(0, p + 16 + (j / 2) * 32 + k % 32));
        return convert_float4(as_uchar4((q >> (4 * (j % 2))) & 0x0f0f0f0fu)) * (fp16(p) * sc) - fp16(p + 2) * mn;
    }
    p += (k / 256) * 210;
    int i = k % 256;
    uint lo = as_uint(vload4(0, p + (i / 128) * 64 + i % 64));
    uint hi = as_uint(vload4(0, p + 128 + (i / 128) * 32 + i % 32));
    uint q = ((lo >> (4 * ((i / 64) & 1))) & 0x0f0f0f0fu) | (((hi >> (2 * ((i / 32) & 3))) & 0x03030303u) << 4);
    return (convert_float4(as_uchar4(q)) - 32.0f) * (fp16(p + 208) * (char)p[192 + i / 16]);
}

__kernel void matvec_legacy(INPUT(a), INPUT(b), OUTPUT) {
    BATCH;
    int tid = get_local_id(0), lane = tid % 32;
    int row = get_group_id(0) * 4 + tid / 32, col = get_global_id(1);
    a += row * at.s1;
    b += col * bt.s1;
    float sum = 0;
    for (int k = lane * 4; k < at.n0; k += 128)
        sum += dot(unpack4(a, k, at.type), vload4(0, (__global const float *)b + k));
    __local float partial[128];
    partial[tid] = sum;
    for (int step = 16; step; step >>= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < step) partial[tid] += partial[tid + step];
    }
    if (!lane) F32(out + row * ot.s0 + col * ot.s1) = partial[tid];
}

// Each 16x16 workgroup consumes 32 K values at a time. Transpose into
// local memory so every work item can read contiguous groups of four.
__kernel void matmul_quant(INPUT(a), INPUT(b), OUTPUT) {
    BATCH;
    int x = get_local_id(0), y = get_local_id(1);
    uint row = get_group_id(0) * 64, col = get_group_id(1) * 128;
    __local float aa[32][64], bb[32][128];
    uint h = (16 * y + x) / 8, l = (x % 8) * 4;
    float4 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    float4 t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    for (uint start = 0; start < (uint)at.n0; start += 32) {
        uint k = start + l;
        for (uint i = h; i < 64; i += 32) {
            float4 v = unpack4(a + (row + i) * (uint)at.s1, k, at.type);
            aa[l][i] = v.x;
            aa[l + 1][i] = v.y;
            aa[l + 2][i] = v.z;
            aa[l + 3][i] = v.w;
        }
        for (uint i = h; i < 128; i += 32) {
            float4 v = col + i < (uint)bt.n1 ? vload4(0, (__global const float *)(b + (col + i) * (uint)bt.s1) + k)
                                             : (float4)0;
            bb[l][i] = v.x;
            bb[l + 1][i] = v.y;
            bb[l + 2][i] = v.z;
            bb[l + 3][i] = v.w;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            float4 u = vload4(x, aa[j]), v = vload4(y, bb[j]), w = vload4(y + 16, bb[j]);
            s0 = mad((float4)u.x, v, s0);
            t0 = mad((float4)u.x, w, t0);
            s1 = mad((float4)u.y, v, s1);
            t1 = mad((float4)u.y, w, t1);
            s2 = mad((float4)u.z, v, s2);
            t2 = mad((float4)u.z, w, t2);
            s3 = mad((float4)u.w, v, s3);
            t3 = mad((float4)u.w, w, t3);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    __global float * dst = (__global float *)(out + (row + 4 * x) * ot.s0);
    for (int i = 0; i < 2; ++i) {
        uint c = col + 4 * y + i * 64;
        float4 u = i ? t0 : s0, v = i ? t1 : s1, w = i ? t2 : s2, z = i ? t3 : s3;
        if (c < ot.n1) vstore4((float4)(u.x, v.x, w.x, z.x), 0, dst + c * ot.n0);
        if (c + 1 < ot.n1) vstore4((float4)(u.y, v.y, w.y, z.y), 0, dst + (c + 1) * ot.n0);
        if (c + 2 < ot.n1) vstore4((float4)(u.z, v.z, w.z, z.z), 0, dst + (c + 2) * ot.n0);
        if (c + 3 < ot.n1) vstore4((float4)(u.w, v.w, w.w, z.w), 0, dst + (c + 3) * ot.n0);
    }
}

// One workgroup per query and head. Keep a tile of logits in local memory,
// rescaling the running numerator and denominator whenever the maximum rises.
__kernel void attention(INPUT(q), INPUT(k), INPUT(v), INPUT(mask), OUTPUT, float scale, float cap, int masked) {
    int tid = get_local_id(0), head = get_group_id(0);
    int token = get_global_id(1), batch = get_global_id(2);
    q += offset(qt, 0, token, head, batch);
    k += offset(kt, 0, 0, head / (qt.n2 / kt.n2), batch);
    v += offset(vt, 0, 0, head / (qt.n2 / vt.n2), batch);
    if (masked) mask += offset(maskt, 0, token, head % maskt.n2, batch % maskt.n3);
    out += offset(ot, 0, head, token, batch);
    __local float query[512], products[128][8], scores[128], temp[128];
    for (int i = tid; i < qt.n0; i += 128) query[i] = READ(q + 4 * i);
    barrier(CLK_LOCAL_MEM_FENCE);
    float4 acc = 0;
    float peak = -INFINITY, denominator = 0;
    for (int first = 0; first < kt.n1; first += 128) {
        int count = min(128, kt.n1 - first);
        int lane = tid % 8;
        for (int r = tid / 8; r < count; r += 16) {
            __global const half * key = (__global const half *)(k + (first + r) * kt.s1);
            float sum = 0;
            for (int i = lane * 4; i < qt.n0; i += 32) sum += dot(vload4(0, query + i), vload_half4(0, key + i));
            products[r][lane] = sum;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float score = -INFINITY;
        if (tid < count) {
            float4 pair = vload4(0, products[tid]) + vload4(1, products[tid]);
            score = (pair.x + pair.y + pair.z + pair.w) * scale;
            if (cap != 0) score = cap * tanh(score / cap);
            if (masked) score += fp16(mask + (first + tid) * maskt.s0);
        }
        float next = fmax(peak, reduce(temp, tid, score, 1));
        if (next == -INFINITY) continue;
        float rescale = exp(peak - next);
        peak = next;
        scores[tid] = exp(score - peak);
        denominator = denominator * rescale + reduce(temp, tid, scores[tid], 0);
        acc *= rescale;
        if (tid * 4 < vt.n0) {
            for (int j = 0; j < count; ++j) {
                __global const half * value = (__global const half *)(v + (first + j) * vt.s1);
                acc = mad((float4)scores[j], vload_half4(tid, value), acc);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid * 4 < vt.n0) vstore4(denominator != 0.0f ? acc / denominator : (float4)0, tid, (__global float *)out);
}

// Experts stay packed. A negative routing index designates an unused slot.
__kernel void matvec_id(INPUT(a), INPUT(b), INPUT(ids), INPUT(scales), OUTPUT, int scaled) {
    int tid = get_local_id(0), lane = tid % 32;
    int row = get_group_id(0) * 4 + tid / 32, slot = get_global_id(1), token = get_global_id(2);
    int expert = *(__global const int *)(ids + offset(idst, slot, token, 0, 0));
    out += offset(ot, 0, slot, token, 0);
    if (expert < 0 || expert >= at.n2) {
        if (!lane && row < ot.n0) F32(out + row * ot.s0) = 0;
        return;
    }
    b += offset(bt, 0, slot % bt.n1, token, 0);
    float sum = 0;
    if (row < ot.n0) {
        a += offset(at, 0, row, expert, 0);
        for (int k = lane * 4; k < at.n0; k += 128)
            sum += dot(unpack4(a, k, at.type), vload4(0, (__global const float *)b + k));
    }
    __local float partial[128];
    partial[tid] = sum;
    for (int step = 16; step; step >>= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < step) partial[tid] += partial[tid + step];
    }
    if (!lane && row < ot.n0) {
        float factor = 1;
        if (scaled) {
            const bool by_channel = scalest.n0 == ot.n0 && scalest.n1 == at.n2;
            ulong pos = by_channel            ? row * scalest.s0 + expert * scalest.s1
                        : scalest.n0 == at.n2 ? expert * scalest.s0
                                              : 0;
            factor = READ(scales + scalest.off + pos);
        }
        F32(out + row * ot.s0) = partial[tid] * factor;
    }
}

// Stage one slab at a time. Each column of the expanded weight matrix
// and each row of the transposed prompt is contiguous for the inner loop.
__kernel void expand_k(INPUT(a), OUTPUT, uint first, uint height, uint begin) {
    uint t = get_local_id(0), lane = t % 32, row = get_group_id(0) * 8, k = get_group_id(1) * 256;
    __global const uchar * p = a + at.off + (first + row + t / 32) * at.s1 + ((begin + k) / 256) * at.s0;
    __local float tile[8][260];
    if (at.type == 12) {
        uint i = lane / 8 * 64 + lane % 8 * 4;
        uint j = lane / 8 * 2;
        uint a0 = *(__global const uint *)(p + 4), a1 = *(__global const uint *)(p + 8),
             a2 = *(__global const uint *)(p + 12);
        uint sc = j < 4 ? a0 & 0x3f3f3f3f : (a2 & 0x0f0f0f0f) | ((a0 & 0xc0c0c0c0) >> 2);
        uint mn = j < 4 ? a1 & 0x3f3f3f3f : ((a2 & 0xf0f0f0f0) >> 4) | ((a1 & 0xc0c0c0c0) >> 2);
        sc >>= (j % 4) * 8;
        mn >>= (j % 4) * 8;
        float2 dm = vload_half2(0, (__global const half *)p);
        uint q = ((__global const uint *)(p + 16))[lane];
        float4 lo = convert_float4(as_uchar4(q & 0x0f0f0f0fu));
        float4 hi = convert_float4(as_uchar4((q >> 4) & 0x0f0f0f0fu));
        vstore4(lo * (dm.x * (sc & 63)) - dm.y * (mn & 63), i / 4, tile[t / 32]);
        vstore4(hi * (dm.x * ((sc >> 8) & 63)) - dm.y * ((mn >> 8) & 63), i / 4 + 8, tile[t / 32]);
    } else {
        float d = fp16(p + 208);
#pragma unroll
        for (int h = 0; h < 2; h++) {
            int high = p[128 + h * 32 + lane], lo0 = p[h * 64 + lane], lo1 = p[h * 64 + 32 + lane];
            __global const char * s = (__global const char *)(p + 192 + h * 8 + lane / 16);
            tile[t / 32][h * 128 + lane] = d * s[0] * ((lo0 & 15) + ((high & 3) << 4) - 32);
            tile[t / 32][h * 128 + lane + 32] = d * s[2] * ((lo1 & 15) + ((high & 12) << 2) - 32);
            tile[t / 32][h * 128 + lane + 64] = d * s[4] * ((lo0 >> 4) + (high & 48) - 32);
            tile[t / 32][h * 128 + lane + 96] = d * s[6] * ((lo1 >> 4) + ((high & 192) >> 2) - 32);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    __global float * dst = (__global float *)(out + ot.off);
#pragma unroll
    for (uint j = t / 8; j < 256; j += 32) dst[(k + j) * height + row + t % 8] = tile[t % 8][j];
}

__kernel void transpose_prompt(INPUT(b), OUTPUT, uint padded) {
    uint x = get_local_id(0), y = get_local_id(1);
    uint c = get_group_id(0) * 16, k = get_group_id(1) * 16;
    __local float tile[16][17];
    tile[y][x] = c + y < bt.n1 ? READ(b + bt.off + (c + y) * bt.s1 + (k + x) * 4) : 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    ((__global float *)(out + ot.off))[(k + y) * padded + c + x] = tile[x][y];
}

static inline void store_tile(__global float * dst, uint stride, float4 x, float4 y, float4 z, float4 w) {
    vstore4((float4)(x.x, y.x, z.x, w.x), 0, dst);
    vstore4((float4)(x.y, y.y, z.y, w.y), 0, dst + stride);
    vstore4((float4)(x.z, y.z, z.z, w.z), 0, dst + 2 * stride);
    vstore4((float4)(x.w, y.w, z.w, w.w), 0, dst + 3 * stride);
}

// Each work item computes an 8 by 8 outer product. Keep scalar register
// names explicit for the Mavericks OpenCL compiler.
__attribute__((reqd_work_group_size(8, 16, 1))) __kernel void product(INPUT(a), INPUT(b), OUTPUT, uint height,
                                                                      uint depth, uint padded, uint begin) {
    uint split = get_group_id(2);
    uint tx = get_local_id(0), ty = get_local_id(1), t = ty * 8 + tx;
    uint row = get_group_id(0) * 64, col = get_group_id(1) * 128;
    __local float aa[16][64], bb[16][128];
    __global const float * A = (__global const float *)(a + at.off) + split * height * depth;
    __global const float * B = (__global const float *)(b + bt.off) + (begin + split * depth) * padded;
    __global float * C = (__global float *)(out + ot.off) + split * height * padded;
    float4 s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    float4 t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0, t5 = 0, t6 = 0, t7 = 0;
    for (uint p = 0; p < depth; p += 16) {
#pragma unroll
        for (int j = 0; j < 8; ++j) aa[t / 64 + 2 * j][t % 64] = A[(p + t / 64 + 2 * j) * height + row + t % 64];
#pragma unroll
        for (int j = 0; j < 16; ++j) bb[j][t] = B[(p + j) * padded + col + t];
        barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            float4 u = vload4(ty, bb[j]), v = vload4(ty + 16, bb[j]);

            float4 a0 = vload4(tx, aa[j]), a1 = vload4(tx + 8, aa[j]);
            s0 = mad((float4)a0.x, u, s0);
            t0 = mad((float4)a0.x, v, t0);
            s1 = mad((float4)a0.y, u, s1);
            t1 = mad((float4)a0.y, v, t1);
            s2 = mad((float4)a0.z, u, s2);
            t2 = mad((float4)a0.z, v, t2);
            s3 = mad((float4)a0.w, u, s3);
            t3 = mad((float4)a0.w, v, t3);
            s4 = mad((float4)a1.x, u, s4);
            t4 = mad((float4)a1.x, v, t4);
            s5 = mad((float4)a1.y, u, s5);
            t5 = mad((float4)a1.y, v, t5);
            s6 = mad((float4)a1.z, u, s6);
            t6 = mad((float4)a1.z, v, t6);
            s7 = mad((float4)a1.w, u, s7);
            t7 = mad((float4)a1.w, v, t7);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    C += (col + 4 * ty) * height + row + 4 * tx;
    store_tile(C, height, s0, s1, s2, s3);
    store_tile(C + 32, height, s4, s5, s6, s7);
    store_tile(C + 64 * height, height, t0, t1, t2, t3);
    store_tile(C + 64 * height + 32, height, t4, t5, t6, t7);
}

// A narrow prompt needs only one 16, 32 or 64 column tile. Match the
// number of workers to its width and keep the same split reduction.
__kernel void product_narrow(INPUT(a), INPUT(b), OUTPUT, uint height, uint depth, uint padded, uint begin) {
    uint split = get_group_id(2), x = get_local_id(0), y = get_local_id(1);
    uint t = 16 * y + x, workers = 16 * get_local_size(1);
    uint width = workers / 4;
    uint r = t / width, c = t % width;
    uint row = get_group_id(0) * 64;
    __local float aa[8][64], bb[8][64];
    __global const float * A = (__global const float *)(a + at.off) + split * height * depth;
    __global const float * B = (__global const float *)(b + bt.off) + (begin + split * depth) * padded;
    float4 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (uint p = 0; p < depth; p += 8) {
        for (uint j = t; j < 8 * 64; j += workers) aa[j / 64][j % 64] = A[(p + j / 64) * height + row + j % 64];
        bb[r][c] = B[(p + r) * padded + c];
        bb[r + 4][c] = B[(p + r + 4) * padded + c];
        barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
        for (uint j = 0; j < 8; ++j) {
            float4 u = vload4(x, aa[j]), v = vload4(y, bb[j]);
            s0 = mad((float4)u.x, v, s0);
            s1 = mad((float4)u.y, v, s1);
            s2 = mad((float4)u.z, v, s2);
            s3 = mad((float4)u.w, v, s3);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    __global float * C = (__global float *)(out + ot.off) + split * height * padded;
    store_tile(C + (4 * y) * height + row + 4 * x, height, s0, s1, s2, s3);
}

__kernel void combine(INPUT(a), OUTPUT, uint start, uint height, uint padded, uint splits, uint add) {
    uint row = get_global_id(0), col = get_global_id(1);
    __global const float * src = (__global const float *)(a + at.off) + row + col * height;
    __global float * dst = (__global float *)(out + ot.off) + row + start + col * ot.n0;
    float sum = add ? *dst : 0;
    for (uint i = 0; i < splits; i++) sum += src[i * height * padded];
    *dst = sum;
}
// Convert one set of K/V heads and transpose Q once per prompt.
__kernel void prepare_attention(INPUT(q), INPUT(k), INPUT(v), OUTPUT, uint pad, int queries_only) {
    uint x = get_local_id(0), y = get_local_id(1);
    uint col = get_group_id(0) * 16, d = get_group_id(1) * 16, h = get_group_id(2);
    __global float * buf = (__global float *)(out + ot.off);
    uint count = kt.n0 * kt.n1 * kt.n2;
    __local float tile[16][17];
    if (queries_only) h += kt.n2;
    if (h < kt.n2 && col < kt.n1) {
        __global const half * key = (__global const half *)(k + offset(kt, d, col + y, h, 0));
        __global const half * val = (__global const half *)(v + offset(vt, d, col + y, h, 0));
        tile[y][x] = vload_half(x, key);
        buf[count + (h * kt.n1 + col + y) * kt.n0 + d + x] = vload_half(x, val);
        barrier(CLK_LOCAL_MEM_FENCE);
        buf[(h * kt.n0 + d + y) * kt.n1 + col + x] = tile[x][y];
    } else if (h >= kt.n2 && col < pad) {
        h -= kt.n2;
        tile[y][x] = col + y < qt.n1 ? READ(q + offset(qt, d + x, col + y, h, 0)) : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        buf[2 * count + (h * qt.n0 + d + y) * pad + col + x] = tile[x][y];
    }
}

__kernel void normalize_attention(INPUT(m), OUTPUT, uint keys, uint queries, uint pad, uint at0, float scale, float cap,
                                  uint first_head, uint first_query) {
    uint tid = get_local_id(0), row = get_group_id(0), h = get_group_id(1);
    __global float * scores = (__global float *)(out + ot.off) + at0 + h * keys * pad + row * keys;
    if (row >= queries) {
        for (uint i = tid; i < keys; i += 128) scores[i] = 0;
        return;
    }
    __local float temp[128];
    m += offset(mt, 0, row + first_query, (h + first_head) % mt.n2, 0);
    float peak = -INFINITY;
    for (uint i = tid; i < keys; i += 128) {
        float s = scores[i] * scale;
        if (cap != 0) s = cap * tanh(s / cap);
        s += fp16(m + 2 * i);
        scores[i] = s;
        peak = fmax(peak, s);
    }
    peak = reduce(temp, tid, peak, 1);
    float total = 0;
    for (uint i = tid; i < keys; i += 128) {
        float val = peak == -INFINITY ? 0 : exp(scores[i] - peak);
        total += val;
        scores[i] = val;
    }
    total = reduce(temp, tid, total, 0);
    for (uint i = tid; i < keys; i += 128) scores[i] = total != 0.0f ? scores[i] / total : 0;
}
__attribute__((reqd_work_group_size(16, 8, 1))) __kernel void
attention_product(INPUT(buf), OUTPUT, uint keys, uint dim, uint heads, uint kvheads, uint pad, uint at0, uint score) {
    uint x = get_local_id(0), y = get_local_id(1), t = y * 16 + x;
    uint h = get_group_id(2), kv = h / (heads / kvheads);
    uint row = get_group_id(0) * 64, col = get_group_id(1) * 64;
    __local float aa[8][64], bb[8][65];
    __global const float * work = (__global const float *)(buf + buft.off);
    uint count = kvheads * keys * dim;
    uint height = score ? keys : dim, depth = score ? dim : keys, padded = pad;
    __global const float * A = work + (score ? 0 : count) + kv * keys * dim;
    __global const float * B = score ? work + 2 * count + h * pad * dim : work + at0 + h * keys * pad;
    __global float * dst = (__global float *)(out + ot.off) + (score ? at0 + h * keys * pad : h * dim);
    uint stride = score ? keys : ot.s2 / sizeof(float), cols = score ? pad : ot.n2;
    float4 s0 = 0, s1 = 0, s2 = 0, s3 = 0, t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    for (uint p = 0; p < depth; p += 8) {
#pragma unroll
        for (uint i = t / 64; i < 8; i += 2) {
            aa[i][t % 64] = A[(p + i) * height + row + t % 64];
            if (score) {
                bb[i][t % 64] = B[(p + i) * padded + col + t % 64];
            } else {
                // Transpose each probability tile locally instead of writing
                // a second, transposed copy of the full score matrix.
                uint token = t / 8 + (i / 2) * 16;
                bb[t % 8][token] = B[(col + token) * keys + p + t % 8];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float4 u = vload4(x, aa[j]), v = vload4(y, bb[j]), w = vload4(y + 8, bb[j]);
            s0 = mad((float4)u.x, v, s0);
            t0 = mad((float4)u.x, w, t0);
            s1 = mad((float4)u.y, v, s1);
            t1 = mad((float4)u.y, w, t1);
            s2 = mad((float4)u.z, v, s2);
            t2 = mad((float4)u.z, w, t2);
            s3 = mad((float4)u.w, v, s3);
            t3 = mad((float4)u.w, w, t3);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    dst += row + 4 * x;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        uint c = col + 4 * y + 32 * i;
        float4 u = i ? t0 : s0, v = i ? t1 : s1, w = i ? t2 : s2, z = i ? t3 : s3;
        if (c < cols) vstore4((float4)(u.x, v.x, w.x, z.x), 0, dst + c * stride);
        if (c + 1 < cols) vstore4((float4)(u.y, v.y, w.y, z.y), 0, dst + (c + 1) * stride);
        if (c + 2 < cols) vstore4((float4)(u.z, v.z, w.z, z.z), 0, dst + (c + 2) * stride);
        if (c + 3 < cols) vstore4((float4)(u.w, v.w, w.w, z.w), 0, dst + (c + 3) * stride);
    }
}

// Parallelize a short query across the KV sequence. Each group produces
// its own unnormalized numerator, denominator and maximum.
__attribute__((reqd_work_group_size(128, 1, 1))) __kernel void
partial_attention(INPUT(q), INPUT(k), INPUT(v), INPUT(mask), OUTPUT, float scale, float cap, int masked) {
    int tid = get_local_id(0), h = get_group_id(1), first = get_group_id(0) * 32, token = get_group_id(2);
    int row = tid / 4, lane = tid % 4;
    int index = (token * qt.n2 + h) * get_num_groups(0) + get_group_id(0);
    q += offset(qt, 0, token, h, 0);
    k += offset(kt, 0, first, h / (qt.n2 / kt.n2), 0);
    v += offset(vt, 0, first, h / (qt.n2 / vt.n2), 0);
    if (masked) mask += offset(maskt, first, token, h % maskt.n2, 0);
    __global float * dst = (__global float *)(out + ot.off) + index * (vt.n0 + 2);
    __local float prod[128], weights[32], temp[32];
    float dot4 = 0;
    for (int i = lane * 4; i < qt.n0; i += 16) {
        dot4 +=
            dot(vload4(0, (__global const float *)q + i), vload_half4(0, (__global const half *)(k + row * kt.s1) + i));
    }
    prod[tid] = dot4;
    barrier(CLK_LOCAL_MEM_FENCE);
    float logit = -INFINITY;
    if (tid < 32) {
        logit = dot(vload4(tid, prod), (float4)1) * scale;
        if (cap != 0) logit = cap * tanh(logit / cap);
        if (masked) logit += fp16(mask + tid * 2);
        temp[tid] = logit;
    }
    for (int i = 16; i; i /= 2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < i) temp[tid] = fmax(temp[tid], temp[tid + i]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float peak = temp[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 32) temp[tid] = weights[tid] = peak == -INFINITY ? 0 : exp(logit - peak);
    for (int i = 16; i; i /= 2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < i) temp[tid] += temp[tid + i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!tid) {
        dst[vt.n0] = peak;
        dst[vt.n0 + 1] = temp[0];
    }
    if (tid < vt.n0) {
        float sum = 0;
        for (int j = 0; j < 32; j++) sum = mad(weights[j], fp16(v + j * vt.s1 + 2 * tid), sum);
        dst[tid] = sum;
    }
}
__kernel void merge_attention(INPUT(a), OUTPUT, uint pieces) {
    uint d = get_local_id(0), index = get_group_id(0);
    __global const float * src = (__global const float *)(a + at.off) + index * pieces * (ot.n0 + 2);
    float maxval = -INFINITY;
    for (uint i = 0; i < pieces; i++) maxval = fmax(maxval, src[i * (ot.n0 + 2) + ot.n0]);
    float sum = 0, denom = 0;
    for (uint i = 0; i < pieces; i++, src += ot.n0 + 2) {
        float factor = exp(src[ot.n0] - maxval);
        sum = mad(factor, src[d], sum);
        denom = mad(factor, src[ot.n0 + 1], denom);
    }
    ((__global float *)(out + ot.off))[index * ot.n0 + d] = denom > 0 ? sum / denom : 0;
}

// 32 consecutive rows exchange 32-bit words in local memory. Both layouts
// occupy exactly 144 bytes per block, including the original scales.
__kernel void reorder(__global uint * data, uint offset_words, uint blocks, int reverse,
                      __global const uint * scratch) {
    uint lane = get_local_id(0), y = get_local_id(1), g = get_group_id(0), block = get_group_id(1);
    __global uint * base = data + offset_words + g * (32 * 36) * blocks;
    __global const uint * src = scratch + g * (32 * 36) * blocks;
    __local uint tile[32][37];
    if (reverse) {
        for (uint j = y; j < 36; j += 8) tile[lane][j] = src[(block * 36 + j) * 32 + lane];
    } else {
        for (uint r = y; r < 32; r += 8) {
            tile[r][lane] = src[(r * blocks + block) * 36 + lane];
            if (lane < 4) tile[r][32 + lane] = src[(r * blocks + block) * 36 + 32 + lane];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!reverse) {
        for (uint j = y; j < 36; j += 8) base[(block * 36 + j) * 32 + lane] = tile[lane][j];
    } else {
        for (uint r = y; r < 32; r += 8) {
            base[(r * blocks + block) * 36 + lane] = tile[r][lane];
            if (lane < 4) base[(r * blocks + block) * 36 + 32 + lane] = tile[r][32 + lane];
        }
    }
}

static inline float4 scale_pair(__global const uint * g, uint z) {
    uint a0 = g[32], a1 = g[64], a2 = g[96];
    float2 dm = vload_half2(0, (__global const half *)g);
    uint ls = a0 & 0x3f3f3f3f, ms = a1 & 0x3f3f3f3f;
    uint hs = (a2 & 0x0f0f0f0f) | ((a0 & 0xc0c0c0c0) >> 2), hm = ((a2 & 0xf0f0f0f0) >> 4) | ((a1 & 0xc0c0c0c0) >> 2);
    uint sc = (z < 4 ? ls : hs) >> ((z % 4) * 8), mn = (z < 4 ? ms : hm) >> ((z % 4) * 8);
    return (float4)(dm.x * (sc & 63), dm.x * ((sc >> 8) & 63), dm.y * (mn & 63), dm.y * ((mn >> 8) & 63));
}

// Split the input dimension across eight workers per output row. For
// short multi-token inputs each decoded weight contributes to two columns.
static inline void finish_vector(OUTPUT, float sum, __local float (*partial)[32]) {
    uint x = get_local_id(0), y = get_local_id(1), row = get_group_id(0) * 32;
    partial[y][x] = sum;
    for (int i = 4; i; i /= 2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (y < i) partial[y][x] += partial[y + i][x];
    }
    if (!y) F32(out + ot.off + get_group_id(2) * ot.s1 + (row + x) * 4) = partial[0][x];
}

static inline void finish_pair(OUTPUT, float2 sum, __local float2 (*partial)[32]) {
    uint x = get_local_id(0), y = get_local_id(1), row = get_group_id(0) * 32, col = 2 * get_group_id(2);
    partial[y][x] = sum;
    for (int i = 4; i; i /= 2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (y < i) partial[y][x] += partial[y + i][x];
    }
    if (!y) {
        F32(out + ot.off + col * ot.s1 + (row + x) * 4) = partial[0][x].x;
        if (col + 1 < ot.n1) F32(out + ot.off + (col + 1) * ot.s1 + (row + x) * 4) = partial[0][x].y;
    }
}

static inline float2 dot_packed_q4(INPUT(a), INPUT(b), bool paired) {
    uint x = get_local_id(0), y = get_local_id(1), m = get_group_id(0) * 32, K = at.n0,
         col = paired ? 2 * get_group_id(2) : get_group_id(2);
    __global const uint * p = (__global const uint *)(a + at.off) + (m * (K / 256) * 36) + x;
    __global const float4 * v = (__global const float4 *)(b + bt.off + col * bt.s1);
    __global const float4 * v2 = (__global const float4 *)(b + bt.off + min(col + 1, (uint)bt.n1 - 1) * bt.s1);
    float2 sum = 0;
    for (uint i = y / 4 + 2 * get_group_id(1); i < K / 256; i += 2 * get_num_groups(1)) {
        __global const uint * g = p + i * 36 * 32;
        uint offset = y % 4 * 8;
        float4 factors = scale_pair(g, offset / 4);
#pragma unroll
        for (uint j = 0; j < 8; j++) {
            uint bits = g[(4 + offset + j) * 32];
            float4 lo = convert_float4(as_uchar4(bits & 0x0f0f0f0f)),
                   hi = convert_float4(as_uchar4((bits >> 4) & 0x0f0f0f0f));
            uint k = i * 64 + offset * 2 + j;
            lo = factors.x * lo - factors.z;
            hi = factors.y * hi - factors.w;
            sum.x += dot(lo, v[k]) + dot(hi, v[k + 8]);
            if (paired) sum.y += dot(lo, v2[k]) + dot(hi, v2[k + 8]);
        }
    }
    return sum;
}

__attribute__((reqd_work_group_size(32, 8, 1))) __kernel void packed_vector(INPUT(a), INPUT(b), OUTPUT) {
    __local float partial[8][32];
    ot.off += get_group_id(1) * get_global_size(0) * sizeof(float);
    finish_vector(out, ot, dot_packed_q4(a, at, b, bt, false).x, partial);
}

__attribute__((reqd_work_group_size(32, 8, 1))) __kernel void packed_vector_pair(INPUT(a), INPUT(b), OUTPUT) {
    __local float2 partial[8][32];
    finish_pair(out, ot, dot_packed_q4(a, at, b, bt, true), partial);
}

// For a 32-value group, sum((scale * q - min) * v) is
// scale * dot(q, v) - min * sum(v). Compute the latter sum once.
__kernel void block_sums(INPUT(v), OUTPUT) {
    uint i = get_global_id(0);
    __global const float4 * x = (__global const float4 *)(v + vt.off) + i * 8;
    float4 sum = 0;
    for (uint j = 0; j < 8; ++j) sum += x[j];
    ((__global float *)(out + ot.off))[i] = dot(sum, (float4)1);
}

__attribute__((reqd_work_group_size(32, 8, 1))) __kernel void packed_scaled(INPUT(a), INPUT(b), INPUT(s), OUTPUT) {
    uint x = get_local_id(0), y = get_local_id(1), row = get_group_id(0) * 32;
    __global const uint * p = (__global const uint *)(a + at.off) + row * (at.n0 / 256) * 36 + x;
    __global const float4 * v = (__global const float4 *)(b + bt.off);
    __global const float * sums = (__global const float *)(s + st.off);
    float sum = 0;
    for (uint i = y / 4; i < (uint)at.n0 / 256; i += 2) {
        __global const uint * g = p + i * 36 * 32;
        uint offset = y % 4 * 8;
        float4 f = scale_pair(g, offset / 4);
        float low = 0, high = 0;
#pragma unroll
        for (uint j = 0; j < 8; ++j) {
            uint bits = g[(4 + offset + j) * 32];
            uint k = i * 64 + offset * 2 + j;
            low += dot(convert_float4(as_uchar4(bits & 0x0f0f0f0f)), v[k]);
            high += dot(convert_float4(as_uchar4((bits >> 4) & 0x0f0f0f0f)), v[k + 8]);
        }
        uint idx = i * 8 + offset / 4;
        sum += low * f.x + high * f.y - (sums[idx] * f.z + sums[idx + 1] * f.w);
    }
    __local float partial[8][32];
    finish_vector(out, ot, sum, partial);
}

__kernel void packed_expand(INPUT(a), OUTPUT, uint first, uint height, uint begin) {
    uint x = get_local_id(0), y = get_local_id(1), row = get_group_id(0) * 32, block = get_group_id(1);
    __global const uint * g =
        (__global const uint *)(a + at.off) + ((first + row) * (at.n0 / 256) + (begin / 256 + block) * 32) * 36 + x;
    __global float * dst = (__global float *)(out + ot.off) + row + x;
    uint pair = y / 2;
    float4 f = scale_pair(g, pair * 2);
#pragma unroll
    for (uint j = (y % 2) * 4; j < (y % 2) * 4 + 4; j++) {
        uint bits = g[(4 + pair * 8 + j) * 32];
        float4 lo = convert_float4(as_uchar4(bits & 0x0f0f0f0f)) * f.x - f.z;
        float4 hi = convert_float4(as_uchar4((bits >> 4) & 0x0f0f0f0f)) * f.y - f.w;
        uint k = block * 256 + pair * 64 + 4 * j;
        dst[(k + 0) * height] = lo.x;
        dst[(k + 1) * height] = lo.y;
        dst[(k + 2) * height] = lo.z;
        dst[(k + 3) * height] = lo.w;
        dst[(k + 32) * height] = hi.x;
        dst[(k + 33) * height] = hi.y;
        dst[(k + 34) * height] = hi.z;
        dst[(k + 35) * height] = hi.w;
    }
}
// Group half scales and transpose 32-bit payload words across rows.
// Q4_0 has its scale first, Q6_K has it after the 208-byte payload.
__kernel void reorder_half(__global uint * data, uint offset_words, uint blocks, int reverse,
                           __global const uint * scratch, uint words, uint scale) {
    uint x = get_local_id(0), y = get_local_id(1), g = get_group_id(0), i = get_group_id(1);
    uint size = 2 * words + 1;
    uint base = g * 32 * blocks * size;
    uint word = (base + i * 32 * size) / 2;
    uint offset = base + (x * blocks + i) * size;
    __global ushort * dst = (__global ushort *)(data + offset_words);
    __global const ushort * src = (__global const ushort *)scratch;
    if (y == 0) {
        if (reverse)
            dst[offset + scale] = src[word * 2 + x];
        else
            dst[word * 2 + x] = src[offset + scale];
    }
    offset += (scale == 0);
    for (uint j = y; j < words; j += 8) {
        if (reverse)
            vstore2(as_ushort2(scratch[word + 16 + 32 * j + x]), 0, dst + offset + 2 * j);
        else
            data[offset_words + word + 16 + 32 * j + x] = as_uint(vload2(0, src + offset + 2 * j));
    }
}

// Each block contains 32 words of low bits, 16 words of high bits,
// four words of signed scales, and one half. Read the same word from
// adjacent output rows and reuse the high bits for all four quarters.
static inline float4 six_bits(uint lo, uint hi) {
    uint bits = (lo & 0x0f0f0f0fu) | ((hi & 0x03030303u) << 4);
    return convert_float4(as_uchar4(bits)) - 32.0f;
}

static inline float4 q6_factors(__global const uint * g, uint x, uint y) {
    uint pair = y / 4;
    char4 a = as_char4(g[16 + (48 + 2 * pair) * 32 + x]);
    char4 b = as_char4(g[16 + (49 + 2 * pair) * 32 + x]);
    float d = vload_half(x, (__global const half *)g);
    char4 scales = y % 4 < 2 ? (char4)(a.xz, b.xz) : (char4)(a.yw, b.yw);
    return d * convert_float4(scales);
}

static inline float2 dot_packed_q6(INPUT(a), INPUT(b), bool paired) {
    uint x = get_local_id(0), y = get_local_id(1), row = get_group_id(0) * 32,
         col = paired ? 2 * get_group_id(2) : get_group_id(2);
    __global const uint * p = (__global const uint *)(a + at.off) + (row / 32) * (at.n0 / 256) * 1680;
    __global const float4 * v = (__global const float4 *)(b + bt.off + col * bt.s1);
    __global const float4 * v2 = (__global const float4 *)(b + bt.off + min(col + 1, (uint)bt.n1 - 1) * bt.s1);
    float2 sum = 0;
    for (uint block = get_group_id(1); block < (uint)at.n0 / 256; block += get_num_groups(1)) {
        __global const uint * g = p + block * 1680;
        float4 f = q6_factors(g, x, y);
#pragma unroll
        for (uint j = 0; j < 2; j++) {
            uint i = y % 4 * 2 + j;
            uint k = block * 64 + (y / 4) * 32 + i;
            uint high = g[16 + (32 + y / 4 * 8 + i) * 32 + x];
            uint low = g[16 + (y / 4 * 16 + i) * 32 + x];
            uint low2 = g[16 + (y / 4 * 16 + i + 8) * 32 + x];
            sum.x += f.x * dot(six_bits(low, high), v[k]);
            if (paired) sum.y += f.x * dot(six_bits(low, high), v2[k]);
            sum.x += f.y * dot(six_bits(low2, high >> 2), v[k + 8]);
            if (paired) sum.y += f.y * dot(six_bits(low2, high >> 2), v2[k + 8]);
            sum.x += f.z * dot(six_bits(low >> 4, high >> 4), v[k + 16]);
            if (paired) sum.y += f.z * dot(six_bits(low >> 4, high >> 4), v2[k + 16]);
            sum.x += f.w * dot(six_bits(low2 >> 4, high >> 6), v[k + 24]);
            if (paired) sum.y += f.w * dot(six_bits(low2 >> 4, high >> 6), v2[k + 24]);
        }
    }
    return sum;
}

__attribute__((reqd_work_group_size(32, 8, 1))) __kernel void packed_q6(INPUT(a), INPUT(b), OUTPUT) {
    __local float partial[8][32];
    ot.off += get_group_id(1) * get_global_size(0) * sizeof(float);
    finish_vector(out, ot, dot_packed_q6(a, at, b, bt, false).x, partial);
}

__attribute__((reqd_work_group_size(32, 8, 1))) __kernel void packed_q6_pair(INPUT(a), INPUT(b), OUTPUT) {
    __local float2 partial[8][32];
    finish_pair(out, ot, dot_packed_q6(a, at, b, bt, true), partial);
}

static inline void expand_four(__global float * dst, uint stride, float4 values) {
    dst[0] = values.x;
    dst[stride] = values.y;
    dst[2 * stride] = values.z;
    dst[3 * stride] = values.w;
}

__kernel void expand_q6(INPUT(a), OUTPUT, uint first, uint height, uint begin) {
    uint x = get_local_id(0), y = get_local_id(1), row = get_group_id(0) * 32, block = get_group_id(1);
    __global const uint * g =
        (__global const uint *)(a + at.off) + ((first + row) / 32 * (at.n0 / 256) + begin / 256 + block) * 1680;
    __global float * dst = (__global float *)(out + ot.off) + row + x;
    float4 f = q6_factors(g, x, y);
#pragma unroll
    for (uint j = 0; j < 2; j++) {
        uint i = y % 4 * 2 + j;
        uint k = block * 256 + (y / 4) * 128 + 4 * i;
        uint high = g[16 + (32 + y / 4 * 8 + i) * 32 + x];
        uint low = g[16 + (y / 4 * 16 + i) * 32 + x];
        uint low2 = g[16 + (y / 4 * 16 + i + 8) * 32 + x];
        expand_four(dst + k * height, height, f.x * six_bits(low, high));
        expand_four(dst + (k + 32) * height, height, f.y * six_bits(low2, high >> 2));
        expand_four(dst + (k + 64) * height, height, f.z * six_bits(low >> 4, high >> 4));
        expand_four(dst + (k + 96) * height, height, f.w * six_bits(low2 >> 4, high >> 6));
    }
}

static inline float dot_q4_0(__global const uint * p, __global const float4 * v, int depth, uint x, uint y,
                             __local float (*temp)[32]) {
    float sum = 0;
    for (uint i = y; i < (uint)depth / 32; i += 8) {
        __global const uint * g = p + i * 144;
        float d = vload_half(x, (__global const half *)g);
        float part = 0;
#pragma unroll
        for (uint j = 0; j < 4; j++) {
            uint bits = g[16 + j * 32 + x];
            float4 lo = convert_float4(as_uchar4(bits & 0x0f0f0f0f)) - 8;
            float4 hi = convert_float4(as_uchar4((bits >> 4) & 0x0f0f0f0f)) - 8;
            part += dot(lo, v[i * 8 + j]) + dot(hi, v[i * 8 + 4 + j]);
        }
        sum = mad(d, part, sum);
    }

    temp[y][x] = sum;
    for (int r = 4; r; r /= 2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (y < r) temp[y][x] += temp[y + r][x];
    }
    return temp[0][x];
}

__attribute__((reqd_work_group_size(32, 8, 1))) __kernel void packed_q4_0(INPUT(a), INPUT(b), OUTPUT) {
    uint x = get_local_id(0), y = get_local_id(1), m = get_group_id(0) * 32, col = get_group_id(2);
    __global const uint * p = (__global const uint *)(a + at.off) + (m / 32) * (at.n0 / 32) * 144;
    __global const float4 * v = (__global const float4 *)(b + bt.off + col * bt.s1);
    __local float temp[8][32];
    float sum = dot_q4_0(p, v, at.n0, x, y, temp);
    if (!y) F32(out + ot.off + col * ot.s1 + (m + x) * 4) = sum;
}

__attribute__((reqd_work_group_size(32, 8, 1))) __kernel void packed_experts(INPUT(a), INPUT(b), INPUT(ids),
                                                                             INPUT(scales), OUTPUT, int scaled) {
    uint x = get_local_id(0), y = get_local_id(1), m = get_group_id(0) * 32, slot = get_group_id(1),
         token = get_group_id(2);
    int expert = *(__global const int *)(ids + offset(idst, slot, token, 0, 0));
    out += offset(ot, m + x, slot, token, 0);
    if (expert < 0 || expert >= at.n2) {
        if (!y) F32(out) = 0;
        return;
    }
    __global const uint * p = (__global const uint *)(a + at.off + at.s2 * expert) + (m / 32) * (at.n0 / 32) * 144;
    __global const float4 * v = (__global const float4 *)(b + offset(bt, 0, slot % bt.n1, token, 0));
    __local float temp[8][32];
    float sum = dot_q4_0(p, v, at.n0, x, y, temp);
    if (!y) {
        float factor = 1;
        if (scaled) {
            bool by_channel = scalest.n0 == ot.n0 && scalest.n1 == at.n2;
            ulong pos = by_channel            ? (m + x) * scalest.s0 + expert * scalest.s1
                        : scalest.n0 == at.n2 ? expert * scalest.s0
                                              : 0;
            factor = READ(scales + scalest.off + pos);
        }
        F32(out) = sum * factor;
    }
}

__kernel void expand_q4_0(INPUT(a), OUTPUT, uint first, uint height, uint begin) {
    uint x = get_local_id(0), y = get_local_id(1), row = get_group_id(0) * 32, block = get_group_id(1);
    __global const uint * g =
        (__global const uint *)(a + at.off) + (((first + row) / 32) * (at.n0 / 32) + begin / 32 + block * 8 + y) * 144;
    __global float * dst = (__global float *)(out + ot.off) + row + x;
    float d = vload_half(x, (__global const half *)g);
#pragma unroll
    for (uint j = 0; j < 4; j++) {
        uint bits = g[16 + j * 32 + x];
        float4 lo = (convert_float4(as_uchar4(bits & 0x0f0f0f0f)) - 8) * d;
        float4 hi = (convert_float4(as_uchar4((bits >> 4) & 0x0f0f0f0f)) - 8) * d;
        uint k = block * 256 + y * 32 + 4 * j;
        dst[(k + 0) * height] = lo.x;
        dst[(k + 1) * height] = lo.y;
        dst[(k + 2) * height] = lo.z;
        dst[(k + 3) * height] = lo.w;
        dst[(k + 16) * height] = hi.x;
        dst[(k + 17) * height] = hi.y;
        dst[(k + 18) * height] = hi.z;
        dst[(k + 19) * height] = hi.w;
    }
}

// Small expert routers. Stable rank resolves equal logits by expert ID.
__kernel void rank_experts(INPUT(a), OUTPUT, int desc) {
    uint row = get_group_id(0), x = get_local_id(0);
    __local float scores[256];
    if (x < at.n0) scores[x] = READ(a + at.off + row * at.s1 + 4 * x);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (x >= at.n0) return;
    float s = scores[x];
    uint rank = 0;
    for (uint i = 0; i < at.n0; i++) {
        float other = scores[i];
        if (isnan(s) || isnan(other))
            rank += isnan(s) && (!isnan(other) || i < x);
        else
            rank += (desc ? other > s : other < s) || (other == s && i < x);
    }
    *(__global int *)(out + ot.off + row * ot.s1 + 4 * rank) = x;
}

__kernel void small_sum(INPUT(a), OUTPUT) {
    uint row = get_global_id(0);
    float s = 0;
    for (uint i = 0; i < at.n0; i++) s += READ(a + at.off + row * at.s1 + 4 * i);
    F32(out + ot.off + 4 * row) = s;
}

__kernel void fetch_probs(INPUT(a), INPUT(b), OUTPUT) {
    uint x = get_global_id(0), y = get_global_id(1);
    int id = *(__global const int *)(b + bt.off + x * bt.s0 + y * bt.s1);
    F32(out + ot.off + x * ot.s1 + y * ot.s2) = id >= 0 && id < at.n1 ? READ(a + at.off + id * at.s1 + y * at.s2) : 0;
}

__kernel void expert_binary(INPUT(a), INPUT(b), OUTPUT, int op) {
    uint i = get_global_id(0), x = i % at.n0, y = i / at.n0 % at.n1, z = i / at.n0 / at.n1;
    float u = READ(a + offset(at, x, y, z, 0)), v = READ(b + offset(bt, x % bt.n0, y % bt.n1, z % bt.n2, 0));
    float result = op == 0   ? u + v
                   : op == 1 ? u * v
                   : op == 2 ? u / v
                   : op == 3 ? u * v / (1 + exp(-u))
                             : 0.5f * u * v * (1 + tanh(0.79788456f * u * (1 + 0.044715f * u * u)));
    F32(out + ot.off + i * 4) = result;
}
__kernel void clip_values(INPUT(a), OUTPUT, float low, float high) {
    uint x = get_global_id(0);
    F32(out + ot.off + x * 4) = clamp(READ(a + at.off + x * 4), low, high);
}

// Decode a pair of 32-value Q4_K groups directly into local memory.
// The low and high nibbles multiply inputs 32 features apart.
__kernel void product_q4(INPUT(a), INPUT(b), OUTPUT, uint height, uint depth, uint width, uint begin, uint first) {
    uint x = get_local_id(0), y = get_local_id(1), t = 16 * y + x;
    uint row = get_group_id(0) * 64, split = get_group_id(2);
    uint start = begin + split * depth;
    uint lane = t % 64;
    __global const uint * A = (__global const uint *)(a + at.off) +
        ((first + row + (lane / 32) * 32) * (at.n0 / 256) + (start / 256) * 32) * 36 + lane % 32;
    __global const float * B = (__global const float *)(b + bt.off) + start * width;
    __local float aa[16][64], bb[16][32];
    float4 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (uint p = 0; p < depth; p += 64) {
        __global const uint * g = A + (p / 256) * 36 * 32;
        uint pair = p / 64 % 4;
        float4 f = scale_pair(g, 2 * pair);
        for (uint j = 0; j < 8; j += 2) {
            for (uint u = t / 64; u < 2; u += width / 16) {
                uint bits = g[(4 + pair * 8 + j + u) * 32];
                float4 lo = convert_float4(as_uchar4(bits & 0x0f0f0f0f)) * f.x - f.z;
                float4 hi = convert_float4(as_uchar4((bits >> 4) & 0x0f0f0f0f)) * f.y - f.w;
                aa[u * 4][lane] = lo.x;
                aa[u * 4 + 1][lane] = lo.y;
                aa[u * 4 + 2][lane] = lo.z;
                aa[u * 4 + 3][lane] = lo.w;
                aa[u * 4 + 8][lane] = hi.x;
                aa[u * 4 + 9][lane] = hi.y;
                aa[u * 4 + 10][lane] = hi.z;
                aa[u * 4 + 11][lane] = hi.w;
            }
            uint r = t / width, c = t % width;
            uint k = p + 4 * j + r;
            bb[r][c] = B[k * width + c];
            bb[r + 4][c] = B[(k + 4) * width + c];
            bb[r + 8][c] = B[(k + 32) * width + c];
            bb[r + 12][c] = B[(k + 36) * width + c];
            barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
            for (uint h = 0; h < 16; ++h) {
                float4 u = vload4(x, aa[h]), v = vload4(y, bb[h]);
                s0 = mad((float4)u.x, v, s0);
                s1 = mad((float4)u.y, v, s1);
                s2 = mad((float4)u.z, v, s2);
                s3 = mad((float4)u.w, v, s3);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    __global float * C = (__global float *)(out + ot.off) + split * height * width;
    store_tile(C + (4 * y) * height + row + 4 * x, height, s0, s1, s2, s3);
}

// Keep the residual for later branches while accumulating its squared norm.
__kernel void residual_rms(INPUT(a), INPUT(b), INPUT(w), __global uchar * residual, Layout rt, OUTPUT, float eps) {
    __local float partial[128];
    uint row = get_group_id(0), lane = get_local_id(0);
    __global const float * x = (__global const float *)(a + at.off + row * at.n0 * sizeof(float));
    __global const float * y = (__global const float *)(b + bt.off + row * at.n0 * sizeof(float));
    __global float * r = (__global float *)(residual + rt.off + row * at.n0 * sizeof(float));
    __global float * dst = (__global float *)(out + ot.off + row * at.n0 * sizeof(float));
    __global const float * weight = (__global const float *)(w + wt.off);
    float sum = 0;
    for (uint i = lane; i < at.n0; i += 128) {
        float val = x[i] + y[i];
        r[i] = val;
        sum = fma(val, val, sum);
    }
    float scale = rsqrt(reduce(partial, lane, sum, 0) / at.n0 + eps);
    for (uint i = lane; i < at.n0; i += 128) dst[i] = r[i] * scale * weight[i];
}
