// 第十章：注意力，一个kernel算完 softmax(q k^T * scale) v。
// 第十一章：decode时缓存的长度也可以放在显存里（length），这样录进
// CUDA Graph以后，每次重放时长度还能变。
//
// q是(H, T, 64)，连续；k、v是(Hkv, L, 64)，可以是KV缓存的切片，第0维的
// 步长随意，每一行的64个数要连续。H = 9个查询头共用Hkv = 3组键值（GQA），
// 第h个查询头用第h / 3组。第i个查询在位置L - T + i，只看位置不超过它的键。
// 中间一律用fp32，分数和概率都不写回显存。
//
// decode（T = 1）：attn_decode_kernel，G个查询头、一段键交给一个block
//   G = 1：一个block一个查询头；G = 3：一个block一组，三个查询头共用一次
//   读进来的k和v。键分成S段，S > 1时每段先写出部分结果，再由
//   attn_combine_kernel合起来（FlashDecoding）。
// prefill（T > 1）：attn_prefill_kernel，FlashAttention的做法
//   一个block算BQ个查询，一个线程一个查询；键和值每次搬KB行进共享内存，
//   用在线softmax累加；整块都看不见的键直接跳过。

constexpr int HD = 64;                            // 每个头的维数

// 在线softmax：m是见过的最大分数，s是Σ exp(x_j - m)，o是Σ exp(x_j - m) v_j。
// 又来一个分数x时，m变成mn，已有的s和o都乘上exp(m - mn)，再加上这一项。

// ---- decode -------------------------------------------------------------

constexpr int DW = 4;                             // decode时一个block 4个warp

// grid是(H / G, S)，每个warp每次算一个键：32个线程各管两维。
// S == 1时直接写出结果；否则把这一段的(m, s, o[64])写进part。
template <typename T, int G>
__global__ void attn_decode_kernel(const T* q, const T* k, const T* v,
                                   T* out, float* part, const int* Lp,
                                   int L, int chunk, int64_t ks, int64_t vs,
                                   int group, float scale) {
    if (Lp) L = *Lp;                              // 长度从显存里读
    int h0 = blockIdx.x * G;                      // 第一个查询头
    const T* kh = k + (int64_t)(h0 / group) * ks;
    const T* vh = v + (int64_t)(h0 / group) * vs;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int start = blockIdx.y * chunk, end = min(L, start + chunk);

    float q0[G], q1[G], m[G], s[G], o0[G], o1[G];
    for (int g = 0; g < G; g++) {
        const T* qh = q + (int64_t)(h0 + g) * HD;
        q0[g] = to_f(qh[2 * lane]) * scale;       // 先乘上scale
        q1[g] = to_f(qh[2 * lane + 1]) * scale;
        m[g] = -INFINITY;
        s[g] = o0[g] = o1[g] = 0.0f;
    }
    for (int j = start + warp; j < end; j += DW) {
        float k0 = to_f(kh[(int64_t)j * HD + 2 * lane]);
        float k1 = to_f(kh[(int64_t)j * HD + 2 * lane + 1]);
        float v0 = to_f(vh[(int64_t)j * HD + 2 * lane]);
        float v1 = to_f(vh[(int64_t)j * HD + 2 * lane + 1]);
        for (int g = 0; g < G; g++) {             // 这一行k、v给G个头用
            float x = warp_sum(q0[g] * k0 + q1[g] * k1);
            float mn = fmaxf(m[g], x);
            float c = expf(m[g] - mn), p = expf(x - mn);
            s[g] = s[g] * c + p;
            o0[g] = o0[g] * c + p * v0;
            o1[g] = o1[g] * c + p * v1;
            m[g] = mn;
        }
    }

    // 各个warp的结果合成一个：先都写进共享内存，再让每个线程合一个头的一维
    __shared__ float sm[DW][G], ss[DW][G], so[DW][G][HD];
    for (int g = 0; g < G; g++) {
        if (lane == 0) sm[warp][g] = m[g], ss[warp][g] = s[g];
        so[warp][g][2 * lane] = o0[g];
        so[warp][g][2 * lane + 1] = o1[g];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < G * HD; e += blockDim.x) {
        int g = e / HD, d = e % HD;
        float M = -INFINITY;
        for (int w = 0; w < DW; w++) M = fmaxf(M, sm[w][g]);
        float S = 0.0f, O = 0.0f;
        for (int w = 0; w < DW; w++) {
            if (sm[w][g] == -INFINITY) continue;  // 这个warp一个键也没轮到
            float c = expf(sm[w][g] - M);
            S += ss[w][g] * c;
            O += so[w][g][d] * c;
        }
        int h = h0 + g;
        if (gridDim.y == 1) {
            out[(int64_t)h * HD + d] = from_f<T>(O / S);
        } else {                                  // 部分结果：(m, s, o[64])
            float* pp = part + ((int64_t)h * gridDim.y + blockIdx.y) * (HD + 2);
            if (d == 0) pp[0] = M, pp[1] = S;
            pp[2 + d] = O;
        }
    }
}

// 把S段的部分结果合起来。grid是H，64个线程各管一维。
template <typename T>
__global__ void attn_combine_kernel(const float* part, T* out, int S) {
    int h = blockIdx.x, d = threadIdx.x;
    const float* ph = part + (int64_t)h * S * (HD + 2);
    float M = -INFINITY;
    for (int i = 0; i < S; i++) M = fmaxf(M, ph[i * (HD + 2)]);
    float sum = 0.0f, o = 0.0f;
    for (int i = 0; i < S; i++) {
        const float* pp = ph + i * (HD + 2);
        if (pp[0] == -INFINITY) continue;
        float c = expf(pp[0] - M);
        sum += pp[1] * c;
        o += pp[2 + d] * c;
    }
    out[(int64_t)h * HD + d] = from_f<T>(o / sum);
}

// ---- prefill ------------------------------------------------------------

constexpr int KB = 32;                            // 每次搬进共享内存的键数

// grid是((T + BQ - 1) / BQ, H / G)，block有BQ * G个线程：前BQ个算第一个
// 查询头，接着BQ个算第二个……G个头共用搬进来的键和值。
template <typename T, int G>
__global__ void attn_prefill_kernel(const T* q, const T* k, const T* v,
                                    T* out, int T_, int L, int64_t ks,
                                    int64_t vs, int group, float scale) {
    int BQ = blockDim.x / G;
    int g = threadIdx.x / BQ, r = threadIdx.x % BQ;
    int h = blockIdx.y * G + g;
    int i = blockIdx.x * BQ + r;                  // 这个线程算第i个查询
    const T* kh = k + (int64_t)(blockIdx.y * G / group) * ks;
    const T* vh = v + (int64_t)(blockIdx.y * G / group) * vs;
    __shared__ float Ks[KB][HD], Vs[KB][HD];

    float qr[HD], o[HD];
    bool live = i < T_;
#pragma unroll
    for (int d = 0; d < HD; d++) {                // 都在寄存器里
        qr[d] = live ? to_f(q[((int64_t)h * T_ + i) * HD + d]) * scale : 0.0f;
        o[d] = 0.0f;
    }
    float m = -INFINITY, s = 0.0f;
    int see = L - T_ + i + 1;                     // 看得见前see个键
    // 这个block里最后一个查询看得见的键数；再往后的块整个跳过
    int last = min(T_ - 1, blockIdx.x * BQ + BQ - 1);
    int n = L - T_ + last + 1;

    for (int j0 = 0; j0 < n; j0 += KB) {
        __syncthreads();                          // 上一块都用完了再搬
        for (int e = threadIdx.x; e < KB * HD; e += blockDim.x) {
            int j = j0 + e / HD, d = e % HD;
            Ks[e / HD][d] = j < L ? to_f(kh[(int64_t)j * HD + d]) : 0.0f;
            Vs[e / HD][d] = j < L ? to_f(vh[(int64_t)j * HD + d]) : 0.0f;
        }
        __syncthreads();
        int jn = min(KB, see - j0);               // 这一块里看得见几个
        for (int jj = 0; jj < jn; jj++) {
            float x = 0.0f;
#pragma unroll
            for (int d = 0; d < HD; d++) x += qr[d] * Ks[jj][d];
            float mn = fmaxf(m, x);
            float c = expf(m - mn), p = expf(x - mn);
            s = s * c + p;
#pragma unroll
            for (int d = 0; d < HD; d++) o[d] = o[d] * c + p * Vs[jj][d];
            m = mn;
        }
    }
    if (live)
#pragma unroll
        for (int d = 0; d < HD; d++)
            out[((int64_t)h * T_ + i) * HD + d] = from_f<T>(o[d] / s);
}

// ---- 从Python调用 --------------------------------------------------------

template <typename T>
void launch_attention(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                      torch::Tensor out, float scale, int G, int chunk,
                      int bq, const int* Lp) {
    int H = q.size(0), T_ = q.size(1), L = k.size(1);
    int group = H / k.size(0);
    auto qp = static_cast<const T*>(q.data_ptr());
    auto kp = static_cast<const T*>(k.data_ptr());
    auto vp = static_cast<const T*>(v.data_ptr());
    auto op = static_cast<T*>(out.data_ptr());
    auto stream = at::cuda::getCurrentCUDAStream();
    if (T_ > 1) {
        dim3 grid((T_ + bq - 1) / bq, H / G);
        if (G == 1)
            attn_prefill_kernel<T, 1><<<grid, bq, 0, stream>>>(
                qp, kp, vp, op, T_, L, k.stride(0), v.stride(0), group, scale);
        else
            attn_prefill_kernel<T, 3><<<grid, bq * 3, 0, stream>>>(
                qp, kp, vp, op, T_, L, k.stride(0), v.stride(0), group, scale);
        return;
    }
    int S = (L + chunk - 1) / chunk;
    torch::Tensor part;
    float* pp = nullptr;
    if (S > 1) {
        part = torch::empty({H, S, HD + 2}, q.options().dtype(torch::kFloat));
        pp = part.data_ptr<float>();
    }
    dim3 grid(H / G, S);
    if (G == 1)
        attn_decode_kernel<T, 1><<<grid, DW * 32, 0, stream>>>(
            qp, kp, vp, op, pp, Lp, L, chunk, k.stride(0), v.stride(0),
            group, scale);
    else
        attn_decode_kernel<T, 3><<<grid, DW * 32, 0, stream>>>(
            qp, kp, vp, op, pp, Lp, L, chunk, k.stride(0), v.stride(0),
            group, scale);
    if (S > 1)
        attn_combine_kernel<T><<<H, HD, 0, stream>>>(pp, op, S);
}

// q (H, T, 64)，k、v (Hkv, L, 64)，返回(H, T, 64)。gqa：一个block算一组
// 共用键值的查询头；chunk：decode时每个block管几个键；bq：prefill时
// 一个block算几个查询。length：空的，或者显存里的一个int32，decode时
// 用它作缓存的长度，k、v这时是整个缓存，按它的容量分段。
torch::Tensor attention(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                        double scale, bool gqa, int64_t chunk, int64_t bq,
                        torch::Tensor length) {
    TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.size(2) == HD &&
                q.is_contiguous(), "q要是GPU上连续的(H, T, 64)");
    TORCH_CHECK(k.dim() == 3 && k.stride(1) == HD && k.stride(2) == 1 &&
                v.stride(1) == HD && v.stride(2) == 1 && k.size(1) == v.size(1)
                && k.size(1) >= q.size(1), "k、v每一行的64个数要连续");
    TORCH_CHECK(k.scalar_type() == q.scalar_type() &&
                v.scalar_type() == q.scalar_type(), "q、k、v精度要一样");
    int group = q.size(0) / k.size(0);
    int G = gqa ? group : 1;
    TORCH_CHECK(G == 1 || G == 3, "gqa只支持每组3个查询头");
    const int* Lp = nullptr;
    if (length.numel() > 0) {
        TORCH_CHECK(q.size(1) == 1 && length.is_cuda() &&
                    length.scalar_type() == torch::kInt,
                    "length只用于decode，是显存里的int32");
        Lp = length.data_ptr<int>();
    }
    auto out = torch::empty_like(q);
    float s = static_cast<float>(scale);
    switch (q.scalar_type()) {
        case torch::kFloat:
            launch_attention<float>(q, k, v, out, s, G, chunk, bq, Lp);
            break;
        case torch::kHalf:
            launch_attention<__half>(q, k, v, out, s, G, chunk, bq, Lp);
            break;
        case torch::kBFloat16:
            launch_attention<__nv_bfloat16>(q, k, v, out, s, G, chunk, bq,
                                            Lp);
            break;
        default: TORCH_CHECK(false, "不支持的精度");
    }
    return out;
}
